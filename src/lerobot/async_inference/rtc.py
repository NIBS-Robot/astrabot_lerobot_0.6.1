# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Real-Time Chunking (RTC) support for the async (client-server) inference backend.

RTC guidance happens inside the policy's denoising loop, so the bookkeeping must live
on the policy server. :class:`ServerRTCState` mirrors the bookkeeping performed by the
local :class:`~lerobot.rollout.inference.rtc.RTCInferenceEngine` (an
:class:`~lerobot.policies.rtc.ActionQueue` plus a
:class:`~lerobot.policies.rtc.LatencyTracker`), with one async twist: actions are not
consumed locally. The robot client executes queued actions at its own pace and reports
its progress through ``TimedObservation.timestep`` — the server therefore syncs the
queue's consumption index from reported timesteps and sends the full predicted chunk
(the client drops already-executed timesteps on arrival).
"""

from __future__ import annotations

import dataclasses
import logging
import math

import torch
from torch import Tensor

from lerobot.policies.rtc import ActionQueue, LatencyTracker, reanchor_relative_rtc_prefix
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.utils import normalize_prev_actions_length
from lerobot.processor import NormalizerProcessorStep, RelativeActionsProcessorStep

logger = logging.getLogger(__name__)


class ServerRTCState:
    """Server-side RTC bookkeeping for async inference.

    Args:
        rtc_config: RTC settings sent by the client through ``RemotePolicyConfig``.
        preprocessor: The policy preprocessor pipeline; introspected for the relative-action
            and normalizer steps used to re-anchor RTC prefixes (same pattern as the local
            ``RTCInferenceEngine``).
        policy_device: Torch device the policy runs on.
        environment_dt: Environment time step in seconds (``1 / fps``).
    """

    def __init__(
        self,
        rtc_config: RTCConfig,
        preprocessor,
        policy_device: torch.device | str,
        environment_dt: float,
    ) -> None:
        self.rtc_config = rtc_config
        self.policy_device = torch.device(policy_device)
        self.environment_dt = environment_dt

        # The ActionQueue merge mode is driven by `cfg.enabled`; the server always *replaces*
        # the queue (consumption is synced externally, so appending would grow unboundedly)
        # even when the client disabled prefix guidance (`use_rtc=True, rtc_config.enabled=False`).
        queue_cfg = rtc_config if rtc_config.enabled else dataclasses.replace(rtc_config, enabled=True)
        self.action_queue = ActionQueue(queue_cfg)
        self.latency_tracker = LatencyTracker()

        # Processor introspection for relative-action re-anchoring.
        self.relative_step = next(
            (s for s in preprocessor.steps if isinstance(s, RelativeActionsProcessorStep) and s.enabled),
            None,
        )
        self.normalizer_step = next(
            (s for s in preprocessor.steps if isinstance(s, NormalizerProcessorStep)),
            None,
        )

        # Timesteps of the actions currently held in `action_queue` (index-aligned with it).
        # Used to translate the client's reported execution progress into a consumption index.
        self._chunk_timesteps: list[int] | None = None

    @property
    def relative_actions_enabled(self) -> bool:
        """Whether RTC prefixes must be re-anchored to the latest robot state."""
        return self.relative_step is not None

    def sync_consumption(self, latest_executed_timestep: int) -> None:
        """Align the queue's consumption index with the client's execution progress.

        ``latest_executed_timestep`` is the ``timestep`` carried by the latest
        ``TimedObservation`` (the last action timestep the client actually executed).
        All queued actions at or below that timestep will never be used as RTC prefix,
        since the robot has already moved past them.
        """
        queue = self.action_queue
        if self._chunk_timesteps is None or queue.original_queue is None:
            return

        consumed = sum(1 for t in self._chunk_timesteps if t <= latest_executed_timestep)
        with queue.lock:
            queue.last_index = min(consumed, len(queue.original_queue))
        logger.debug(
            "RTC consumption synced: client at timestep %d → last_index %d/%d",
            latest_executed_timestep,
            queue.last_index,
            len(queue.original_queue),
        )

    def prepare_inference_inputs(self, latest_executed_timestep: int) -> tuple[int, Tensor | None, int]:
        """Build the RTC arguments for ``policy.predict_action_chunk``.

        Must be called after the observation has been through the preprocessor, so that
        ``RelativeActionsProcessorStep`` has cached the current robot state for re-anchoring.

        Returns:
            Tuple of ``(inference_delay, prev_chunk_left_over, action_index_before_inference)``.
            ``inference_delay`` estimates how many actions the client will execute while this
            inference runs (from the max recently observed latency).
        """
        self.sync_consumption(latest_executed_timestep)

        latency = self.latency_tracker.max()
        delay = math.ceil(latency / self.environment_dt) if latency else 0

        queue = self.action_queue
        idx_before = queue.get_action_index()
        prev_actions = queue.get_left_over()

        if prev_actions is not None and self.relative_step is not None:
            # Rebase against the raw cached state so the leftover tail stays in the
            # training-time coordinate frame (mirrors the local engine).
            raw_state = self.relative_step.get_cached_state()
            if raw_state is not None:
                prev_abs = queue.get_processed_left_over()
                if prev_abs is not None and prev_abs.numel() > 0:
                    prev_actions = reanchor_relative_rtc_prefix(
                        prev_actions_absolute=prev_abs,
                        current_state=raw_state,
                        relative_step=self.relative_step,
                        normalizer_step=self.normalizer_step,
                        policy_device=self.policy_device,
                    )

        if prev_actions is not None:
            prev_actions = normalize_prev_actions_length(
                prev_actions, target_steps=self.rtc_config.execution_horizon
            )

        return delay, prev_actions, idx_before

    def commit_inference(
        self,
        original_actions: Tensor,
        processed_actions: Tensor,
        inference_latency: float,
        timesteps: list[int],
    ) -> int:
        """Record a finished inference.

        Replaces the server queue with the full new chunk (original + processed actions) and
        stores the timesteps the client will use to dedupe. Note the delay passed to
        ``ActionQueue.merge`` is 0: the client performs the authoritative trimming by dropping
        already-executed timesteps when the chunk arrives, and consumption is re-synced from
        observation timesteps before the next inference.

        Args:
            original_actions: Pre-postprocessing chunk in policy action space ``(T, action_dim)``.
            processed_actions: Post-processed chunk in robot action space ``(T, action_dim)``.
            inference_latency: Wall-clock time of this inference round (preprocess + policy + postprocess).
            timesteps: Client-facing timesteps of the chunk actions, ``timesteps[i] = i_0 + i``.

        Returns:
            The measured delay (``ceil(inference_latency / environment_dt)``), for logging.
        """
        self.latency_tracker.add(inference_latency)
        self.action_queue.merge(
            original_actions,
            processed_actions,
            real_delay=0,
            action_index_before_inference=None,
        )
        self._chunk_timesteps = list(timesteps)

        measured_delay = math.ceil(inference_latency / self.environment_dt)
        logger.debug(
            "RTC inference committed: latency=%.3fs (delay=%d), queue holds %d actions",
            inference_latency,
            measured_delay,
            self.action_queue.qsize(),
        )
        return measured_delay

    def clear(self) -> None:
        """Drop all queued actions and latency history (e.g. on policy reload)."""
        self.action_queue.clear()
        self.latency_tracker.reset()
        self._chunk_timesteps = None
