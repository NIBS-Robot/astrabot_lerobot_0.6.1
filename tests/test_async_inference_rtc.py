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

"""Tests for the RTC (Real-Time Chunking) integration in the async (client-server) backend.

Covers:
- `lerobot.policies.rtc.utils` helpers (moved out of the rollout module)
- `lerobot.async_inference.rtc.ServerRTCState` (consumption sync from reported timesteps,
  delay estimation, prefix preparation, relative-action re-anchoring, commit semantics)
- the RTC wiring inside `PolicyServer._predict_action_chunk` / `_get_action_chunk`
- the client-side `aggregate_action_queues` replacement semantics used in RTC mode
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch")

from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.helpers import TimedAction, TimedObservation, aggregate_action_queues
from lerobot.async_inference.policy_server import PolicyServer
from lerobot.async_inference.rtc import ServerRTCState
from lerobot.policies.rtc import RTCConfig
from lerobot.policies.rtc.utils import normalize_prev_actions_length, supports_rtc_inference

FAKE_CHUNK = 10
FAKE_DIM = 3
FAKE_FPS = 30


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeRTCPolicy:
    """Minimal policy double exposing the RTC `predict_action_chunk` call shape."""

    def __init__(self, chunk_size: int = FAKE_CHUNK, action_dim: int = FAKE_DIM):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.calls: list[dict] = []
        self.config = SimpleNamespace(image_features={})

    def supports_rtc(self) -> bool:
        return True

    def reset(self) -> None:  # parity with real policies
        self.calls.clear()

    def predict_action_chunk(
        self,
        batch: dict,
        inference_delay: int = 0,
        prev_chunk_left_over: torch.Tensor | None = None,
        execution_horizon: int | None = None,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "inference_delay": inference_delay,
                "prev_chunk_left_over": None if prev_chunk_left_over is None else prev_chunk_left_over.clone(),
                "state": batch["observation.state"].clone(),
            }
        )
        # Deterministic (1, chunk_size, action_dim) chunk: row i holds values [i*A, (i+1)*A)
        return torch.arange(self.chunk_size * self.action_dim, dtype=torch.float32).reshape(
            1, self.chunk_size, self.action_dim
        )


class FakeNonRTCPolicy:
    """Policy without RTC support (supports_rtc() -> False)."""

    def supports_rtc(self) -> bool:
        return False

    def predict_action_chunk(self, batch: dict) -> torch.Tensor:  # pragma: no cover - gating test
        raise AssertionError("should not be called in gating test")


class FakeBadSignaturePolicy:
    """Declares RTC support but its predict_action_chunk does not accept RTC kwargs."""

    def supports_rtc(self) -> bool:
        return True

    def predict_action_chunk(self, batch: dict) -> torch.Tensor:  # pragma: no cover - gating test
        raise AssertionError("should not be called in gating test")


class FakePipeline:
    """Callable pre/postprocessor stand-in with a `steps` list for introspection."""

    def __init__(self, steps=()):
        self.steps = list(steps)

    def __call__(self, x):
        return x


def make_server(use_rtc: bool, actions_per_chunk: int = 25) -> PolicyServer:
    """Build a PolicyServer wired with fakes (no gRPC, no real policy load)."""
    server = PolicyServer(PolicyServerConfig(fps=FAKE_FPS))
    server.actions_per_chunk = actions_per_chunk
    server.lerobot_features = {}
    preprocessor = FakePipeline()
    server.policy = FakeRTCPolicy()
    server.preprocessor = preprocessor
    server.postprocessor = FakePipeline()
    server.use_rtc = use_rtc
    server.rtc_state = (
        ServerRTCState(
            rtc_config=RTCConfig(),
            preprocessor=preprocessor,
            policy_device="cpu",
            environment_dt=1.0 / FAKE_FPS,
        )
        if use_rtc
        else None
    )
    return server


def timed_obs(timestep: int) -> TimedObservation:
    return TimedObservation(timestamp=time.time(), observation={}, timestep=timestep)


def make_timed_action(timestep: int, value: float) -> TimedAction:
    return TimedAction(timestamp=float(timestep), timestep=timestep, action=torch.tensor([value]))


# ---------------------------------------------------------------------------
# lerobot.policies.rtc.utils (shared helpers)
# ---------------------------------------------------------------------------


def test_supports_rtc_inference_gating():
    assert supports_rtc_inference(FakeRTCPolicy())
    assert not supports_rtc_inference(FakeNonRTCPolicy())
    assert not supports_rtc_inference(FakeBadSignaturePolicy())


def test_normalize_prev_actions_length_identity_truncate_pad():
    actions = torch.arange(12, dtype=torch.float32).reshape(6, 2)

    # Identity: already the target length
    out = normalize_prev_actions_length(actions, target_steps=6)
    assert out is actions

    # Truncation keeps the *most recent* tail
    out = normalize_prev_actions_length(actions, target_steps=4)
    assert out.shape == (4, 2)
    assert torch.equal(out, actions[:4])

    # Padding fills with zeros at the tail
    out = normalize_prev_actions_length(actions, target_steps=8)
    assert out.shape == (8, 2)
    assert torch.equal(out[:6], actions)
    assert torch.equal(out[6:], torch.zeros(2, 2))

    with pytest.raises(ValueError, match="Expected 2D"):
        normalize_prev_actions_length(torch.zeros(2, 2, 2), target_steps=4)


# ---------------------------------------------------------------------------
# ServerRTCState
# ---------------------------------------------------------------------------


def test_server_rtc_state_first_inference_has_no_prefix():
    state = ServerRTCState(RTCConfig(), FakePipeline(), policy_device="cpu", environment_dt=1.0 / FAKE_FPS)

    delay, prev, idx_before = state.prepare_inference_inputs(latest_executed_timestep=0)

    assert delay == 0
    assert prev is None
    assert idx_before == 0


def test_server_rtc_state_commit_and_consumption_sync():
    state = ServerRTCState(RTCConfig(), FakePipeline(), policy_device="cpu", environment_dt=1.0 / FAKE_FPS)
    original = torch.arange(FAKE_CHUNK * FAKE_DIM, dtype=torch.float32).reshape(FAKE_CHUNK, FAKE_DIM)
    processed = original * 2.0

    # 0.25 s of latency at 30 fps → ceil(7.5) = 8 steps of delay
    measured_delay = state.commit_inference(
        original, processed, inference_latency=0.25, timesteps=list(range(10, 20))
    )
    assert measured_delay == 8
    assert state.action_queue.qsize() == FAKE_CHUNK
    assert state._chunk_timesteps == list(range(10, 20))

    # Client reports it executed timesteps 10..12 → 3 actions consumed
    delay, prev, idx_before = state.prepare_inference_inputs(latest_executed_timestep=12)

    assert idx_before == 3
    assert state.action_queue.qsize() == FAKE_CHUNK - 3
    # 0.25 s tracked latency → next inference_delay is 8
    assert delay == 8
    # Prefix = unconsumed original actions, zero-padded to execution_horizon
    horizon = RTCConfig().execution_horizon
    assert prev.shape == (horizon, FAKE_DIM)
    assert torch.allclose(prev[: FAKE_CHUNK - 3], original[3:])
    assert torch.equal(prev[FAKE_CHUNK - 3 :], torch.zeros_like(prev[FAKE_CHUNK - 3 :]))


def test_server_rtc_state_clear():
    state = ServerRTCState(RTCConfig(), FakePipeline(), policy_device="cpu", environment_dt=1.0 / FAKE_FPS)
    original = torch.zeros(FAKE_CHUNK, FAKE_DIM)
    state.commit_inference(original, original.clone(), inference_latency=0.1, timesteps=list(range(10)))

    state.clear()

    assert state.action_queue.qsize() == 0
    assert state._chunk_timesteps is None
    delay, prev, idx_before = state.prepare_inference_inputs(latest_executed_timestep=5)
    assert (delay, prev, idx_before) == (0, None, 0)


def test_server_rtc_state_relative_reanchor():
    from lerobot.processor import RelativeActionsProcessorStep

    relative_step = RelativeActionsProcessorStep(enabled=True)
    current_state = torch.tensor([1.0, 2.0, 3.0])
    relative_step._last_state = current_state

    state = ServerRTCState(
        RTCConfig(),
        FakePipeline(steps=[relative_step]),
        policy_device="cpu",
        environment_dt=1.0 / FAKE_FPS,
    )
    assert state.relative_actions_enabled

    original = torch.arange(FAKE_CHUNK * FAKE_DIM, dtype=torch.float32).reshape(FAKE_CHUNK, FAKE_DIM)
    processed = original + 100.0  # robot-space absolute actions
    state.commit_inference(original, processed, inference_latency=0.0, timesteps=list(range(10, 20)))

    # Client executed timesteps 10..14 → leftover processed tail re-anchored to the new state
    delay, prev, idx_before = state.prepare_inference_inputs(latest_executed_timestep=14)

    assert idx_before == 5
    assert delay == 0
    expected = processed[5:] - current_state  # absolute → relative w.r.t. cached state
    assert torch.allclose(prev[: FAKE_CHUNK - 5], expected)
    assert torch.equal(prev[FAKE_CHUNK - 5 :], torch.zeros_like(prev[FAKE_CHUNK - 5 :]))


# ---------------------------------------------------------------------------
# PolicyServer RTC wiring
# ---------------------------------------------------------------------------


def test_predict_action_chunk_rtc_end_to_end(monkeypatch):
    monkeypatch.setattr(
        "lerobot.async_inference.policy_server.raw_observation_to_observation",
        lambda *args, **kwargs: {"observation.state": torch.zeros(1, FAKE_DIM)},
    )
    server = make_server(use_rtc=True)
    state = server.rtc_state

    # First inference: no prefix, chunk timesteps start at the observation timestep
    first_chunk = server._predict_action_chunk(timed_obs(timestep=100))
    assert [a.get_timestep() for a in first_chunk] == list(range(100, 100 + FAKE_CHUNK))
    call = server.policy.calls[-1]
    assert call["inference_delay"] == 0
    assert call["prev_chunk_left_over"] is None
    assert state._chunk_timesteps == list(range(100, 100 + FAKE_CHUNK))
    assert state.action_queue.qsize() == FAKE_CHUNK

    # Second inference: client executed timesteps 100..103 → 4 consumed. Seed a deterministic
    # 0.25 s latency (the real 1st-call latency includes framework warm-up noise).
    state.latency_tracker.reset()
    state.latency_tracker.add(0.25)
    second_chunk = server._predict_action_chunk(timed_obs(timestep=103))
    assert [a.get_timestep() for a in second_chunk] == list(range(103, 103 + FAKE_CHUNK))
    call = server.policy.calls[-1]
    # 0.25 s of latency at 30 fps → the policy is told to expect 8 consumed steps
    assert call["inference_delay"] == 8
    prev = call["prev_chunk_left_over"]
    horizon = RTCConfig().execution_horizon
    assert prev.shape == (horizon, FAKE_DIM)
    expected_tail = torch.arange(FAKE_CHUNK * FAKE_DIM, dtype=torch.float32).reshape(FAKE_CHUNK, FAKE_DIM)[4:]
    assert torch.allclose(prev[: FAKE_CHUNK - 4], expected_tail)
    assert torch.equal(prev[FAKE_CHUNK - 4 :], torch.zeros_like(prev[FAKE_CHUNK - 4 :]))
    assert state._chunk_timesteps == list(range(103, 103 + FAKE_CHUNK))


def test_predict_action_chunk_without_rtc_is_unchanged(monkeypatch):
    monkeypatch.setattr(
        "lerobot.async_inference.policy_server.raw_observation_to_observation",
        lambda *args, **kwargs: {"observation.state": torch.zeros(1, FAKE_DIM)},
    )
    server = make_server(use_rtc=False)

    chunk = server._predict_action_chunk(timed_obs(timestep=7))

    assert [a.get_timestep() for a in chunk] == list(range(7, 7 + FAKE_CHUNK))
    assert server.rtc_state is None
    # Plain call: policy received no RTC kwargs
    call = server.policy.calls[-1]
    assert call["inference_delay"] == 0
    assert call["prev_chunk_left_over"] is None


def test_get_action_chunk_truncates_to_actions_per_chunk():
    server = make_server(use_rtc=False, actions_per_chunk=4)
    obs = {"observation.state": torch.zeros(1, FAKE_DIM)}

    chunk = server._get_action_chunk(obs, rtc_kwargs=None)

    assert chunk.shape == (1, 4, FAKE_DIM)


def test_get_action_chunk_forwards_rtc_kwargs():
    server = make_server(use_rtc=False, actions_per_chunk=4)
    obs = {"observation.state": torch.zeros(1, FAKE_DIM)}
    prefix = torch.ones(4, FAKE_DIM)

    server._get_action_chunk(obs, rtc_kwargs={"inference_delay": 3, "prev_chunk_left_over": prefix})

    call = server.policy.calls[-1]
    assert call["inference_delay"] == 3
    assert torch.equal(call["prev_chunk_left_over"], prefix)


# ---------------------------------------------------------------------------
# Client-side aggregation (RTC replacement semantics)
# ---------------------------------------------------------------------------


def test_aggregate_action_queues_replacement_mode():
    # Old queue holds #10..#15; client executed #10; incoming chunk covers #11..#13
    current = [make_timed_action(10, 1.0), make_timed_action(11, 2.0), make_timed_action(15, 6.0)]
    incoming = [make_timed_action(11, 20.0), make_timed_action(12, 21.0), make_timed_action(13, 22.0)]

    merged = aggregate_action_queues(
        incoming_actions=incoming,
        current_actions=current,
        latest_action=10,
        aggregate_fn=lambda old, new: old,  # would keep old actions if it were called
        replace_overlaps=True,
    )

    # Executed #10 dropped; overlap #11 takes the NEW (RTC-guided) action; old #15 not covered
    # by the incoming chunk is dropped (incoming chunk defines the full future plan).
    assert [a.get_timestep() for a in merged] == [11, 12, 13]
    assert merged[0].get_action().item() == pytest.approx(20.0)


def test_aggregate_action_queues_weighted_mode():
    current = [make_timed_action(10, 1.0), make_timed_action(11, 2.0)]
    incoming = [make_timed_action(11, 20.0), make_timed_action(12, 21.0)]

    merged = aggregate_action_queues(
        incoming_actions=incoming,
        current_actions=current,
        latest_action=10,
        aggregate_fn=lambda old, new: old,  # stand-in for weighted_average
        replace_overlaps=False,
    )

    assert [a.get_timestep() for a in merged] == [11, 12]
    assert merged[0].get_action().item() == pytest.approx(2.0)  # overlap aggregated (old kept here)
    assert merged[1].get_action().item() == pytest.approx(21.0)


def test_aggregate_action_queues_drops_executed_actions():
    current = [make_timed_action(10, 1.0)]
    incoming = [make_timed_action(9, 99.0), make_timed_action(10, 98.0), make_timed_action(11, 97.0)]

    merged = aggregate_action_queues(
        incoming_actions=incoming,
        current_actions=current,
        latest_action=10,
        aggregate_fn=lambda old, new: new,
        replace_overlaps=True,
    )

    assert [a.get_timestep() for a in merged] == [11]
