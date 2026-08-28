#!/usr/bin/env python
"""Visualize the Astrabot camera feeds (ZED head + two USB wrist cameras).

Usage:
    cd /home/astrabot/lerobot_ws/lerobot-0.3.3
    .venv/bin/python visualize_cameras.py

Each camera opens its own OpenCV window. Press `q` or `ESC` in any window to quit.
"""

import cv2

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots.astrabot.config_astrabot import astrabot_cameras_config


def main() -> None:
    cameras = make_cameras_from_configs(astrabot_cameras_config())

    print("Connecting cameras ...")
    for name, cam in cameras.items():
        cam.connect()
        print(f"  {name}: connected={cam.is_connected}")

    print("Press 'q' or ESC in any window to quit.")
    try:
        while True:
            for name, cam in cameras.items():
                try:
                    frame = cam.async_read(timeout_ms=500)
                except Exception as e:  # e.g. TimeoutError while waiting for a frame
                    print(f"[{name}] frame error: {e}")
                    continue

                # LeRobot cameras return RGB frames; OpenCV imshow expects BGR.
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imshow(name, frame_bgr)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 'q' or ESC
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        for name, cam in cameras.items():
            cam.disconnect()
        print("Cameras disconnected.")


if __name__ == "__main__":
    main()
