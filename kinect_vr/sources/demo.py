"""Synthetic source used for development only; it never accesses a camera."""

from __future__ import annotations

import math
from typing import Iterator

from ..model import Joint, PoseFrame, Quaternion, Vec3


def demo_frames(duration: float, rate: float = 30.0) -> Iterator[PoseFrame | None]:
    """Yield a subject turning around during a simulated tracking dropout."""
    if duration <= 0 or rate <= 0:
        raise ValueError("duration and rate must be positive")
    count = int(duration * rate)
    for index in range(count):
        timestamp = index / rate
        if 1.5 <= timestamp < 1.8:
            yield None
            continue
        # The subject makes a 180-degree turn across the tracking dropout.
        # This is illustrative: prediction can follow briefly, but cannot know
        # about unobserved changes indefinitely.
        turn_start, turn_duration = 1.25, 0.6
        turn_progress = max(0.0, min(1.0, (timestamp - turn_start) / turn_duration))
        yaw = math.pi * turn_progress
        shoulder_half_width = 0.22
        root = Vec3(0.03 * math.sin(timestamp), 0.0, 2.0)
        rotation = Quaternion.from_yaw(yaw)
        # PoseFrame joints are world-space. Rotate local body anchors along
        # with the root so the synthetic 180-degree turn is geometrically valid.
        joints = {
            "spine_base": Joint(root + rotation.rotate(Vec3(0.0, 0.9, 0.0)), source="estimated"),
            "spine_mid": Joint(root + rotation.rotate(Vec3(0.0, 1.15, 0.0)), source="estimated"),
            "head": Joint(root + rotation.rotate(Vec3(0.0, 1.7, 0.0))),
            "shoulder_left": Joint(root + rotation.rotate(Vec3(-shoulder_half_width, 1.45, 0.0)), source="estimated"),
            "shoulder_right": Joint(root + rotation.rotate(Vec3(shoulder_half_width, 1.45, 0.0)), source="estimated"),
            "hand_left": Joint(root + rotation.rotate(Vec3(
                -shoulder_half_width - 0.12 + 0.10 * math.sin(timestamp * 2.0),
                1.05 + 0.08 * math.sin(timestamp * 1.6),
                -0.18,
            ))),
            "hand_right": Joint(root + rotation.rotate(Vec3(
                shoulder_half_width + 0.12 + 0.10 * math.sin(timestamp * 1.7 + 0.6),
                1.05 + 0.08 * math.cos(timestamp * 1.3),
                -0.18,
            ))),
        }
        yield PoseFrame(
            timestamp=timestamp,
            root_position=root,
            rotation=rotation,
            joints=joints,
            head_rotation=rotation,
        )
