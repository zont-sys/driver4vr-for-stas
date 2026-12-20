"""Bounded constant-velocity prediction for brief tracking dropouts."""

from __future__ import annotations

import math
from typing import Optional

from .model import Joint, PoseEstimate, PoseFrame, Quaternion, Vec3
from .tracking.hands import HandVisibilityTracker


class PosePredictor:
    """Predict a short distance into the future and fade confidence on occlusion.

    This deliberately does not attempt long-term pose reconstruction. It keeps
    only two observations, clamps extrapolation, and lets confidence decay so a
    downstream VR bridge can fade/hold a tracker instead of trusting guesses.
    """

    def __init__(
        self,
        prediction_lead: float = 0.035,
        max_extrapolation: float = 0.20,
        confidence_half_life: float = 0.12,
        hand_tracker: HandVisibilityTracker | None = None,
        velocity_smoothing: float = 0.65,
        max_linear_speed: float = 8.0,
        velocity_reset_gap: float = 0.25,
        max_position_extrapolation: float = 1.0,
    ) -> None:
        if prediction_lead < 0 or max_extrapolation <= 0 or confidence_half_life <= 0:
            raise ValueError("prediction timings must be positive (lead may be zero)")
        if not 0 < velocity_smoothing <= 1 or max_linear_speed <= 0 or velocity_reset_gap <= 0 or max_position_extrapolation <= 0:
            raise ValueError("invalid predictor smoothing/speed/gap limit")
        self.prediction_lead = prediction_lead
        self.max_extrapolation = max_extrapolation
        self.confidence_half_life = confidence_half_life
        self.hand_tracker = hand_tracker
        self.velocity_smoothing = velocity_smoothing
        self.max_linear_speed = max_linear_speed
        self.velocity_reset_gap = velocity_reset_gap
        self.max_position_extrapolation = max_position_extrapolation
        self._previous: Optional[PoseFrame] = None
        self._latest: Optional[PoseFrame] = None
        self._root_velocity = Vec3()
        self._joint_velocities: dict[str, Vec3] = {}

    def push(self, frame: PoseFrame) -> None:
        if self._latest and frame.timestamp <= self._latest.timestamp:
            raise ValueError("pose timestamps must increase monotonically")
        old = self._latest
        gap = frame.timestamp - old.timestamp if old else 0.0
        if old is None or gap > self.velocity_reset_gap:
            self._previous = None
            self._root_velocity = Vec3()
            self._joint_velocities.clear()
        else:
            interval = gap
            measured_root = (frame.root_position - old.root_position) / interval
            measured_root = self._clamp_velocity(measured_root)
            self._root_velocity = self._root_velocity.lerp(measured_root, self.velocity_smoothing)
            velocities: dict[str, Vec3] = {}
            for name, joint in frame.joints.items():
                old_joint = old.joints.get(name)
                if old_joint is None:
                    continue
                measured = self._clamp_velocity((joint.position - old_joint.position) / interval)
                velocities[name] = self._joint_velocities.get(name, measured).lerp(measured, self.velocity_smoothing)
            self._joint_velocities = velocities
            self._previous = old
        self._latest = frame
        if self.hand_tracker is not None:
            self.hand_tracker.push(frame)

    def _clamp_velocity(self, velocity: Vec3) -> Vec3:
        speed = velocity.length()
        return velocity * (self.max_linear_speed / speed) if speed > self.max_linear_speed else velocity

    def estimate(self, now: float) -> Optional[PoseEstimate]:
        if not math.isfinite(now):
            raise ValueError("now must be finite monotonic seconds")
        latest = self._latest
        if latest is None:
            return None
        if now < latest.timestamp:
            raise ValueError("now cannot be earlier than the latest pose timestamp")

        target_time = now + self.prediction_lead
        age = now - latest.timestamp
        prediction_horizon = min(
            age + self.prediction_lead,
            self.max_extrapolation,
            self.max_position_extrapolation,
        )
        previous = self._previous
        interval = latest.timestamp - previous.timestamp if previous else 0.0
        can_predict = previous is not None and interval > 1e-5 and prediction_horizon > 0
        translation_horizon = min(prediction_horizon, self.max_position_extrapolation)
        rotation_horizon = min(prediction_horizon, self.max_extrapolation)

        if can_predict:
            position = latest.root_position + self._root_velocity * translation_horizon
            amount = 1.0 + rotation_horizon / interval
            rotation = Quaternion.slerp(previous.rotation, latest.rotation, amount)
        else:
            position = latest.root_position
            rotation = latest.rotation.normalized()

        joints: dict[str, Joint] = {}
        for name, joint in latest.joints.items():
            if can_predict and name in self._joint_velocities:
                joint_position = joint.position + self._joint_velocities[name] * translation_horizon
            else:
                joint_position = joint.position
            joint_confidence = joint.confidence * math.pow(0.5, age / self.confidence_half_life)
            joints[name] = Joint(joint_position, joint_confidence)

        hand_status: dict[str, dict[str, object]] = {}
        if self.hand_tracker is not None:
            for hand in self.hand_tracker.estimate(target_time).values():
                joints[hand.name] = hand.to_joint()
                hand_status[hand.name] = hand.to_dict()

        decay = math.pow(0.5, age / self.confidence_half_life)
        confidence = latest.confidence * decay
        if age > self.max_extrapolation:
            confidence = 0.0
        return PoseEstimate(
            timestamp=target_time,
            source_timestamp=latest.timestamp,
            root_position=position,
            rotation=rotation,
            joints=joints,
            confidence=confidence,
            predicted=prediction_horizon > 1e-6,
            prediction_age=age,
            hand_status=hand_status,
        )
