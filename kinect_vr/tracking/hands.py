"""Intermittent Kinect hand tracking with bounded prediction and reacquisition.

The design follows the useful part of EgoPoser's intermittent-observation
behavior, but is a deterministic geometric module rather than a neural model.
It consumes hand/shoulder joints when a separate detector provides them.

Coordinates are transformed into a body-local frame using PoseFrame.root_position
and PoseFrame.rotation. A missing hand is never represented by (0, 0, 0): it is
either predicted from its last valid local position or moved to a side rest pose.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Optional

from ..model import Joint, PoseFrame, Quaternion, Vec3


@dataclass(frozen=True)
class HandEstimate:
    name: str
    position: Vec3
    confidence: float
    status: str
    visible: bool
    predicted: bool
    loss_age: float
    blended: bool = False

    def to_joint(self) -> Joint:
        return Joint(self.position, self.confidence)

    def to_dict(self) -> dict[str, object]:
        return {
            "position": self.position.to_dict(),
            "confidence": self.confidence,
            "status": self.status,
            "visible": self.visible,
            "predicted": self.predicted,
            "loss_age": self.loss_age,
            "blended": self.blended,
        }


@dataclass
class _HandState:
    last_observed_local: Optional[Vec3] = None
    velocity_local: Vec3 = Vec3()
    last_observed_timestamp: Optional[float] = None
    last_observed_confidence: float = 1.0
    loss_started: Optional[float] = None
    observed: bool = False
    arm_length: float = 0.65
    last_output_world: Optional[Vec3] = None
    blend_start: Optional[float] = None
    blend_from_local: Optional[Vec3] = None
    blend_target_local: Optional[Vec3] = None


class HandVisibilityTracker:
    """Track left/right hands through short Kinect field-of-view losses.

    `hand_names` and `shoulder_names` are intentionally configurable because
    different skeleton detectors use different labels. The default names are
    compatible with this project's normalized PoseFrame format.
    """

    def __init__(
        self,
        hand_names: Mapping[str, str] | None = None,
        shoulder_names: Mapping[str, str] | None = None,
        max_prediction: float = 0.25,
        reacquisition_blend: float = 0.12,
        neutral_transition: float = 0.20,
        velocity_smoothing: float = 0.55,
        min_joint_confidence: float = 0.20,
        default_arm_length: float = 0.65,
    ) -> None:
        if max_prediction <= 0 or reacquisition_blend <= 0 or neutral_transition <= 0:
            raise ValueError("hand transition durations must be positive")
        if not 0 < velocity_smoothing <= 1:
            raise ValueError("velocity_smoothing must be in (0, 1]")
        if default_arm_length <= 0:
            raise ValueError("default_arm_length must be positive")
        self.hand_names = dict(hand_names or {"left": "hand_left", "right": "hand_right"})
        self.shoulder_names = dict(shoulder_names or {"left": "shoulder_left", "right": "shoulder_right"})
        if set(self.hand_names) != {"left", "right"} or set(self.shoulder_names) != {"left", "right"}:
            raise ValueError("hand_names and shoulder_names must contain left and right")
        self.max_prediction = max_prediction
        self.reacquisition_blend = reacquisition_blend
        self.neutral_transition = neutral_transition
        self.velocity_smoothing = velocity_smoothing
        self.min_joint_confidence = min_joint_confidence
        self.default_arm_length = default_arm_length
        self._states = {side: _HandState(arm_length=default_arm_length) for side in ("left", "right")}
        self._latest: Optional[PoseFrame] = None
        self._body_root = Vec3()
        self._body_rotation = Quaternion()

    @staticmethod
    def _to_local(frame: PoseFrame, world_position: Vec3) -> Vec3:
        return frame.rotation.conjugate().rotate(world_position - frame.root_position)

    @staticmethod
    def _to_world(frame: PoseFrame, local_position: Vec3) -> Vec3:
        return frame.root_position + frame.rotation.rotate(local_position)

    def push(self, frame: PoseFrame) -> None:
        if self._latest is not None and frame.timestamp <= self._latest.timestamp:
            raise ValueError("hand frame timestamps must increase monotonically")
        previous_frame = self._latest
        for side, state in self._states.items():
            hand = frame.joints.get(self.hand_names[side])
            is_visible = hand is not None and hand.confidence >= self.min_joint_confidence
            if is_visible and hand is not None:
                local = self._to_local(frame, hand.position)
                previous_local = state.last_observed_local
                previous_time = state.last_observed_timestamp
                if previous_local is not None and previous_time is not None and frame.timestamp > previous_time:
                    measured = (local - previous_local) * (1.0 / (frame.timestamp - previous_time))
                    state.velocity_local = state.velocity_local.lerp(measured, self.velocity_smoothing)
                shoulder = frame.joints.get(self.shoulder_names[side])
                if shoulder is not None:
                    shoulder_local = self._to_local(frame, shoulder.position)
                    length = (local - shoulder_local).length()
                    if 0.30 <= length <= 1.10:
                        state.arm_length = length

                if state.loss_started is not None:
                    old_world = state.last_output_world
                    if old_world is None and state.last_observed_local is not None:
                        old_world = self._body_root + self._body_rotation.rotate(state.last_observed_local)
                    if old_world is not None:
                        state.blend_from_local = self._to_local(frame, old_world)
                        state.blend_target_local = local
                        state.blend_start = frame.timestamp
                state.last_observed_local = local
                state.last_observed_timestamp = frame.timestamp
                state.last_observed_confidence = hand.confidence
                state.loss_started = None
                state.observed = True
            else:
                if state.loss_started is None:
                    state.loss_started = frame.timestamp
                state.observed = False
        self._latest = frame
        self._body_root = frame.root_position
        self._body_rotation = frame.rotation

    @staticmethod
    def _smoothstep(amount: float) -> float:
        amount = max(0.0, min(1.0, amount))
        return amount * amount * (3.0 - 2.0 * amount)

    def _damped_prediction(self, side: str, state: _HandState, age: float) -> Vec3:
        if state.last_observed_local is None:
            return self._neutral_local(side, self._latest)
        damping_time = 0.18
        distance_factor = damping_time * (1.0 - math.exp(-age / damping_time))
        return state.last_observed_local + state.velocity_local * distance_factor

    def _neutral_local(self, side: str, frame: Optional[PoseFrame]) -> Vec3:
        sign = -1.0 if side == "left" else 1.0
        shoulder_local: Optional[Vec3] = None
        if frame is not None:
            shoulder = frame.joints.get(self.shoulder_names[side])
            if shoulder is not None:
                shoulder_local = self._to_local(frame, shoulder.position)
        # A relaxed, slightly forward/downward rest position at the side of the
        # torso. It is never the zero vector, even before a first observation.
        direction = Vec3(sign * 0.86, -0.42, 0.18).normalized()
        if shoulder_local is None:
            shoulder_local = Vec3(sign * 0.18, 1.25, 0.0)
        return shoulder_local + direction * self._states[side].arm_length

    def _estimate_side(self, side: str, now: float) -> HandEstimate:
        state = self._states[side]
        name = self.hand_names[side]
        frame = self._latest
        if frame is None:
            position = self._neutral_local(side, None)
            return HandEstimate(name, position, 0.0, "neutral", False, True, 0.0)

        if state.observed and state.last_observed_local is not None:
            local = state.last_observed_local
            blended = False
            if state.blend_start is not None and state.blend_from_local is not None and state.blend_target_local is not None:
                amount = self._smoothstep((now - state.blend_start) / self.reacquisition_blend)
                local = state.blend_from_local.lerp(state.blend_target_local, amount)
                blended = amount < 1.0
                if not blended:
                    state.blend_start = None
                    state.blend_from_local = None
                    state.blend_target_local = None
            position = self._to_world(frame, local)
            state.last_output_world = position
            return HandEstimate(name, position, state.last_observed_confidence, "reacquiring" if blended else "visible", True, blended, 0.0, blended)

        loss_age = max(0.0, now - (state.loss_started if state.loss_started is not None else now))
        if loss_age <= self.max_prediction:
            local = self._damped_prediction(side, state, loss_age)
            confidence = state.last_observed_confidence * max(0.05, 1.0 - 0.75 * loss_age / self.max_prediction)
            status = "predicted"
        else:
            predicted_at_limit = self._damped_prediction(side, state, self.max_prediction)
            neutral = self._neutral_local(side, frame)
            amount = self._smoothstep((loss_age - self.max_prediction) / self.neutral_transition)
            local = predicted_at_limit.lerp(neutral, amount)
            confidence = 0.15 * (1.0 - amount)
            status = "neutral"
        position = self._to_world(frame, local)
        # Guard only the missing-hand path against the forbidden zero marker.
        if position.length() < 1e-9:
            position = self._to_world(frame, self._neutral_local(side, frame))
        state.last_output_world = position
        return HandEstimate(name, position, confidence, status, False, True, loss_age)

    def estimate(self, now: float) -> Mapping[str, HandEstimate]:
        return {side: self._estimate_side(side, now) for side in ("left", "right")}
