"""Per-point temporal tracking with explicit observed/predicted/lost states.

The predictor in this module is intentionally limited to the three points that
the Kinect can actually observe: the head and the two hands. The body solver
reconstructs everything else from these anchors after prediction, so a lost
hand never invalidates a still-visible head and never fabricates full-body
tracking.

States follow the project plan:

``observed``
    The point comes from the current depth/IR frame.
``predicted``
    The point is continued for a short, bounded horizon after the last real
    observation.
``lost``
    The prediction horizon expired. The position is held for continuity, but
    confidence is zero and consumers must not treat it as a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping, Optional

from ..model import Joint, PoseFrame, Quaternion, Vec3


POINT_STATES = frozenset({"observed", "predicted", "lost"})
_DEFAULT_MAX_SPEED = {"head": 3.0, "hand_left": 8.0, "hand_right": 8.0}


def _clamp_vector(vector: Vec3, max_length: float) -> Vec3:
    length = vector.length()
    if length > max_length:
        return vector * (max_length / length)
    return vector


@dataclass(frozen=True)
class TrackedPoint:
    """A single observed point with its temporal state and confidence."""

    name: str
    position: Vec3
    confidence: float
    timestamp: float
    source_timestamp: float
    state: str
    age: float
    velocity: Vec3 = Vec3()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("tracked point name must not be empty")
        if self.state not in POINT_STATES:
            raise ValueError(f"invalid point state {self.state!r}")
        if not math.isfinite(self.confidence) or not math.isfinite(self.age):
            raise ValueError("tracked point confidence/age must be finite")
        object.__setattr__(self, "confidence", max(0.0, min(1.0, self.confidence)))
        object.__setattr__(self, "age", max(0.0, self.age))

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "position": self.position.to_dict(),
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "source_timestamp": self.source_timestamp,
            "state": self.state,
            "age": self.age,
            "velocity": self.velocity.to_dict(),
        }

    def to_joint(self) -> Joint:
        source = "tracked" if self.state == "observed" else (
            "predicted" if self.state == "predicted" else "estimated"
        )
        return Joint(self.position, self.confidence, source)


@dataclass(frozen=True)
class TrackedHead:
    """Head position plus a separately confidence-scored orientation."""

    position: TrackedPoint
    rotation: Quaternion
    rotation_confidence: float
    rotation_state: str
    yaw_deg: float
    pitch_deg: float
    roll_deg: float

    def __post_init__(self) -> None:
        if self.rotation_state not in POINT_STATES:
            raise ValueError(f"invalid rotation state {self.rotation_state!r}")
        if not all(math.isfinite(value) for value in (
            self.rotation_confidence, self.yaw_deg, self.pitch_deg, self.roll_deg,
        )):
            raise ValueError("head rotation values must be finite")
        object.__setattr__(self, "rotation_confidence", max(0.0, min(1.0, self.rotation_confidence)))

    def to_dict(self) -> dict[str, object]:
        return {
            "position": self.position.to_dict(),
            "rotation": self.rotation.to_dict(),
            "rotation_confidence": self.rotation_confidence,
            "rotation_state": self.rotation_state,
            "yaw_deg": self.yaw_deg,
            "pitch_deg": self.pitch_deg,
            "roll_deg": self.roll_deg,
        }


@dataclass(frozen=True)
class TrackedPose:
    """Result of per-point tracking for one output timestamp."""

    timestamp: float
    source_timestamp: float
    head: Optional[TrackedHead]
    hands: Mapping[str, TrackedPoint]

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp) or not math.isfinite(self.source_timestamp):
            raise ValueError("tracked pose timestamps must be finite")
        object.__setattr__(self, "hands", MappingProxyType(dict(self.hands)))

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "source_timestamp": self.source_timestamp,
            "head": self.head.to_dict() if self.head else None,
            "hands": {name: point.to_dict() for name, point in self.hands.items()},
        }


@dataclass
class _PointState:
    name: str
    max_speed: float
    last_position: Optional[Vec3] = None
    last_timestamp: Optional[float] = None
    last_confidence: float = 1.0
    velocity: Vec3 = Vec3()
    observed: bool = False
    rotation: Optional[Quaternion] = None
    last_rotation_timestamp: Optional[float] = None
    rotation_confidence: float = 0.0
    angular_velocity: Vec3 = Vec3()


class PointTracker:
    """Track head/hand anchors and predict them for a short dropout.

    Position filtering is adaptive: a confident point follows its measurement
    closely, while a noisy one is smoothed more. Linear and angular velocity
    are clamped so a depth outlier cannot throw a point across the room.
    """

    def __init__(
        self,
        max_prediction: float = 0.25,
        confidence_half_life: float = 0.12,
        max_linear_speed: Mapping[str, float] | None = None,
        max_angular_speed: float = 12.0,
        velocity_reset_gap: float = 0.25,
        min_confidence: float = 0.20,
        head_name: str = "head",
        hand_names: Mapping[str, str] | None = None,
    ) -> None:
        if max_prediction <= 0 or confidence_half_life <= 0:
            raise ValueError("max_prediction and confidence_half_life must be positive")
        if max_angular_speed <= 0 or velocity_reset_gap <= 0:
            raise ValueError("angular speed and reset gap must be positive")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        self.max_prediction = max_prediction
        self.confidence_half_life = confidence_half_life
        self.max_angular_speed = max_angular_speed
        self.velocity_reset_gap = velocity_reset_gap
        self.min_confidence = min_confidence
        self.head_name = head_name
        self.hand_names = dict(hand_names or {"left": "hand_left", "right": "hand_right"})
        if set(self.hand_names) != {"left", "right"}:
            raise ValueError("hand_names must contain left and right")
        speeds = dict(_DEFAULT_MAX_SPEED)
        if max_linear_speed:
            speeds.update({str(name): float(value) for name, value in max_linear_speed.items()})
        if any(value <= 0 for value in speeds.values()):
            raise ValueError("max linear speeds must be positive")
        self._states = {
            name: _PointState(name=name, max_speed=speeds.get(name, 8.0))
            for name in (head_name, *self.hand_names.values())
        }
        self._latest: Optional[PoseFrame] = None

    @property
    def point_names(self) -> tuple[str, ...]:
        return tuple(self._states)

    def _adaptive_alpha(self, confidence: float) -> float:
        # Confident observations are trusted; low-confidence ones are smoothed.
        return min(1.0, max(0.15, 0.40 + 0.55 * max(0.0, min(1.0, confidence))))

    def _observe_point(self, state: _PointState, joint: Joint, timestamp: float) -> None:
        position = joint.position
        if state.last_position is not None and state.last_timestamp is not None:
            gap = timestamp - state.last_timestamp
            if gap <= self.velocity_reset_gap and gap > 1e-6:
                measured = _clamp_vector(
                    (position - state.last_position) * (1.0 / gap), state.max_speed
                )
                alpha = self._adaptive_alpha(joint.confidence)
                state.velocity = state.velocity.lerp(measured, alpha)
                position = state.last_position.lerp(position, alpha)
            else:
                state.velocity = Vec3()
        else:
            state.velocity = Vec3()
        state.last_position = position
        state.last_timestamp = timestamp
        state.last_confidence = joint.confidence
        state.observed = True

    def _observe_rotation(
        self,
        state: _PointState,
        rotation: Quaternion,
        timestamp: float,
        confidence: float,
    ) -> None:
        if state.rotation is not None and state.last_rotation_timestamp is not None:
            gap = timestamp - state.last_rotation_timestamp
            if gap <= self.velocity_reset_gap and gap > 1e-6:
                delta = rotation * state.rotation.conjugate()
                if delta.w < 0.0:
                    delta = Quaternion(-delta.x, -delta.y, -delta.z, -delta.w)
                angle = 2.0 * math.acos(max(-1.0, min(1.0, delta.w)))
                if angle > 1e-9:
                    axis = Vec3(delta.x, delta.y, delta.z).normalized()
                    measured = _clamp_vector(axis * (angle / gap), self.max_angular_speed)
                    alpha = self._adaptive_alpha(state.rotation_confidence or confidence)
                    state.angular_velocity = state.angular_velocity.lerp(measured, alpha)
            else:
                state.angular_velocity = Vec3()
        state.rotation = rotation
        state.last_rotation_timestamp = timestamp
        state.rotation_confidence = max(0.0, min(1.0, confidence))

    def push(self, frame: PoseFrame) -> None:
        if self._latest is not None and frame.timestamp <= self._latest.timestamp:
            raise ValueError("point timestamps must increase monotonically")
        for name, state in self._states.items():
            joint = frame.joints.get(name)
            visible = joint is not None and joint.confidence >= self.min_confidence
            if visible and joint is not None:
                self._observe_point(state, joint, frame.timestamp)
            else:
                state.observed = False
                if (state.last_timestamp is not None
                        and frame.timestamp - state.last_timestamp > self.velocity_reset_gap):
                    state.velocity = Vec3()
        head_state = self._states[self.head_name]
        if frame.head_rotation is not None and frame.joints.get(self.head_name) is not None:
            joint = frame.joints[self.head_name]
            rotation_confidence = (
                frame.head_rotation_confidence
                if frame.head_rotation_confidence is not None
                else joint.confidence
            )
            # Orientation keeps its own confidence: a detector may be certain
            # about where the head is while uncertain about which way it faces.
            if joint.confidence >= self.min_confidence and rotation_confidence > 0.0:
                self._observe_rotation(
                    head_state, frame.head_rotation, frame.timestamp, rotation_confidence
                )
        self._latest = frame

    def _point_estimate(self, state: _PointState, now: float) -> Optional[TrackedPoint]:
        if state.last_position is None or state.last_timestamp is None:
            return None
        age = max(0.0, now - state.last_timestamp)
        if age <= self.max_prediction:
            position = state.last_position + state.velocity * age
            state_name = "observed" if age <= 1e-6 else "predicted"
            confidence = state.last_confidence * math.pow(
                0.5, age / self.confidence_half_life
            )
        else:
            # Stop extrapolating after the horizon instead of letting the point
            # drift forever. The held position keeps output continuity only.
            position = state.last_position + state.velocity * self.max_prediction
            state_name = "lost"
            confidence = 0.0
        return TrackedPoint(
            name=state.name,
            position=position,
            confidence=confidence,
            timestamp=now,
            source_timestamp=state.last_timestamp,
            state=state_name,
            age=age,
            velocity=state.velocity,
        )

    def _head_estimate(self, state: _PointState, now: float) -> Optional[TrackedHead]:
        point = self._point_estimate(state, now)
        if point is None:
            return None
        rotation = state.rotation or Quaternion()
        if state.rotation is None or state.last_rotation_timestamp is None:
            return TrackedHead(point, rotation, 0.0, "lost", *rotation.to_euler_degrees())
        age = max(0.0, now - state.last_rotation_timestamp)
        if age <= self.max_prediction:
            delta = Quaternion.from_axis_angle(state.angular_velocity, age)
            rotation = (delta * state.rotation).normalized()
            rotation_state = "observed" if age <= 1e-6 else "predicted"
            rotation_confidence = state.rotation_confidence * math.pow(
                0.5, age / self.confidence_half_life
            )
        else:
            rotation_state = "lost"
            rotation_confidence = 0.0
        yaw, pitch, roll = rotation.to_euler_degrees()
        return TrackedHead(
            point, rotation, rotation_confidence, rotation_state, yaw, pitch, roll
        )

    def estimate(self, now: float) -> TrackedPose:
        if not math.isfinite(now):
            raise ValueError("now must be finite monotonic seconds")
        if self._latest is not None and now < self._latest.timestamp:
            raise ValueError("now cannot be earlier than the latest tracked frame")
        head_state = self._states[self.head_name]
        head = self._head_estimate(head_state, now)
        hands: dict[str, TrackedPoint] = {}
        timestamps: list[float] = []
        if head_state.last_timestamp is not None:
            timestamps.append(head_state.last_timestamp)
        for side, name in self.hand_names.items():
            point = self._point_estimate(self._states[name], now)
            if point is not None:
                hands[name] = point
                timestamps.append(point.source_timestamp)
        source_timestamp = max(timestamps) if timestamps else now
        return TrackedPose(now, source_timestamp, head, hands)
