"""Small, dependency-free data model shared by sources and outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Mapping


def _finite(values: tuple[float, ...], label: str) -> None:
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{label} values must be finite")


@dataclass(frozen=True)
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __post_init__(self) -> None:
        _finite((self.x, self.y, self.z), "vector")

    def __add__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> "Vec3":
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __truediv__(self, scalar: float) -> "Vec3":
        if not math.isfinite(scalar) or abs(scalar) < 1e-12:
            raise ValueError("vector divisor must be finite and non-zero")
        return Vec3(self.x / scalar, self.y / scalar, self.z / scalar)

    def __neg__(self) -> "Vec3":
        return Vec3(-self.x, -self.y, -self.z)

    __rmul__ = __mul__

    def length(self) -> float:
        return (self.x * self.x + self.y * self.y + self.z * self.z) ** 0.5

    def normalized(self, fallback: "Vec3" | None = None) -> "Vec3":
        length = self.length()
        if length < 1e-12:
            return fallback if fallback is not None else Vec3()
        return self * (1.0 / length)

    def cross(self, other: "Vec3") -> "Vec3":
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def dot(self, other: "Vec3") -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def lerp(self, other: "Vec3", amount: float) -> "Vec3":
        return self + (other - self) * amount

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z}


@dataclass(frozen=True)
class Quaternion:
    """Unit quaternion in x, y, z, w order."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 1.0

    def __post_init__(self) -> None:
        _finite((self.x, self.y, self.z, self.w), "quaternion")
        length = math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w)
        if length < 1e-12:
            object.__setattr__(self, "x", 0.0)
            object.__setattr__(self, "y", 0.0)
            object.__setattr__(self, "z", 0.0)
            object.__setattr__(self, "w", 1.0)
        else:
            object.__setattr__(self, "x", self.x / length)
            object.__setattr__(self, "y", self.y / length)
            object.__setattr__(self, "z", self.z / length)
            object.__setattr__(self, "w", self.w / length)

    def normalized(self) -> "Quaternion":
        length = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w) ** 0.5
        if length < 1e-12:
            return Quaternion()
        return Quaternion(self.x / length, self.y / length, self.z / length, self.w / length)

    def conjugate(self) -> "Quaternion":
        return Quaternion(-self.x, -self.y, -self.z, self.w)

    def __mul__(self, other: "Quaternion") -> "Quaternion":
        return Quaternion(
            self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
            self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
        )

    def rotate(self, vector: Vec3) -> Vec3:
        """Rotate a vector by this quaternion without external dependencies."""
        q_vector = Vec3(self.x, self.y, self.z)
        twice_cross = q_vector.cross(vector) * 2.0
        return vector + twice_cross * self.w + q_vector.cross(twice_cross)

    @staticmethod
    def slerp(a: "Quaternion", b: "Quaternion", amount: float) -> "Quaternion":
        """Spherical interpolation; amount may exceed 1 for short extrapolation."""
        a, b = a.normalized(), b.normalized()
        dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
        if dot < 0.0:
            b = Quaternion(-b.x, -b.y, -b.z, -b.w)
            dot = -dot
        dot = max(-1.0, min(1.0, dot))
        if dot > 0.9995:
            return Quaternion(
                a.x + amount * (b.x - a.x),
                a.y + amount * (b.y - a.y),
                a.z + amount * (b.z - a.z),
                a.w + amount * (b.w - a.w),
            ).normalized()
        import math

        angle = math.acos(dot)
        sine = math.sin(angle)
        left = math.sin((1.0 - amount) * angle) / sine
        right = math.sin(amount * angle) / sine
        return Quaternion(
            left * a.x + right * b.x,
            left * a.y + right * b.y,
            left * a.z + right * b.z,
            left * a.w + right * b.w,
        ).normalized()

    @staticmethod
    def from_yaw(radians: float) -> "Quaternion":
        import math

        return Quaternion(y=math.sin(radians / 2.0), w=math.cos(radians / 2.0))

    @staticmethod
    def from_axis_angle(axis: Vec3, radians: float) -> "Quaternion":
        """Build a rotation from an axis and an angle in radians."""
        length = axis.length()
        if length < 1e-12 or abs(radians) < 1e-12:
            return Quaternion()
        half = radians / 2.0
        scale = math.sin(half) / length
        return Quaternion(axis.x * scale, axis.y * scale, axis.z * scale, math.cos(half))

    def angular_distance(self, other: "Quaternion") -> float:
        """Smallest rotation angle in radians between two orientations."""
        dot = abs(self.x * other.x + self.y * other.y + self.z * other.z + self.w * other.w)
        return 2.0 * math.acos(max(-1.0, min(1.0, dot)))

    def to_euler_degrees(self) -> tuple[float, float, float]:
        """Return debug-friendly (yaw, pitch, roll) in degrees.

        The convention is the common ZYX decomposition: yaw around +Y, pitch
        around +X, roll around +Z. Quaternions remain the source of truth; the
        angles are only a human-readable view and are not used for prediction.
        """
        sin_pitch = 2.0 * (self.w * self.x - self.y * self.z)
        pitch = math.asin(max(-1.0, min(1.0, sin_pitch)))
        yaw = math.atan2(
            2.0 * (self.w * self.y + self.x * self.z),
            1.0 - 2.0 * (self.x * self.x + self.y * self.y),
        )
        roll = math.atan2(
            2.0 * (self.w * self.z + self.x * self.y),
            1.0 - 2.0 * (self.x * self.x + self.z * self.z),
        )
        return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z, "w": self.w}


@dataclass(frozen=True)
class Joint:
    position: Vec3
    confidence: float = 1.0
    # Origin of this value: directly observed, short-term predicted, or
    # mathematically reconstructed by the body solver.
    source: str = "tracked"

    def __post_init__(self) -> None:
        _finite((self.position.x, self.position.y, self.position.z, self.confidence), "joint")
        if self.source not in {"tracked", "predicted", "estimated"}:
            raise ValueError("joint source must be tracked, predicted, or estimated")
        object.__setattr__(self, "confidence", max(0.0, min(1.0, self.confidence)))

    def to_dict(self) -> dict[str, object]:
        return {
            "position": self.position.to_dict(),
            "confidence": self.confidence,
            "source": self.source,
        }


@dataclass(frozen=True)
class PoseFrame:
    """One observation in world coordinates (metres), timestamped in monotonic seconds."""

    timestamp: float
    root_position: Vec3 = Vec3()
    rotation: Quaternion = Quaternion()
    joints: Mapping[str, Joint] = field(default_factory=dict)
    confidence: float = 1.0
    # Optional head orientation from a detector. ``rotation`` remains the body
    # root orientation; the two must not be conflated. Orientation confidence
    # is reported separately from the head *position* confidence.
    head_rotation: Quaternion | None = None
    head_rotation_confidence: float | None = None

    def __post_init__(self) -> None:
        _finite((float(self.timestamp), self.root_position.x, self.root_position.y,
                 self.root_position.z, self.confidence), "pose frame")
        if not isinstance(self.timestamp, (int, float)):
            raise TypeError("timestamp must be numeric monotonic seconds")
        if self.head_rotation_confidence is not None:
            if not math.isfinite(self.head_rotation_confidence):
                raise ValueError("head rotation confidence must be finite")
            object.__setattr__(
                self,
                "head_rotation_confidence",
                max(0.0, min(1.0, float(self.head_rotation_confidence))),
            )
        joints = dict(self.joints)
        if any(not isinstance(name, str) or not name for name in joints):
            raise ValueError("joint names must be non-empty strings")
        if any(not isinstance(joint, Joint) for joint in joints.values()):
            raise TypeError("joints must map names to Joint values")
        if self.head_rotation is not None and not isinstance(self.head_rotation, Quaternion):
            raise TypeError("head_rotation must be a Quaternion or None")
        object.__setattr__(self, "joints", MappingProxyType(joints))
        object.__setattr__(self, "confidence", max(0.0, min(1.0, self.confidence)))

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "PoseFrame":
        root = value.get("root_position", {})
        rotation = value.get("rotation", {})
        joint_values = value.get("joints", {})
        if not isinstance(root, Mapping) or not isinstance(rotation, Mapping) or not isinstance(joint_values, Mapping):
            raise ValueError("invalid PoseFrame object shape")
        joints: dict[str, Joint] = {}
        for name, joint_value in joint_values.items():
            if not isinstance(name, str) or not isinstance(joint_value, Mapping):
                raise ValueError("invalid joint entry")
            position = joint_value.get("position", {})
            if not isinstance(position, Mapping):
                raise ValueError(f"invalid position for joint {name}")
            joints[name] = Joint(
                Vec3(float(position["x"]), float(position["y"]), float(position["z"])),
                float(joint_value.get("confidence", 1.0)),
                str(joint_value.get("source", "tracked")),
            )
        head_rotation = value.get("head_rotation")
        if head_rotation is not None and not isinstance(head_rotation, Mapping):
            raise ValueError("invalid head_rotation")
        rotation_confidence = value.get("head_rotation_confidence")
        if rotation_confidence is not None and isinstance(rotation_confidence, bool):
            raise ValueError("invalid head_rotation_confidence")
        return cls(
            timestamp=float(value["timestamp"]),
            root_position=Vec3(float(root["x"]), float(root["y"]), float(root["z"])),
            rotation=Quaternion(float(rotation["x"]), float(rotation["y"]), float(rotation["z"]), float(rotation["w"])),
            joints=joints,
            confidence=float(value.get("confidence", 1.0)),
            head_rotation=(
                Quaternion(
                    float(head_rotation["x"]),
                    float(head_rotation["y"]),
                    float(head_rotation["z"]),
                    float(head_rotation["w"]),
                )
                if head_rotation is not None
                else None
            ),
            head_rotation_confidence=(
                float(rotation_confidence) if rotation_confidence is not None else None
            ),
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "timestamp": self.timestamp,
            "root_position": self.root_position.to_dict(),
            "rotation": self.rotation.to_dict(),
            "joints": {name: joint.to_dict() for name, joint in self.joints.items()},
            "confidence": self.confidence,
        }
        if self.head_rotation is not None:
            result["head_rotation"] = self.head_rotation.to_dict()
        if self.head_rotation_confidence is not None:
            result["head_rotation_confidence"] = self.head_rotation_confidence
        return result


@dataclass(frozen=True)
class PoseEstimate:
    timestamp: float
    source_timestamp: float
    root_position: Vec3
    rotation: Quaternion
    joints: Mapping[str, Joint]
    confidence: float
    predicted: bool
    prediction_age: float
    hand_status: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    points: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    format_version: int = 2

    def __post_init__(self) -> None:
        _finite((self.timestamp, self.source_timestamp, self.confidence, self.prediction_age), "pose estimate")
        object.__setattr__(self, "confidence", max(0.0, min(1.0, self.confidence)))
        object.__setattr__(self, "hand_status", MappingProxyType(dict(self.hand_status)))
        object.__setattr__(self, "points", MappingProxyType(dict(self.points)))

    def to_dict(self) -> dict[str, object]:
        return {
            "format_version": self.format_version,
            "timestamp": self.timestamp,
            "source_timestamp": self.source_timestamp,
            "root_position": self.root_position.to_dict(),
            "rotation": self.rotation.to_dict(),
            "joints": {name: joint.to_dict() for name, joint in self.joints.items()},
            "confidence": self.confidence,
            "predicted": self.predicted,
            "prediction_age": self.prediction_age,
            "hand_status": dict(self.hand_status),
            "points": dict(self.points),
        }
