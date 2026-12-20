"""Two-bone arm IK with reach clamping and a stable elbow pole hint.

The chain is ``shoulder -> elbow -> hand``. With a fixed upper-arm and forearm
length there is a circle of possible elbows; ``pole`` selects the preferred
bend direction. The solver never returns an elbow outside the reachable
segment lengths and reports when the measured hand target had to be clamped.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from ..model import Vec3


@dataclass(frozen=True)
class ArmSolution:
    shoulder: Vec3
    elbow: Vec3
    hand: Vec3
    confidence: float
    clamped: bool
    ambiguous: bool
    reach_ratio: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not math.isfinite(self.reach_ratio):
            raise ValueError("arm solution values must be finite")
        object.__setattr__(self, "confidence", max(0.0, min(1.0, self.confidence)))


def solve_two_bone_ik(
    shoulder: Vec3,
    target: Vec3,
    upper_length: float,
    lower_length: float,
    pole: Vec3,
) -> ArmSolution:
    """Solve shoulder/elbow/hand for a target point.

    ``pole`` is a direction hint in world space (not a point): the elbow is
    placed on the side of the shoulder-hand axis that this direction points to.
    """
    if not math.isfinite(upper_length) or not math.isfinite(lower_length):
        raise ValueError("bone lengths must be finite")
    if upper_length <= 0.0 or lower_length <= 0.0:
        raise ValueError("bone lengths must be positive")

    delta = target - shoulder
    distance = delta.length()
    fallback_direction = Vec3(0.0, -1.0, 0.0)
    direction = delta.normalized(fallback_direction) if distance > 1e-9 else fallback_direction

    min_reach = abs(upper_length - lower_length) + 1e-4
    max_reach = upper_length + lower_length - 1e-4
    clamped = distance > max_reach or distance < min_reach
    effective = max(min_reach, min(max_reach, distance))
    hand = shoulder + direction * effective

    # Law of cosines: distance from the shoulder to the elbow's projection on
    # the shoulder-hand axis.
    along = (upper_length * upper_length - lower_length * lower_length + effective * effective) / (2.0 * effective)
    height_sq = upper_length * upper_length - along * along
    height = math.sqrt(max(0.0, height_sq))

    pole_axis = pole - direction * pole.dot(direction)
    ambiguous = pole_axis.length() < 1e-6
    if ambiguous:
        # Deterministic fallback perpendicular so the elbow never becomes NaN.
        reference = Vec3(0.0, 1.0, 0.0) if abs(direction.y) < 0.9 else Vec3(0.0, 0.0, 1.0)
        pole_axis = reference - direction * reference.dot(direction)
        if pole_axis.length() < 1e-9:
            pole_axis = direction.cross(Vec3(1.0, 0.0, 0.0))
    normal = pole_axis.normalized()
    elbow = shoulder + direction * along + normal * height

    reach_ratio = distance / (upper_length + lower_length)
    confidence = 0.95
    if clamped:
        confidence *= 0.45
    if reach_ratio > 0.97:
        confidence *= 0.80
    if ambiguous:
        confidence *= 0.50
    return ArmSolution(
        shoulder=shoulder,
        elbow=elbow,
        hand=hand,
        confidence=confidence,
        clamped=clamped,
        ambiguous=ambiguous,
        reach_ratio=reach_ratio,
    )
