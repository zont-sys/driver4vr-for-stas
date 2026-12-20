"""Build a plausible skeleton from tracked head and hand anchors.

Only the head and hands are measurements. Shoulders, neck, spine, pelvis and
legs are computed from calibration; elbows come from two-bone IK. Every one of
those joints is emitted with ``source="estimated"`` and a lower confidence than
the observed anchors.
"""

from __future__ import annotations

import math
from typing import Mapping, Optional

from ..model import Joint, PoseEstimate, Quaternion, Vec3
from ..tracking.points import TrackedHead, TrackedPoint, TrackedPose
from .arm_ik import solve_two_bone_ik
from .calibration import BodyCalibration


def _smoothstep(amount: float) -> float:
    amount = max(0.0, min(1.0, amount))
    return amount * amount * (3.0 - 2.0 * amount)


def _wrap_angle(radians: float) -> float:
    return (radians + math.pi) % (2.0 * math.pi) - math.pi


def _source_for(point: TrackedPoint) -> str:
    if point.state == "observed":
        return "tracked"
    if point.state == "predicted":
        return "predicted"
    return "estimated"


class BodySolver:
    """Reconstruct the non-observed skeleton from head + hand anchors."""

    def __init__(
        self,
        calibration: BodyCalibration | None = None,
        body_follow: float = 0.15,
        max_body_yaw_speed: float = math.radians(45.0),
        prediction_horizon: float = 0.25,
        neutral_transition: float = 0.20,
        hand_names: Mapping[str, str] | None = None,
    ) -> None:
        if not 0.0 <= body_follow <= 1.0:
            raise ValueError("body_follow must be in [0, 1]")
        if max_body_yaw_speed <= 0 or prediction_horizon <= 0 or neutral_transition <= 0:
            raise ValueError("body solver rates must be positive")
        self.calibration = calibration or BodyCalibration()
        self.body_follow = body_follow
        self.max_body_yaw_speed = max_body_yaw_speed
        self.prediction_horizon = prediction_horizon
        self.neutral_transition = neutral_transition
        self.hand_names = dict(hand_names or {"left": "hand_left", "right": "hand_right"})
        if set(self.hand_names) != {"left", "right"}:
            raise ValueError("hand_names must contain left and right")
        self._neutral_yaw = math.radians(self.calibration.neutral_yaw_deg)
        self._body_yaw = self._neutral_yaw
        self._last_timestamp: Optional[float] = None
        self._elbow_hints: dict[str, Vec3] = {}

    @property
    def body_yaw_rad(self) -> float:
        return self._body_yaw

    def _update_body_yaw(self, head: TrackedHead, timestamp: float) -> None:
        """Let the torso follow head yaw slowly, never copying every turn."""
        target = self._body_yaw
        if head.rotation_state != "lost" and head.rotation_confidence >= 0.35:
            head_yaw = math.radians(head.yaw_deg)
            target = self._neutral_yaw + self.body_follow * _wrap_angle(head_yaw - self._neutral_yaw)
        if self._last_timestamp is None:
            self._last_timestamp = timestamp
            return
        gap = timestamp - self._last_timestamp
        if gap > 0.0:
            # After a long dropout, do not snap the torso to a new angle in one
            # frame. Cap the effective interval used for the rate limit.
            dt = min(gap, 0.1)
            delta = _wrap_angle(target - self._body_yaw)
            limit = self.max_body_yaw_speed * dt
            self._body_yaw = _wrap_angle(self._body_yaw + max(-limit, min(limit, delta)))
        self._last_timestamp = timestamp

    def _estimated(self, position: Vec3, confidence: float) -> Joint:
        return Joint(position, max(0.0, min(1.0, confidence)), "estimated")

    def _neutral_hand(
        self,
        shoulder: Vec3,
        right: Vec3,
        forward: Vec3,
        up: Vec3,
        side: str,
    ) -> Vec3:
        sign = -1.0 if side == "left" else 1.0
        direction = (
            right * (0.80 * sign) - up * 0.45 + forward * 0.30
        ).normalized(Vec3(0.0, -1.0, 0.0))
        arm_length = self.calibration.upper_arm_m + self.calibration.forearm_m
        return shoulder + direction * (0.92 * arm_length)

    def _default_pole(self, right: Vec3, forward: Vec3, up: Vec3, side: str) -> Vec3:
        sign = -1.0 if side == "left" else 1.0
        return (right * (0.80 * sign) - up * 0.55 - forward * 0.20).normalized(
            Vec3(0.0, -1.0, 0.0)
        )

    def _solve_arm(
        self,
        side: str,
        shoulder: Vec3,
        tracked: TrackedPose,
        right: Vec3,
        forward: Vec3,
        up: Vec3,
        shoulder_confidence: float,
    ) -> tuple[dict[str, Joint], dict[str, object]]:
        cal = self.calibration
        name = self.hand_names[side]
        point = tracked.hands.get(name)
        neutral = self._neutral_hand(shoulder, right, forward, up, side)

        if point is not None and point.state != "lost":
            target = point.position
            hand_confidence = point.confidence
            source = _source_for(point)
            status = point.state
        elif point is not None:
            amount = _smoothstep(
                (point.age - self.prediction_horizon) / self.neutral_transition
            )
            target = point.position.lerp(neutral, amount)
            hand_confidence = 0.0
            source = "estimated"
            status = "lost"
        else:
            target = neutral
            hand_confidence = 0.0
            source = "estimated"
            status = "neutral"

        default_pole = self._default_pole(right, forward, up, side)
        previous = self._elbow_hints.get(side)
        if previous is not None and previous.length() > 1e-6:
            pole = (default_pole * 0.55 + previous.normalized() * 0.45).normalized(
                default_pole
            )
        else:
            pole = default_pole

        solution = solve_two_bone_ik(
            shoulder,
            target,
            cal.upper_arm_m,
            cal.forearm_m,
            pole,
        )
        self._elbow_hints[side] = solution.elbow - shoulder

        # The elbow is always reconstructed, even when the hand is measured.
        elbow_confidence = solution.confidence * max(0.12, hand_confidence) * 0.75
        hand_factor = 0.60 if solution.clamped else 1.0
        joints = {
            f"elbow_{side}": Joint(solution.elbow, elbow_confidence, "estimated"),
            name: Joint(
                solution.hand,
                min(0.95, hand_confidence) * hand_factor,
                source,
            ),
        }
        if point is not None:
            hand_status: dict[str, object] = dict(point.to_dict())
            hand_status["status"] = status
        else:
            hand_status = {
                "name": name,
                "position": neutral.to_dict(),
                "confidence": 0.0,
                "timestamp": tracked.timestamp,
                "source_timestamp": tracked.source_timestamp,
                "state": "lost",
                "status": "neutral",
                "age": 0.0,
                "velocity": Vec3().to_dict(),
            }
        hand_status["clamped"] = solution.clamped
        hand_status["shoulder_confidence"] = shoulder_confidence
        return joints, hand_status

    def solve(self, tracked: TrackedPose) -> Optional[PoseEstimate]:
        head = tracked.head
        if head is None:
            return None
        self._update_body_yaw(head, tracked.timestamp)

        cal = self.calibration
        body_rotation = Quaternion.from_yaw(self._body_yaw)
        up = Vec3(0.0, 1.0, 0.0)
        right = body_rotation.rotate(Vec3(1.0, 0.0, 0.0))
        forward = body_rotation.rotate(Vec3(0.0, 0.0, -1.0))

        head_point = head.position
        head_confidence = head_point.confidence
        head_position = head_point.position

        neck_base = head_position - up * cal.neck_m
        shoulder_center = neck_base - up * 0.02
        shoulder_half = cal.shoulder_width_m * 0.5
        shoulder_left = shoulder_center - right * shoulder_half
        shoulder_right = shoulder_center + right * shoulder_half
        spine_mid = shoulder_center - up * (cal.torso_m * 0.22)
        spine_base = shoulder_center - up * (cal.torso_m * 0.55)
        pelvis = shoulder_center - up * cal.torso_m
        hip_half = cal.hip_width_m * 0.5
        hip_left = pelvis - right * hip_half
        hip_right = pelvis + right * hip_half

        # Estimated joints inherit a fraction of the head confidence and are
        # never labelled as tracked.
        neck_confidence = head_confidence * 0.75
        shoulder_confidence = head_confidence * 0.55
        spine_confidence = head_confidence * 0.42
        pelvis_confidence = head_confidence * 0.32
        joints: dict[str, Joint] = {
            "head": Joint(head_position, head_confidence, _source_for(head_point)),
            "neck": self._estimated(neck_base, neck_confidence),
            "shoulder_left": self._estimated(shoulder_left, shoulder_confidence),
            "shoulder_right": self._estimated(shoulder_right, shoulder_confidence),
            "spine_mid": self._estimated(spine_mid, spine_confidence),
            "spine_base": self._estimated(spine_base, spine_confidence * 0.9),
            "pelvis": self._estimated(pelvis, pelvis_confidence),
            "hip_left": self._estimated(hip_left, pelvis_confidence * 0.9),
            "hip_right": self._estimated(hip_right, pelvis_confidence * 0.9),
            "knee_left": self._estimated(
                hip_left - up * cal.thigh_m, pelvis_confidence * 0.7
            ),
            "knee_right": self._estimated(
                hip_right - up * cal.thigh_m, pelvis_confidence * 0.7
            ),
            "ankle_left": self._estimated(
                hip_left - up * (cal.thigh_m + cal.shin_m),
                pelvis_confidence * 0.6,
            ),
            "ankle_right": self._estimated(
                hip_right - up * (cal.thigh_m + cal.shin_m),
                pelvis_confidence * 0.6,
            ),
        }

        hand_status: dict[str, dict[str, object]] = {}
        for side in ("left", "right"):
            arm_joints, status = self._solve_arm(
                side,
                shoulder_left if side == "left" else shoulder_right,
                tracked,
                right,
                forward,
                up,
                shoulder_confidence,
            )
            joints.update(arm_joints)
            hand_status[self.hand_names[side]] = status

        points: dict[str, dict[str, object]] = {"head": head.to_dict()}
        for name, point in tracked.hands.items():
            points[name] = point.to_dict()

        hand_confidences = [
            float(status["confidence"]) for status in hand_status.values()
        ]
        overall = head_confidence * (0.6 + 0.2 * sum(hand_confidences))
        predicted = head_point.state == "predicted" or any(
            point.state == "predicted" for point in tracked.hands.values()
        )

        return PoseEstimate(
            timestamp=tracked.timestamp,
            source_timestamp=tracked.source_timestamp,
            root_position=pelvis,
            rotation=body_rotation,
            joints=joints,
            confidence=min(1.0, overall),
            predicted=predicted,
            prediction_age=head_point.age,
            hand_status=hand_status,
            points=points,
        )
