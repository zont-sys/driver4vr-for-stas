"""Head/hand tracking pipeline: per-point prediction then body reconstruction.

The order matters: only measured anchors are predicted, then the mathematical
solver rebuilds the rest of the skeleton from the predicted anchors. This keeps
a lost hand from corrupting the head and makes provenance explicit in the
output.
"""

from __future__ import annotations

from typing import Mapping, Optional

from ..model import PoseEstimate, PoseFrame
from ..reconstruction.body_solver import BodySolver
from ..reconstruction.calibration import BodyCalibration
from .points import PointTracker, TrackedPose


class TrackingPipeline:
    def __init__(
        self,
        calibration: BodyCalibration | None = None,
        max_prediction: float = 0.25,
        confidence_half_life: float = 0.12,
        max_linear_speed: Mapping[str, float] | None = None,
        max_angular_speed: float = 12.0,
        body_follow: float = 0.15,
    ) -> None:
        self.point_tracker = PointTracker(
            max_prediction=max_prediction,
            confidence_half_life=confidence_half_life,
            max_linear_speed=max_linear_speed,
            max_angular_speed=max_angular_speed,
        )
        self.body_solver = BodySolver(
            calibration=calibration,
            body_follow=body_follow,
            prediction_horizon=max_prediction,
        )

    def push(self, frame: PoseFrame) -> None:
        self.point_tracker.push(frame)

    def tracked(self, now: float) -> TrackedPose:
        return self.point_tracker.estimate(now)

    def estimate(self, now: float) -> Optional[PoseEstimate]:
        return self.body_solver.solve(self.point_tracker.estimate(now))

    def process(self, frame: PoseFrame) -> Optional[PoseEstimate]:
        self.push(frame)
        return self.estimate(frame.timestamp)
