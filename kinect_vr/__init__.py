"""Cross-platform pose prediction core for Kinect-to-VR tracking."""

from .model import Joint, PoseFrame, PoseEstimate, Quaternion, Vec3
from .predictor import PosePredictor
from .sources.interface import PoseSource
from .tracking.pipeline import TrackingPipeline
from .reconstruction.calibration import BodyCalibration
from .reconstruction.body_solver import BodySolver

__all__ = [
    "BodyCalibration",
    "BodySolver",
    "Joint",
    "PoseFrame",
    "PoseEstimate",
    "PosePredictor",
    "PoseSource",
    "Quaternion",
    "TrackingPipeline",
    "Vec3",
]
