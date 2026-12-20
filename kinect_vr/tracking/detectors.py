"""Detector selection shared by the CLI and the browser GUI.

``geometric`` is the dependency-free baseline, ``neural`` is the compact
depth-only CNN (NumPy runtime, optional CuPy), and ``auto`` uses the neural
detector when its weights file is present and falls back to the baseline
otherwise.  CUDA is never selected implicitly: ``backend="auto"`` maps to CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..model import PoseFrame
from .depth_pose import DepthPoseDetector, KinectDepthIntrinsics
from .neural import NeuralDepthPoseDetector, default_model_path


class HybridDepthPoseDetector:
    """Use neural head orientation and connected-component depth hand tracking.

    The compact CNN supplies the head anchor and its quaternion estimate.
    The geometric detector supplies hand positions when valid depth blobs are
    visible. Neural hand estimates remain a fallback during missed blobs.
    """

    name = "hybrid"

    def __init__(self, neural: NeuralDepthPoseDetector, geometric: DepthPoseDetector) -> None:
        self.neural = neural
        self.geometric = geometric
        self.backend = f"{neural.backend}+blob-cpu"

    def intrinsics_for(self, width: int, height: int) -> KinectDepthIntrinsics:
        return self.neural.intrinsics_for(width, height)

    def detect(self, data: Any, timestamp: float) -> PoseFrame | None:
        neural_frame = self.neural.detect(data, timestamp)
        geometric_frame = self.geometric.detect(data, timestamp)

        if neural_frame is None:
            return geometric_frame
        if geometric_frame is None:
            return neural_frame

        joints = dict(neural_frame.joints)
        for name in ("hand_left", "hand_right"):
            blob_hand = geometric_frame.joints.get(name)
            if blob_hand is not None:
                joints[name] = blob_hand

        return PoseFrame(
            timestamp=neural_frame.timestamp,
            root_position=neural_frame.root_position,
            rotation=neural_frame.rotation,
            joints=joints,
            confidence=neural_frame.confidence,
            head_rotation=neural_frame.head_rotation,
            head_rotation_confidence=neural_frame.head_rotation_confidence,
        )


DETECTOR_CHOICES = ("auto", "hybrid", "neural", "geometric")


def create_detector(
    kind: str = "auto",
    backend: str = "auto",
    model_path: str | Path | None = None,
    intrinsics: KinectDepthIntrinsics | None = None,
) -> Any:
    if kind not in DETECTOR_CHOICES:
        raise ValueError(f"detector must be one of {', '.join(DETECTOR_CHOICES)}")
    if kind == "geometric":
        return DepthPoseDetector(intrinsics=intrinsics, backend=backend)
    resolved = Path(model_path) if model_path is not None else default_model_path()
    if kind == "neural":
        return NeuralDepthPoseDetector(
            model_path=resolved, intrinsics=intrinsics, backend=backend
        )
    if kind == "hybrid":
        neural = NeuralDepthPoseDetector(
            model_path=resolved, intrinsics=intrinsics, backend=backend
        )
        geometric = DepthPoseDetector(intrinsics=intrinsics, backend="cpu")
        return HybridDepthPoseDetector(neural, geometric)
    # auto: use the neural head-orientation estimate together with the
    # connected-component hand tracker when weights are available.
    if resolved.is_file():
        try:
            neural = NeuralDepthPoseDetector(
                model_path=resolved, intrinsics=intrinsics, backend=backend
            )
            geometric = DepthPoseDetector(intrinsics=intrinsics, backend="cpu")
            return HybridDepthPoseDetector(neural, geometric)
        except (ImportError, FileNotFoundError, ValueError):
            pass
    return DepthPoseDetector(intrinsics=intrinsics, backend=backend)
