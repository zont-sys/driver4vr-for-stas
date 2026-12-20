"""Detector selection shared by the CLI and the browser GUI.

``geometric`` is the dependency-free baseline, ``neural`` is the compact
depth-only CNN (NumPy runtime, optional CuPy), and ``auto`` uses the neural
detector when its weights file is present and falls back to the baseline
otherwise.  CUDA is never selected implicitly: ``backend="auto"`` maps to CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .depth_pose import DepthPoseDetector, KinectDepthIntrinsics
from .neural import NeuralDepthPoseDetector, default_model_path


DETECTOR_CHOICES = ("auto", "neural", "geometric")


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
    # auto: prefer the neural detector when weights are available.
    if resolved.is_file():
        try:
            return NeuralDepthPoseDetector(
                model_path=resolved, intrinsics=intrinsics, backend=backend
            )
        except (ImportError, FileNotFoundError, ValueError):
            pass
    return DepthPoseDetector(intrinsics=intrinsics, backend=backend)
