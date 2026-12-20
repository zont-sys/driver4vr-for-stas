"""Fixed layout shared by the neural detector's training and runtime code.

Only pure constants live here so both the dependency-free runtime (NumPy/
CuPy) and the optional PyTorch training package import the same numbers.
"""

from __future__ import annotations

INPUT_WIDTH = 160
INPUT_HEIGHT = 120
FEATURE_WIDTH = 40
FEATURE_HEIGHT = 30
STRIDE = 4

ANCHORS = ("head", "hand_left", "hand_right")
HEATMAP_SIGMA_CELLS = 1.2

DEPTH_MIN_M = 0.30
DEPTH_MAX_M = 5.0

# Encoder / decoder channel widths of the compact depth-only CNN.
CH_ENCODER = (16, 32, 40, 64, 64)
CH_UP = 32
CH_FUSE1 = 48
CH_FUSE2 = 48
ORIENTATION_HIDDEN = 64

CONV_LAYERS = (
    "enc0",  # 2  -> 16, stride 2   (60x80)
    "enc1",  # 16 -> 32, stride 2   (30x40)
    "enc2",  # 32 -> 40, stride 1   (30x40)
    "enc3",  # 40 -> 64, stride 2   (15x20)
    "enc4",  # 64 -> 64, stride 1   (15x20)
    "up",    # 64 -> 32, stride 1   after 2x nearest upsample (30x40)
    "fuse1", # (32+40) -> 48, 1x1
    "fuse2", # 48 -> 48, 3x3
)
POINT_HEADS = ("heat", "offset", "depth")

MODEL_FORMAT = 1


def scaled_intrinsics(
    fx: float, fy: float, cx: float, cy: float, src_w: int, src_h: int, dst_w: int, dst_h: int
) -> tuple[float, float, float, float]:
    """Scale pinhole intrinsics from a source image size to a working grid."""
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    return fx * sx, fy * sy, cx * sx, cy * sy
