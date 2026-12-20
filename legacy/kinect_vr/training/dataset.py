"""Torch dataset wrapper for recorded/synthetic depth anchor shards.

The on-disk format is deliberately simple (``.npz`` of arrays) so real
sessions annotated with an external tracker can be mixed with the procedural
data without changing the training code.  Coordinates follow the runtime
contract: metres, x right, y up, z away from the camera towards the person.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..neural_spec import (
    ANCHORS,
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    FEATURE_HEIGHT,
    FEATURE_WIDTH,
    HEATMAP_SIGMA_CELLS,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    STRIDE,
)

_TARGET_FILES = (
    "depth_mm",
    "head_xyz",
    "head_rotation",
    "hand_left_xyz",
    "hand_right_xyz",
    "visible",
    "rotation_confidence",
)

# Valid anchors need their projected centre comfortably inside the grid.
_EDGE_MARGIN_PX = 2.0


def load_shards(paths: Sequence[str | Path]) -> dict[str, np.ndarray]:
    """Concatenate one or more ``.npz`` shards into a single in-memory dict."""
    parts: dict[str, list[np.ndarray]] = {name: [] for name in _TARGET_FILES}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            missing = [name for name in _TARGET_FILES if name not in data.files]
            if missing:
                raise ValueError(f"{path} is missing arrays: {', '.join(missing)}")
            for name in _TARGET_FILES:
                parts[name].append(np.asarray(data[name]))
    merged = {name: np.concatenate(chunks, axis=0) for name, chunks in parts.items()}
    count = merged["depth_mm"].shape[0]
    for name, value in merged.items():
        if value.shape[0] != count:
            raise ValueError(f"shard arrays disagree on sample count for {name}")
    if merged["depth_mm"].shape[1:] != (INPUT_HEIGHT, INPUT_WIDTH):
        raise ValueError(
            f"expected {INPUT_HEIGHT}x{INPUT_WIDTH} depth grids, got {merged['depth_mm'].shape[1:]}"
        )
    return merged


def default_intrinsics() -> tuple[float, float, float, float]:
    """Network-grid intrinsics matching the Kinect medium calibration."""
    from .synthetic_depth import INTRINSICS

    return INTRINSICS.fx, INTRINSICS.fy, INTRINSICS.cx, INTRINSICS.cy


class DepthAnchorDataset:
    """Map-style dataset returning one preprocessed frame and its targets.

    Works with ``torch.utils.data.DataLoader``; it only needs NumPy, so the
    augmentation arithmetic can be unit-tested without PyTorch installed.
    """

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        intrinsics: tuple[float, float, float, float] | None = None,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        self.arrays = arrays
        self.count = int(arrays["depth_mm"].shape[0])
        self.fx, self.fy, self.cx, self.cy = intrinsics or default_intrinsics()
        self.augment = augment
        self._rng = np.random.default_rng(seed)
        self._scale_x = INPUT_WIDTH / float(FEATURE_WIDTH)
        self._scale_y = INPUT_HEIGHT / float(FEATURE_HEIGHT)
        yy, xx = np.meshgrid(
            np.arange(FEATURE_HEIGHT, dtype=np.float32) + 0.5,
            np.arange(FEATURE_WIDTH, dtype=np.float32) + 0.5,
            indexing="ij",
        )
        self._grid_x = xx
        self._grid_y = yy

    def __len__(self) -> int:
        return self.count

    def anchor_positions(self, index: int) -> np.ndarray:
        return np.stack(
            (
                self.arrays["head_xyz"][index],
                self.arrays["hand_left_xyz"][index],
                self.arrays["hand_right_xyz"][index],
            )
        ).astype(np.float32)

    def project(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project metric anchors to feature-map cell-boundary coordinates."""
        xyz = positions.astype(np.float64)
        z = xyz[:, 2]
        safe_z = np.where(z > 1e-3, z, 1.0)
        u = self.fx * xyz[:, 0] / safe_z + self.cx
        v = self.cy - self.fy * xyz[:, 1] / safe_z
        gx = u / self._scale_x
        gy = v / self._scale_y
        in_frame = (
            (z > DEPTH_MIN_M)
            & (z < DEPTH_MAX_M)
            & (u >= _EDGE_MARGIN_PX)
            & (u <= INPUT_WIDTH - 1 - _EDGE_MARGIN_PX)
            & (v >= _EDGE_MARGIN_PX)
            & (v <= INPUT_HEIGHT - 1 - _EDGE_MARGIN_PX)
        )
        return gx.astype(np.float32), gy.astype(np.float32), in_frame

    def _heatmaps(self, gx: np.ndarray, gy: np.ndarray, valid: np.ndarray) -> np.ndarray:
        target = np.zeros((len(ANCHORS), FEATURE_HEIGHT, FEATURE_WIDTH), dtype=np.float32)
        denom = 2.0 * HEATMAP_SIGMA_CELLS * HEATMAP_SIGMA_CELLS
        for anchor in range(len(ANCHORS)):
            if not valid[anchor]:
                continue
            dx = self._grid_x - gx[anchor]
            dy = self._grid_y - gy[anchor]
            target[anchor] = np.exp(-(dx * dx + dy * dy) / denom)
        return target

    def sample(self, index: int) -> dict[str, Any]:
        depth_mm = np.array(self.arrays["depth_mm"][index], dtype=np.float32)
        positions = self.anchor_positions(index)
        rotation = np.array(self.arrays["head_rotation"][index], dtype=np.float32)
        visible = np.array(self.arrays["visible"][index], dtype=bool)
        rotation_confidence = np.float32(self.arrays["rotation_confidence"][index])

        if self.augment:
            rng = self._rng
            # Metric perturbation of the depth map with matching label change:
            # depth scale and offset are indistinguishable from a slightly
            # different camera distance/calibration.
            scale = float(rng.uniform(0.94, 1.06))
            offset_mm = float(rng.uniform(-35.0, 35.0))
            noisy = depth_mm * scale + offset_mm
            noisy += rng.normal(0.0, float(rng.uniform(0.0, 10.0)), size=noisy.shape).astype(np.float32)
            valid_px = depth_mm > 0.0
            depth_mm = np.where(valid_px, np.clip(noisy, 0.0, 65535.0), 0.0)
            positions[:, 2] = positions[:, 2] * scale + offset_mm * 0.001
            positions[:, 0] *= scale
            positions[:, 1] *= scale
            # Random depth dropout speckle.
            drop_p = float(rng.uniform(0.0, 0.015))
            if drop_p > 0.0:
                depth_mm[rng.random(depth_mm.shape) < drop_p] = 0.0
            # Horizontal image mirror: x -> -x, hands swap, rotation becomes
            # S R S with S = diag(-1, 1, 1).
            if rng.random() < 0.5:
                depth_mm = depth_mm[:, ::-1].copy()
                positions[:, 0] *= -1.0
                positions[[1, 2]] = positions[[2, 1]]
                visible[[1, 2]] = visible[[2, 1]]
                mirror = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)
                rotation = mirror @ rotation @ mirror

        image, _ = preprocess_array(depth_mm)
        gx, gy, in_frame = self.project(positions)
        valid = visible & in_frame

        heat = self._heatmaps(gx, gy, valid)
        # Offsets are relative to the containing cell centre; offsets at the
        # GT cell are the only ones supervised.
        gx_clamped = np.clip(gx, 0.0, FEATURE_WIDTH - 1e-4)
        gy_clamped = np.clip(gy, 0.0, FEATURE_HEIGHT - 1e-4)
        cell_x = np.floor(gx_clamped).astype(np.int64)
        cell_y = np.floor(gy_clamped).astype(np.int64)
        offset = np.zeros((len(ANCHORS), 2), dtype=np.float32)
        offset[:, 0] = gx_clamped - (cell_x + 0.5)
        offset[:, 1] = gy_clamped - (cell_y + 0.5)

        return {
            "image": image,
            "heat": heat,
            "valid": valid.astype(np.float32),
            "offset": offset,
            "cell_x": cell_x,
            "cell_y": cell_y,
            "xyz": positions.astype(np.float32),
            "gx": gx_clamped.astype(np.float32),
            "gy": gy_clamped.astype(np.float32),
            "rotation_matrix": rotation.astype(np.float32),
            "rotation_confidence": rotation_confidence.astype(np.float32),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.sample(index)
        import torch

        head_coord = np.stack((sample["gx"][0], sample["gy"][0])).astype(np.float32)
        return {
            "image": torch.from_numpy(sample["image"]),
            "heat": torch.from_numpy(sample["heat"]),
            "valid": torch.from_numpy(sample["valid"]),
            "offset": torch.from_numpy(sample["offset"]),
            "cell_x": torch.from_numpy(sample["cell_x"]),
            "cell_y": torch.from_numpy(sample["cell_y"]),
            "xyz": torch.from_numpy(sample["xyz"]),
            "head_coord": torch.from_numpy(head_coord),
            "rotation_matrix": torch.from_numpy(sample["rotation_matrix"]),
            "rotation_confidence": torch.from_numpy(np.array(sample["rotation_confidence"], dtype=np.float32)),
        }


def preprocess_array(depth_mm: np.ndarray) -> tuple[np.ndarray, float]:
    """Same normalisation as ``kinect_vr.tracking.neural.preprocess_depth``."""
    from ..tracking.neural import preprocess_depth

    return preprocess_depth(depth_mm, INPUT_WIDTH, INPUT_HEIGHT, DEPTH_MIN_M, DEPTH_MAX_M)


def rotation_geodesic_degrees(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Convenience wrapper for evaluation scripts (NumPy, batched)."""
    from ..rotation import geodesic_angle_deg, rotation_6d_to_matrix

    return geodesic_angle_deg(rotation_6d_to_matrix(predicted), target)
