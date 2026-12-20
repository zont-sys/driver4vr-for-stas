"""Compact depth-only CNN for head pose and two hand anchors (PyTorch).

Shared feature extractor + four lightweight output heads:

* Gaussian heatmaps for head / left hand / right hand (3 channels);
* sub-cell offsets (6 channels: dx, dy per anchor);
* anchor depth in metres (3 channels, sigmoid inside the valid range);
* head orientation (6-D continuous rotation + separate confidence logit).

The architecture matches :mod:`kinect_vr.tracking.neural`, which re-implements
inference with plain NumPy/CuPy so runtime does not depend on PyTorch.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..neural_spec import (
    ANCHORS,
    CH_ENCODER,
    CH_FUSE1,
    CH_FUSE2,
    CH_UP,
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    FEATURE_HEIGHT,
    FEATURE_WIDTH,
    ORIENTATION_HIDDEN,
)


class CompactDepthPoseNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c0, c1, c2, c3, c4 = CH_ENCODER
        self.enc0 = nn.Sequential(nn.Conv2d(2, c0, 3, stride=2, padding=1), nn.BatchNorm2d(c0), nn.ReLU(inplace=True))
        self.enc1 = nn.Sequential(nn.Conv2d(c0, c1, 3, stride=2, padding=1), nn.BatchNorm2d(c1), nn.ReLU(inplace=True))
        self.enc2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=1, padding=1), nn.BatchNorm2d(c2), nn.ReLU(inplace=True))
        self.enc3 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.BatchNorm2d(c3), nn.ReLU(inplace=True))
        self.enc4 = nn.Sequential(nn.Conv2d(c3, c4, 3, stride=1, padding=1), nn.BatchNorm2d(c4), nn.ReLU(inplace=True))
        self.up = nn.Sequential(nn.Conv2d(c4, CH_UP, 3, stride=1, padding=1), nn.BatchNorm2d(CH_UP), nn.ReLU(inplace=True))
        self.fuse1 = nn.Sequential(nn.Conv2d(CH_UP + c2, CH_FUSE1, 1), nn.BatchNorm2d(CH_FUSE1), nn.ReLU(inplace=True))
        self.fuse2 = nn.Sequential(nn.Conv2d(CH_FUSE1, CH_FUSE2, 3, padding=1), nn.BatchNorm2d(CH_FUSE2), nn.ReLU(inplace=True))

        self.heat = nn.Conv2d(CH_FUSE2, len(ANCHORS), 1)
        self.offset = nn.Conv2d(CH_FUSE2, 2 * len(ANCHORS), 1)
        self.depth = nn.Conv2d(CH_FUSE2, len(ANCHORS), 1)
        self.orientation_fc1 = nn.Linear(CH_FUSE2, ORIENTATION_HIDDEN)
        self.orientation_fc2 = nn.Linear(ORIENTATION_HIDDEN, 7)

        # Centre the offset head at zero and start heatmap probabilities low
        # so the initial focal loss is well conditioned.
        nn.init.zeros_(self.offset.bias)
        nn.init.constant_(self.heat.bias, -2.0)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.enc0(x)
        h1 = self.enc1(h0)
        h2 = self.enc2(h1)
        h3 = self.enc3(h2)
        h4 = self.enc4(h3)
        up = F.interpolate(h4, scale_factor=2.0, mode="nearest")
        up = self.up(up)
        fused = torch.cat((up, h2), dim=1)
        fused = self.fuse1(fused)
        return self.fuse2(fused)

    @staticmethod
    def _sample(features: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
        """Bilinear sample at cell-boundary coordinates ``(gx, gy)``."""
        nx = gx / FEATURE_WIDTH * 2.0 - 1.0
        ny = gy / FEATURE_HEIGHT * 2.0 - 1.0
        grid = torch.stack((nx, ny), dim=-1).view(-1, 1, 1, 2)
        sampled = F.grid_sample(features, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return sampled.view(features.shape[0], features.shape[1])

    def forward(
        self,
        x: torch.Tensor,
        sample_coords: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        features = self.encode(x)
        heat_logits = self.heat(features)
        offsets = 0.5 * torch.tanh(self.offset(features))
        depth_logits = self.depth(features)

        if sample_coords is None:
            # Same coordinates runtime decoding uses: heatmap peak cell plus
            # the head offset head.  This keeps evaluation identical to the
            # NumPy/CuPy forward pass.
            probability = torch.sigmoid(heat_logits[:, 0]).flatten(1)
            _, index = probability.max(dim=-1)
            cy = torch.div(index, FEATURE_WIDTH, rounding_mode="floor")
            cx = index - cy * FEATURE_WIDTH
            batch_index = torch.arange(heat_logits.shape[0], device=heat_logits.device)
            dx = offsets[batch_index, 0, cy, cx]
            dy = offsets[batch_index, 1, cy, cx]
            gx = cx.to(heat_logits.dtype) + 0.5 + dx
            gy = cy.to(heat_logits.dtype) + 0.5 + dy
        else:
            gx = sample_coords[:, 0]
            gy = sample_coords[:, 1]

        head_feature = self._sample(features, gx, gy)
        hidden = F.relu(self.orientation_fc1(head_feature))
        orientation = self.orientation_fc2(hidden)
        return {
            "heat_logits": heat_logits,
            "offsets": offsets,
            "depth_logits": depth_logits,
            "orientation_6d": orientation[:, :6],
            "rotation_confidence_logit": orientation[:, 6],
        }

    def depth_metres(self, depth_logits: torch.Tensor) -> torch.Tensor:
        return DEPTH_MIN_M + (DEPTH_MAX_M - DEPTH_MIN_M) * torch.sigmoid(depth_logits)


def export_runtime_npz(model: CompactDepthPoseNet, path: str, extra: dict[str, object] | None = None) -> None:
    """Fold BatchNorm and write the NumPy/CuPy runtime weights file."""
    import numpy as np

    model.eval()
    arrays: dict[str, np.ndarray] = {}

    def fold(conv: nn.Conv2d, norm: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
        w = conv.weight.detach().double()
        b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float64)
        gamma = norm.weight.detach().double()
        beta = norm.bias.detach().double()
        mean = norm.running_mean.detach().double()
        var = norm.running_var.detach().double()
        scale = gamma / torch.sqrt(var + norm.eps)
        w_folded = w * scale[:, None, None, None]
        b_folded = (b - mean) * scale + beta
        return w_folded.float().cpu().numpy(), b_folded.float().cpu().numpy()

    blocks = {
        "enc0": model.enc0,
        "enc1": model.enc1,
        "enc2": model.enc2,
        "enc3": model.enc3,
        "enc4": model.enc4,
        "up": model.up,
        "fuse1": model.fuse1,
        "fuse2": model.fuse2,
    }
    for name, block in blocks.items():
        conv, norm = block[0], block[1]
        assert isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d)
        arrays[f"{name}.w"], arrays[f"{name}.b"] = fold(conv, norm)
    for head_name, head in (("heat", model.heat), ("offset", model.offset), ("depth", model.depth)):
        arrays[f"{head_name}.w"] = head.weight.detach().float().cpu().numpy().copy()
        arrays[f"{head_name}.b"] = head.bias.detach().float().cpu().numpy().copy()
    arrays["fc1.w"] = model.orientation_fc1.weight.detach().float().cpu().numpy().copy()
    arrays["fc1.b"] = model.orientation_fc1.bias.detach().float().cpu().numpy().copy()
    arrays["fc2.w"] = model.orientation_fc2.weight.detach().float().cpu().numpy().copy()
    arrays["fc2.b"] = model.orientation_fc2.bias.detach().float().cpu().numpy().copy()

    meta: dict[str, object] = {
        "format": 1,
        "model_name": "compact-depth-anchors-v1",
        "input_width": 160,
        "input_height": 120,
        "feature_width": FEATURE_WIDTH,
        "feature_height": FEATURE_HEIGHT,
        "depth_min_m": DEPTH_MIN_M,
        "depth_max_m": DEPTH_MAX_M,
        "parameter_count": int(model.num_parameters),
    }
    if extra:
        for key, value in extra.items():
            if isinstance(value, (int, float, str, np.number)):
                meta[key] = value
    for key, value in meta.items():
        arrays[key] = np.asarray(value)
    np.savez_compressed(path, **arrays)
