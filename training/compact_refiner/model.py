"""Compact spatial depth-ROI network for head localization and 21-point hands.

Input: float32 [N, 4, 128, 128]
  0: (depth_mm - proposal_depth_mm) / 1000, clipped to [-1, 1]
  1: valid-depth mask
  2: Gaussian prior centered on the ROI proposal
  3: task plane: 0=head, 0.5=left hand, 1=right hand

Outputs:
  joint_heatmaps: [N, 21, 32, 32] spatial logits (head uses channel 0)
  joint_depth: [N, 21] depth offsets from proposal depth, in 250 mm units
  joint_visibility: [N, 21] visibility logits
  head_rotation_6d: [N, 6] optional supervised head rotation

The spatial decoder preserves landmark position. The model is a proposal refiner,
not a full-frame person or hand detector.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

MODEL_VERSION = 3
ROI_SIZE = 128
INPUT_CHANNELS = 4
HEATMAP_SIZE = 32
JOINT_COUNT = 21
DEPTH_SCALE_MM = 250.0


class SeparableBlock(nn.Module):
    """Depthwise-separable convolution block."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels, kernel_size=3, stride=stride,
                padding=1, groups=in_channels, bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.use_residual = stride == 1 and in_channels == out_channels
        self.activation = nn.SiLU(inplace=True)

    def forward(self, value: Tensor) -> Tensor:
        result = self.pointwise(self.depthwise(value))
        if self.use_residual:
            result = result + value
        return self.activation(result)


class CompactDepthRefiner(nn.Module):
    """Small shared spatial model for head and hand ROIs."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            SeparableBlock(16, 16),
        )
        self.encoder_32 = SeparableBlock(16, 24, stride=2)
        self.encoder_16 = nn.Sequential(
            SeparableBlock(24, 32, stride=2),
            SeparableBlock(32, 32),
        )
        self.encoder_8 = nn.Sequential(
            SeparableBlock(32, 48, stride=2),
            SeparableBlock(48, 48),
        )
        self.encoder_4 = nn.Sequential(
            SeparableBlock(48, 64, stride=2),
            SeparableBlock(64, 64),
        )

        self.decoder_8 = SeparableBlock(64 + 48, 48)
        self.decoder_16 = SeparableBlock(48 + 32, 32)
        self.decoder_32 = SeparableBlock(32 + 24, 24)
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(24, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, JOINT_COUNT, kernel_size=1),
        )

        self.regression = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.05),
        )
        self.depth_head = nn.Linear(64, JOINT_COUNT)
        self.visibility_head = nn.Linear(64, JOINT_COUNT)
        self.head_rotation_head = nn.Linear(64, 6)
        with torch.no_grad():
            self.head_rotation_head.weight.zero_()
            self.head_rotation_head.bias.copy_(
                torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            )

    @staticmethod
    def _up(value: Tensor, reference: Tensor) -> Tensor:
        return F.interpolate(
            value, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )

    def forward(self, roi: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if roi.ndim != 4 or roi.shape[1] != INPUT_CHANNELS:
            raise ValueError("roi must have shape [N, 4, 128, 128]")
        if roi.shape[2] != ROI_SIZE or roi.shape[3] != ROI_SIZE:
            raise ValueError("ROI dimensions must be exactly 128x128")

        e2 = self.stem(roi)            # 64x64
        e3 = self.encoder_32(e2)       # 32x32
        e4 = self.encoder_16(e3)       # 16x16
        e5 = self.encoder_8(e4)        # 8x8
        e6 = self.encoder_4(e5)        # 4x4

        d5 = self.decoder_8(torch.cat((self._up(e6, e5), e5), dim=1))
        d4 = self.decoder_16(torch.cat((self._up(d5, e4), e4), dim=1))
        d3 = self.decoder_32(torch.cat((self._up(d4, e3), e3), dim=1))
        heatmaps = self.heatmap_head(d3)

        pooled = F.adaptive_avg_pool2d(e6, 1).flatten(1)
        features = self.regression(pooled)
        depth_offsets = self.depth_head(features)
        visibility_logits = self.visibility_head(features)
        head_rotation_6d = self.head_rotation_head(features)
        return heatmaps, depth_offsets, visibility_logits, head_rotation_6d


def softargmax_xy(heatmaps: Tensor, temperature: float = 6.0) -> Tensor:
    """Decode [N,J,H,W] logits into normalized [N,J,2] ROI coordinates."""
    if heatmaps.ndim != 4:
        raise ValueError("heatmaps must have shape [N, J, H, W]")
    batch, joints, height, width = heatmaps.shape
    probabilities = torch.softmax(
        heatmaps.reshape(batch, joints, height * width) * temperature, dim=-1
    )
    xs = torch.linspace(0.0, 1.0, width, device=heatmaps.device, dtype=heatmaps.dtype)
    ys = torch.linspace(0.0, 1.0, height, device=heatmaps.device, dtype=heatmaps.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    x = (probabilities * grid_x.reshape(1, 1, -1)).sum(dim=-1)
    y = (probabilities * grid_y.reshape(1, 1, -1)).sum(dim=-1)
    return torch.stack((x, y), dim=-1)


def rotation_6d_to_matrix(value: Tensor) -> Tensor:
    """Decode a continuous 6D rotation representation to a 3x3 row-basis matrix."""
    if value.shape[-1] != 6:
        raise ValueError("rotation representation must have 6 values")
    first = F.normalize(value[..., 0:3], dim=-1, eps=1e-6)
    second_raw = value[..., 3:6]
    second = F.normalize(
        second_raw - (first * second_raw).sum(dim=-1, keepdim=True) * first,
        dim=-1,
        eps=1e-6,
    )
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-2)


def parameter_count(model: nn.Module | None = None):
    network = model if model is not None else CompactDepthRefiner()
    return sum(parameter.numel() for parameter in network.parameters())


if __name__ == "__main__":
    network = CompactDepthRefiner().eval()
    with torch.inference_mode():
        outputs = network(torch.zeros(2, INPUT_CHANNELS, ROI_SIZE, ROI_SIZE))
    print(f"Parameters: {parameter_count(network):,}")
    print("Outputs:", [tuple(output.shape) for output in outputs])
