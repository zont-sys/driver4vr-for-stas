"""Tiny depth-only ROI refiner for Driver4VR.

Input:
    roi: float32 [N, 4, 128, 128]
      channel 0: (depth_mm - proposal_depth_mm) / 1000, clipped to [-1, 1]
      channel 1: valid-depth mask in {0, 1}
      channel 2: Gaussian prior centered at the geometric proposal
      channel 3: task plane (0 = head ROI, 1 = hand ROI)

Outputs:
    root_delta: float32 [N, 3], proposal correction in units of 0.5 metres
    head_rotation_6d: float32 [N, 6], continuous 6D rotation representation
    head_confidence: float32 [N, 2], position and orientation confidence logits
    hand_landmarks: float32 [N, 21, 4], XYZ relative to corrected wrist/root in
                    units of 0.25 metres plus per-joint visibility logit

The model is deliberately small. It is an ROI refiner, not a full-frame person
or hand detector. It must not be used without a trained checkpoint.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

MODEL_VERSION = 1
ROI_SIZE = 128
INPUT_CHANNELS = 4
HAND_JOINTS = 21


class SeparableBlock(nn.Module):
    """Depthwise-separable block with an optional residual connection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.SiLU(inplace=True)
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, value: Tensor) -> Tensor:
        result = self.pointwise(self.depthwise(value))
        if self.use_residual:
            result = result + value
        return self.activation(result)


class CompactDepthRefiner(nn.Module):
    """Shared lightweight encoder with head-pose and 21-point hand heads."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            SeparableBlock(16, 16),
            SeparableBlock(16, 24, stride=2),
            SeparableBlock(24, 24),
            SeparableBlock(24, 32, stride=2),
            SeparableBlock(32, 32),
            SeparableBlock(32, 48, stride=2),
            SeparableBlock(48, 48),
            SeparableBlock(48, 64, stride=2),
            SeparableBlock(64, 64),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.shared = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.05),
        )
        self.root_head = nn.Linear(64, 3)
        self.head_rotation_head = nn.Linear(64, 6)
        self.head_confidence_head = nn.Linear(64, 2)
        self.hand_landmark_head = nn.Linear(64, HAND_JOINTS * 4)

        # Start the 6D rotation close to identity. Training must still supervise
        # orientation from a licensed real head-pose dataset.
        with torch.no_grad():
            self.head_rotation_head.weight.zero_()
            self.head_rotation_head.bias.zero_()
            self.head_rotation_head.bias[0] = 1.0
            self.head_rotation_head.bias[4] = 1.0

    def forward(self, roi: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if roi.ndim != 4 or roi.shape[1] != INPUT_CHANNELS:
            raise ValueError("roi must have shape [N, 4, 128, 128]")
        if roi.shape[2] != ROI_SIZE or roi.shape[3] != ROI_SIZE:
            raise ValueError("ROI dimensions must be exactly 128x128")

        features = self.shared(self.encoder(roi))
        root_delta = self.root_head(features)
        head_rotation_6d = self.head_rotation_head(features)
        head_confidence = self.head_confidence_head(features)
        hand_landmarks = self.hand_landmark_head(features).view(-1, HAND_JOINTS, 4)
        return root_delta, head_rotation_6d, head_confidence, hand_landmarks


def parameter_count(model: nn.Module | None = None) -> int:
    network = model if model is not None else CompactDepthRefiner()
    return sum(parameter.numel() for parameter in network.parameters())


if __name__ == "__main__":
    network = CompactDepthRefiner().eval()
    with torch.inference_mode():
        outputs = network(torch.zeros(1, INPUT_CHANNELS, ROI_SIZE, ROI_SIZE))
    print(f"Parameters: {parameter_count(network):,}")
    print("Outputs:", [tuple(output.shape) for output in outputs])
