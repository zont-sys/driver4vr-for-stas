"""Export a trained Driver4VR CompactDepthRefiner checkpoint to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import CompactDepthRefiner, INPUT_CHANNELS, ROI_SIZE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("compact_depth_refiner.onnx"))
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state_dict = payload.get("model", payload) if isinstance(payload, dict) else payload
    model = CompactDepthRefiner().cpu().eval()
    model.load_state_dict(state_dict, strict=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, INPUT_CHANNELS, ROI_SIZE, ROI_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=["roi"],
        output_names=[
            "root_delta",
            "head_rotation_6d",
            "head_confidence",
            "hand_landmarks",
        ],
        dynamic_axes={
            "roi": {0: "roi_batch"},
            "root_delta": {0: "roi_batch"},
            "head_rotation_6d": {0: "roi_batch"},
            "head_confidence": {0: "roi_batch"},
            "hand_landmarks": {0: "roi_batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported trained checkpoint to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
