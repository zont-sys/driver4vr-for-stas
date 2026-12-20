"""Export a trained CompactDepthRefiner checkpoint to ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model import (
    DEPTH_SCALE_MM,
    HEATMAP_SIZE,
    INPUT_CHANNELS,
    JOINT_COUNT,
    MODEL_VERSION,
    ROI_SIZE,
    CompactDepthRefiner,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("compact_depth_refiner.onnx")
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="check the ONNX graph and compare outputs with ONNX Runtime if installed",
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "model" not in payload:
        parser.error("checkpoint must be produced by train.py and contain a model state")
    if int(payload.get("model_version", -1)) != MODEL_VERSION:
        parser.error(
            f"checkpoint model_version={payload.get('model_version')} is not "
            f"compatible with exporter version {MODEL_VERSION}"
        )

    model = CompactDepthRefiner().cpu().eval()
    model.load_state_dict(payload["model"], strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, INPUT_CHANNELS, ROI_SIZE, ROI_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=["roi"],
        output_names=[
            "joint_heatmaps", "joint_depth", "joint_visibility", "head_rotation_6d"
        ],
        dynamic_axes={
            "roi": {0: "roi_batch"},
            "joint_heatmaps": {0: "roi_batch"},
            "joint_depth": {0: "roi_batch"},
            "joint_visibility": {0: "roi_batch"},
            "head_rotation_6d": {0: "roi_batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    metadata = {
        "model_version": MODEL_VERSION,
        "input": {
            "name": "roi",
            "shape": ["N", INPUT_CHANNELS, ROI_SIZE, ROI_SIZE],
            "channels": [
                "(depth_mm - proposal_depth_mm) / 1000, clipped [-1,1]",
                "valid depth mask",
                "Gaussian proposal prior",
                "task plane: 0=head, 0.5=left hand, 1=right hand",
            ],
        },
        "outputs": {
            "joint_heatmaps": ["N", JOINT_COUNT, HEATMAP_SIZE, HEATMAP_SIZE],
            "joint_depth": ["N", JOINT_COUNT],
            "joint_visibility": ["N", JOINT_COUNT],
            "head_rotation_6d": ["N", 6],
        },
        "depth_scale_mm": DEPTH_SCALE_MM,
        "task_joint_semantics": {
            "head": "channel 0 is head_center; channels 1..20 unused",
            "hand": "wrist, thumb 4, index 4, middle 4, ring 4, pinky 4",
        },
        "coordinate_decode": (
            "softmax over each heatmap; expected x/y in [0,1] ROI coordinates; "
            "depth_mm = proposal_depth_mm + joint_depth * depth_scale_mm"
        ),
        "head_orientation": {
            "output": "head_rotation_6d; 6D continuous rotation representation",
            "trained": int(
                payload.get("training_config", {}).get("head_pose_label_count", 0)
            ) > 0,
            "source": "head_pose.csv",
            "convention": "Rz(roll) @ Ry(yaw) @ Rx(pitch), +X right, +Y down, +Z forward",
        },
        "checkpoint_epoch": int(payload.get("epoch", -1)),
    }
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    if args.verify:
        try:
            import onnx
        except ImportError as exc:
            parser.error("install onnx to use --verify")
        onnx.checker.check_model(onnx.load(str(args.output)))
        try:
            import onnxruntime as ort
        except ImportError:
            print("ONNX checker passed; onnxruntime not installed, skipped runtime comparison")
        else:
            import numpy as np

            sample = np.zeros((2, INPUT_CHANNELS, ROI_SIZE, ROI_SIZE), dtype=np.float32)
            with torch.inference_mode():
                expected = [value.numpy() for value in model(torch.from_numpy(sample))]
            session = ort.InferenceSession(
                str(args.output), providers=["CPUExecutionProvider"]
            )
            actual = session.run(None, {"roi": sample})
            for name, left, right in zip(
                (
                    "joint_heatmaps", "joint_depth", "joint_visibility",
                    "head_rotation_6d",
                ),
                expected,
                actual,
            ):
                maximum_error = float(np.max(np.abs(left - right)))
                if not np.allclose(left, right, rtol=1e-3, atol=1e-4):
                    raise RuntimeError(
                        f"ONNX mismatch for {name}: max abs error {maximum_error}"
                    )
            print("ONNX Runtime CPU output matches PyTorch")

    print(f"Exported trained checkpoint to {args.output}")
    print(f"Model metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
