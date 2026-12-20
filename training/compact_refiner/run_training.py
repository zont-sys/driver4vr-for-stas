"""Run the complete local CompactDepthRefiner training pipeline.

This script does not download datasets or invent annotations. It builds ROIs from
manual Kinect annotations, trains the model, and optionally exports the best
checkpoint to ONNX.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = ROOT / "training" / "compact_refiner"


def run(command: list[str]) -> None:
    print("\n>", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("build/compact-refiner-dataset.npz"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("training/compact_refiner/runs/kinect-v1"),
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--roi-variants", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.roi_variants < 1:
        parser.error("epochs, batch-size and roi-variants must be positive")

    dataset = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    output_dir = (
        args.output_dir if args.output_dir.is_absolute()
        else ROOT / args.output_dir
    )
    recordings = (
        args.recordings if args.recordings.is_absolute()
        else ROOT / args.recordings
    )

    if not args.skip_build:
        run([
            sys.executable, str(TRAINING_DIR / "build_dataset.py"),
            "--recordings", str(recordings),
            "--output", str(dataset),
            "--roi-variants", str(args.roi_variants),
        ])
    elif not dataset.is_file():
        parser.error(f"--skip-build requested but dataset does not exist: {dataset}")

    with np.load(dataset, allow_pickle=False) as archive:
        required = {"images", "task", "split", "coord_mask", "depth_mask"}
        missing = required.difference(archive.files)
        if missing:
            parser.error(f"dataset is missing arrays: {', '.join(sorted(missing))}")
        split = archive["split"]
        task = archive["task"]
        coord_mask = archive["coord_mask"]
        depth_mask = archive["depth_mask"]
        print(
            "Dataset summary: "
            f"ROIs={len(split)}, "
            f"train={int(np.count_nonzero(split == 0))}, "
            f"validation={int(np.count_nonzero(split == 1))}, "
            f"test={int(np.count_nonzero(split == 2))}"
        )
        for task_id, name in ((0, "head"), (1, "left hand"), (2, "right hand")):
            selected = task == task_id
            labelled = selected & (coord_mask.any(axis=1) | depth_mask.any(axis=1))
            print(f"  {name}: {int(np.count_nonzero(labelled))} labelled ROIs")
        train_count = int(np.count_nonzero(split == 0))
        validation_count = int(np.count_nonzero(split == 1))
        if train_count < 4 or validation_count == 0:
            parser.error(
                "not enough train/validation samples. Add more manually labelled "
                "frames and independent recording sessions; do not train on "
                "unlabelled or model-generated pseudo-labels."
            )

    run([
        sys.executable, str(TRAINING_DIR / "train.py"),
        "--dataset", str(dataset),
        "--output-dir", str(output_dir),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--device", args.device,
        "--workers", str(args.workers),
    ])

    checkpoint = output_dir / "best.pt"
    if not args.no_export:
        if not checkpoint.is_file():
            raise RuntimeError(f"training finished without best checkpoint: {checkpoint}")
        model_path = ROOT / "models" / "compact_depth_refiner.onnx"
        run([
            sys.executable, str(TRAINING_DIR / "export_onnx.py"),
            "--checkpoint", str(checkpoint),
            "--output", str(model_path),
            "--verify",
        ])

    print("\nTraining pipeline completed.")
    print(f"Checkpoint: {checkpoint}")
    print(f"Metrics: {output_dir / 'metrics.json'}")
    if not args.no_export:
        print(f"ONNX: {ROOT / 'models' / 'compact_depth_refiner.onnx'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
