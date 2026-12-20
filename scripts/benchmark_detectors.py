#!/usr/bin/env python3
"""Benchmark geometric vs neural depth-only detectors on synthetic Kinect frames.

No camera is required.  Synthetic 160x120 depth frames are repeated 4x to
640x480 to mimic the live medium-mode ``DEPTH_MM`` input, so preprocessing and
resizing are included in the measured time.

Usage::

    python3 scripts/benchmark_detectors.py
    .venv/bin/python scripts/benchmark_detectors.py          # OpenBLAS NumPy
    python3 scripts/benchmark_detectors.py --backend cuda    # CuPy backend
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kinect_vr.training.synthetic_depth import render_synthetic_frame
from kinect_vr.tracking.depth_pose import DepthPoseDetector
from kinect_vr.tracking.neural import NeuralDepthPoseDetector
from kinect_vr.tracking.pipeline import TrackingPipeline


def _benchmark(detector, frames: list[np.ndarray], warmup: int = 3) -> dict[str, float]:
    """Detector-only and detector + tracker + body solver (full pipeline)."""
    pipeline = TrackingPipeline()
    for index in range(min(warmup, len(frames))):
        observation = detector.detect(frames[index], float(index))
        if observation is not None:
            pipeline.process(observation)
        else:
            pipeline.estimate(float(index))
    times_ms: list[float] = []
    pipeline_ms: list[float] = []
    detections = 0
    for index, depth in enumerate(frames):
        timestamp = float(index)
        started = time.perf_counter()
        observation = detector.detect(depth, timestamp)
        detected_ms = (time.perf_counter() - started) * 1000.0
        times_ms.append(detected_ms)
        detections += int(observation is not None)
        started = time.perf_counter()
        if observation is not None:
            pipeline.process(observation)
        else:
            pipeline.estimate(timestamp)
        pipeline_ms.append(detected_ms + (time.perf_counter() - started) * 1000.0)
    ordered = sorted(times_ms)
    p90 = ordered[min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))]
    return {
        "frames": len(frames),
        "mean_ms": round(statistics.fmean(times_ms), 2),
        "median_ms": round(statistics.median(times_ms), 2),
        "p90_ms": round(p90, 2),
        "max_ms": round(max(times_ms), 2),
        "fps_mean": round(1000.0 / statistics.fmean(times_ms), 1),
        "pipeline_mean_ms": round(statistics.fmean(pipeline_ms), 2),
        "pipeline_fps": round(1000.0 / statistics.fmean(pipeline_ms), 1),
        "detection_rate": round(detections / len(frames), 3),
        "backend": getattr(detector, "backend", "?"),
        "detector": getattr(detector, "name", type(detector).__name__),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--backend",
        action="append",
        choices=("cpu", "cuda"),
        help="neural backend(s) to benchmark; default: cpu and cuda if CuPy works",
    )
    parser.add_argument("--all-detectors", action="store_true", help="also benchmark geometric detector")
    parser.add_argument("--json", action="store_true", help="print only JSON")
    args = parser.parse_args(argv)

    renders = [render_synthetic_frame(args.seed * 1000 + i) for i in range(args.frames)]
    small_frames = [frame.depth_mm for frame in renders]
    large_frames = [np.repeat(np.repeat(depth, 4, axis=0), 4, axis=1) for depth in small_frames]
    results: dict[str, dict[str, float]] = {}

    if args.all_detectors:
        results["geometric_cpu_160x120"] = _benchmark(DepthPoseDetector(backend="cpu"), small_frames)
        results["geometric_cpu_640x480"] = _benchmark(DepthPoseDetector(backend="cpu"), large_frames)

    backends = args.backend
    if backends is None:
        backends = ["cpu"]
        try:
            import cupy as cp  # noqa: F401

            if cp.cuda.runtime.getDeviceCount() > 0:
                backends.append("cuda")
        except Exception:
            pass
    for backend in backends:
        label = f"neural_{backend}_640x480"
        try:
            detector = NeuralDepthPoseDetector(model_path=args.model, backend=backend)
        except Exception as exc:
            results[label] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        results[label] = _benchmark(detector, large_frames)

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for label, values in results.items():
            print(f"{label}: {json.dumps(values, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
