"""Train the compact depth-only head/hand detector.

Run from the project virtualenv that has PyTorch installed, for example::

    .venv/bin/python -m kinect_vr.training.train --epochs 30

The script generates procedural depth shards if they are missing, trains on a
GPU when one is available (training only; runtime remains CPU-first), keeps
the best checkpoint by validation score, evaluates the untouched test shard
and exports NumPy/CuPy runtime weights to ``models/neural_depth_pose_v1.npz``.
The data split is by shard/seed range (separate generated sessions), never by
adjacent frames of one sequence.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..neural_spec import (
    ANCHORS,
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    FEATURE_HEIGHT,
    FEATURE_WIDTH,
    INPUT_HEIGHT,
    INPUT_WIDTH,
)
from .dataset import DepthAnchorDataset, default_intrinsics, load_shards
from .model import CompactDepthPoseNet, export_runtime_npz


SHARD_SPECS = (
    ("train", 1, 8000),
    ("val", 2, 1000),
    ("test", 3, 1000),
)
# Bump when the procedural renderer itself changes so cached shards are not
# silently reused. v2 adds the stronger face profile and more visible cues.
SHARD_VERSION = "v2"
DETECT_THRESHOLD = 0.35


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_shards(args: argparse.Namespace) -> dict[str, list[Path]]:
    from .synthetic_depth import generate_dataset_file

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[Path]] = {}
    for split, shard_seed, default_count in SHARD_SPECS:
        count = {"train": args.train_samples, "val": args.val_samples, "test": args.test_samples}[split]
        path = data_dir / f"synthetic_{split}_{SHARD_VERSION}_s{shard_seed}_{count}.npz"
        if not path.is_file():
            started = time.perf_counter()
            print(
                f"[data] generating {count} {split} frames -> {path} "
                f"({args.gen_workers} workers)",
                flush=True,
            )
            generate_dataset_file(str(path), count, seed=shard_seed, workers=args.gen_workers)
            print(f"[data] {split} ready in {time.perf_counter() - started:.1f}s", flush=True)
        result[split] = [path]
    if args.extra_train:
        result["train"].extend(Path(p) for p in args.extra_train)
    return result


def rotation_6d_to_matrix_torch(vector: torch.Tensor) -> torch.Tensor:
    """Differentiable 6-D rotation -> rotation matrix (first two columns)."""
    a1, a2 = vector[:, 0:3], vector[:, 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = F.normalize(a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def geodesic_radians(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Smooth rotation error in radians from relative rotation matrices."""
    relative = predicted.transpose(-1, -2) @ target
    trace = relative[:, 0, 0] + relative[:, 1, 1] + relative[:, 2, 2]
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    skew = torch.stack(
        (
            relative[:, 2, 1] - relative[:, 1, 2],
            relative[:, 0, 2] - relative[:, 2, 0],
            relative[:, 1, 0] - relative[:, 0, 1],
        ),
        dim=-1,
    )
    sine = 0.5 * torch.linalg.vector_norm(skew, dim=-1)
    return torch.atan2(sine, cosine)


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    orientation_weight: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch_size = batch["image"].shape[0]
    device = batch["image"].device
    heat_logits = outputs["heat_logits"]
    heat_prob = torch.sigmoid(heat_logits)
    target = batch["heat"]
    anchor_valid = batch["valid"]
    num_valid = anchor_valid.sum().clamp(min=1.0)

    # CenterNet-style focal loss: only the ground-truth centre cell is a
    # positive; the Gaussian target acts as a spatial prior that down-weights
    # the negative penalty near the anchor.  This produces sharp peaks so the
    # runtime argmax lands on the right cell and the offset head learns the
    # sub-cell residual.
    batch_size, anchors = target.shape[0], target.shape[1]
    b = torch.arange(batch_size, device=device)[:, None]
    a = torch.arange(anchors, device=device)[None, :]
    cx = batch["cell_x"]
    cy = batch["cell_y"]
    center = torch.zeros_like(target)
    center[b, a, cy, cx] = anchor_valid
    neg = (1.0 - target).pow(4)
    softplus_pos = F.softplus(-heat_logits)  # -log(sigmoid(x))
    softplus_neg = F.softplus(heat_logits)   # -log(1 - sigmoid(x))
    pos_loss = center * (1.0 - heat_prob).pow(2) * softplus_pos
    neg_loss = neg * heat_prob.pow(2) * softplus_neg
    heat_loss = (pos_loss.sum() + neg_loss.sum()) / num_valid

    # Per-anchor losses evaluated at the ground-truth cell.
    offsets = outputs["offsets"].view(batch_size, len(ANCHORS), 2, FEATURE_HEIGHT, FEATURE_WIDTH)
    pred_offset = offsets[b, a, :, cy, cx].permute(0, 1, 2)  # (B, A, 2)
    offset_diff = F.smooth_l1_loss(pred_offset, batch["offset"], reduction="none", beta=0.1).sum(dim=-1)
    offset_loss = (offset_diff * anchor_valid).sum() / num_valid

    depth_logits = outputs["depth_logits"]
    z_pred = DEPTH_MIN_M + (DEPTH_MAX_M - DEPTH_MIN_M) * torch.sigmoid(depth_logits)
    z_cell = z_pred[b, a, cy, cx]
    depth_diff = F.smooth_l1_loss(z_cell, batch["xyz"][:, :, 2], reduction="none", beta=0.02)
    depth_loss = (depth_diff * anchor_valid).sum() / num_valid

    # Orientation head: geodesic error on rotation + separate confidence BCE.
    rot_matrix_pred = rotation_6d_to_matrix_torch(outputs["orientation_6d"])
    angle = geodesic_radians(rot_matrix_pred, batch["rotation_matrix"])
    head_valid = anchor_valid[:, 0]
    orient_loss = (angle * head_valid).sum() / head_valid.sum().clamp(min=1.0)
    rot_conf_logit = outputs["rotation_confidence_logit"]
    rot_conf_target = batch["rotation_confidence"]
    conf_bce = F.binary_cross_entropy_with_logits(rot_conf_logit, rot_conf_target, reduction="none")
    rot_conf_loss = (conf_bce * head_valid).sum() / head_valid.sum().clamp(min=1.0)

    total = (
        heat_loss * 1.0
        + offset_loss * 2.0
        + depth_loss * 1.0
        + orient_loss * orientation_weight
        + rot_conf_loss * 0.5
    )
    parts = {
        "heat": float(heat_loss.detach()),
        "offset": float(offset_loss.detach()),
        "depth": float(depth_loss.detach()),
        "orient_deg": float(torch.rad2deg(orient_loss.detach())),
        "rot_conf": float(rot_conf_loss.detach()),
    }
    return total, parts


def sample_maps(maps: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
    """Bilinear sample ``(B, C, H, W)`` at cell-boundary coordinates (B,)."""
    nx = gx / FEATURE_WIDTH * 2.0 - 1.0
    ny = gy / FEATURE_HEIGHT * 2.0 - 1.0
    grid = torch.stack((nx, ny), dim=-1).view(-1, 1, 1, 2)
    sampled = F.grid_sample(maps, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled.view(maps.shape[0], maps.shape[1])


def decode_outputs(
    outputs: dict[str, torch.Tensor],
    intrinsics: tuple[float, float, float, float],
) -> dict[str, torch.Tensor]:
    """Convert raw network outputs to probabilities, 3-D positions and rotation."""
    heat_logits = outputs["heat_logits"]
    batch_size = heat_logits.shape[0]
    device = heat_logits.device
    heat_prob = torch.sigmoid(heat_logits)
    flat = heat_prob.view(batch_size, len(ANCHORS), -1)
    probability, index = flat.max(dim=-1)
    cy = torch.div(index, FEATURE_WIDTH, rounding_mode="floor")
    cx = index - cy * FEATURE_WIDTH
    offsets = outputs["offsets"].view(batch_size, len(ANCHORS), 2, FEATURE_HEIGHT, FEATURE_WIDTH)
    b = torch.arange(batch_size, device=device)[:, None]
    a = torch.arange(len(ANCHORS), device=device)[None, :]
    dx = offsets[b, a, 0, cy, cx]
    dy = offsets[b, a, 1, cy, cx]
    gx = cx.to(heat_logits.dtype) + 0.5 + dx
    gy = cy.to(heat_logits.dtype) + 0.5 + dy

    depth_planes = DEPTH_MIN_M + (DEPTH_MAX_M - DEPTH_MIN_M) * torch.sigmoid(outputs["depth_logits"])
    z = sample_maps(
        depth_planes.reshape(batch_size * len(ANCHORS), 1, FEATURE_HEIGHT, FEATURE_WIDTH),
        gx.reshape(-1),
        gy.reshape(-1),
    ).view(batch_size, len(ANCHORS))
    u = gx * (INPUT_WIDTH / FEATURE_WIDTH)
    v = gy * (INPUT_HEIGHT / FEATURE_HEIGHT)
    fx, fy, cx_i, cy_i = intrinsics
    x3 = (u - cx_i) * z / fx
    y3 = (cy_i - v) * z / fy
    xyz = torch.stack((x3, y3, z), dim=-1)
    rotation = rotation_6d_to_matrix_torch(outputs["orientation_6d"])
    rot_conf = torch.sigmoid(outputs["rotation_confidence_logit"])
    return {"prob": probability, "xyz": xyz, "rotation": rotation, "rot_conf": rot_conf}


class _MetricsAccumulator:
    """Simple per-anchor accumulator that keeps the code easy to audit."""

    def __init__(self) -> None:
        self.errors: list[list[np.ndarray]] = [[] for _ in ANCHORS]
        self.hits = np.zeros(len(ANCHORS))
        self.total = np.zeros(len(ANCHORS))
        self.fp = np.zeros(len(ANCHORS))
        self.neg = np.zeros(len(ANCHORS))
        self.orient: list[np.ndarray] = []
        self.orient_front: list[np.ndarray] = []
        self.orient_back: list[np.ndarray] = []
        self.orient_confident: list[np.ndarray] = []
        self.rot_conf_abs: list[np.ndarray] = []

    def add(self, decoded: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> None:
        prob = decoded["prob"].detach().cpu().numpy()
        xyz = decoded["xyz"].detach().cpu().numpy()
        gt_xyz = batch["xyz"].detach().cpu().numpy()
        gt_valid = batch["valid"].detach().cpu().numpy() > 0.5
        detected = prob >= DETECT_THRESHOLD
        error_cm = np.linalg.norm(xyz - gt_xyz, axis=-1) * 100.0
        for anchor in range(len(ANCHORS)):
            gt_anchor = gt_valid[:, anchor]
            det_anchor = detected[:, anchor]
            self.total[anchor] += float(gt_anchor.sum())
            hit = gt_anchor & det_anchor
            self.hits[anchor] += float(hit.sum())
            self.errors[anchor].append(error_cm[hit, anchor])
            self.fp[anchor] += float((~gt_anchor & det_anchor).sum())
            self.neg[anchor] += float((~gt_anchor).sum())
        head_valid = gt_valid[:, 0]
        if head_valid.any():
            from ..rotation import geodesic_angle_deg

            pred_rot = decoded["rotation"].detach().cpu().numpy()
            gt_rot = batch["rotation_matrix"].detach().cpu().numpy()
            angle = geodesic_angle_deg(pred_rot, gt_rot)
            target_conf = batch["rotation_confidence"].detach().cpu().numpy()
            predicted_conf = decoded["rot_conf"].detach().cpu().numpy()
            self.orient.append(angle[head_valid])
            front = head_valid & (target_conf >= 0.9)
            back = head_valid & (target_conf < 0.9)
            if front.any():
                self.orient_front.append(angle[front])
            if back.any():
                self.orient_back.append(angle[back])
            confident = head_valid & (predicted_conf >= 0.5)
            if confident.any():
                self.orient_confident.append(angle[confident])
            self.rot_conf_abs.append(np.abs(predicted_conf - target_conf)[head_valid])

    @staticmethod
    def _cat(chunks: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)

    def summary(self) -> dict[str, Any]:
        def stats(chunks: list[np.ndarray]) -> dict[str, float | None]:
            values = self._cat(chunks)
            if values.size == 0:
                return {"mean": None, "median": None, "p90": None}
            return {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "p90": float(np.percentile(values, 90)),
            }

        anchors: dict[str, Any] = {}
        for index, name in enumerate(ANCHORS):
            values = self._cat(self.errors[index])
            anchors[name] = {
                "detection_rate": float(self.hits[index] / self.total[index]) if self.total[index] > 0 else None,
                "position_mean_cm": float(values.mean()) if values.size else None,
                "position_median_cm": float(np.median(values)) if values.size else None,
                "position_p90_cm": float(np.percentile(values, 90)) if values.size else None,
                "false_positive_rate": float(self.fp[index] / self.neg[index]) if self.neg[index] > 0 else None,
            }
        orientation = {
            "mean_deg": stats(self.orient)["mean"],
            "median_deg": stats(self.orient)["median"],
            "front_mean_deg": stats(self.orient_front)["mean"],
            "back_mean_deg": stats(self.orient_back)["mean"],
            "confident_mean_deg": stats(self.orient_confident)["mean"],
            "rotation_confidence_mae": float(self._cat(self.rot_conf_abs).mean())
            if self._cat(self.rot_conf_abs).size
            else None,
        }
        return {"anchors": anchors, "orientation": orientation}

    def score(self) -> float:
        s = self.summary()
        means = [
            s["anchors"][name]["position_mean_cm"]
            for name in ANCHORS
            if s["anchors"][name]["position_mean_cm"] is not None
        ]
        rates = [
            s["anchors"][name]["detection_rate"]
            for name in ANCHORS
            if s["anchors"][name]["detection_rate"] is not None
        ]
        if not means or not rates:
            return float("inf")
        orient = s["orientation"]["front_mean_deg"] or s["orientation"]["mean_deg"] or 0.0
        return float(np.mean(means) + 0.5 * orient + 30.0 * (1.0 - float(np.mean(rates))))


@torch.no_grad()
def evaluate(
    model: CompactDepthPoseNet,
    dataset: DepthAnchorDataset,
    device: torch.device,
    intrinsics: tuple[float, float, float, float],
    batch_size: int = 128,
) -> tuple[dict[str, Any], float]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate,
    )
    accumulator = _MetricsAccumulator()
    for batch in loader:
        image = batch["image"].to(device)
        outputs = model(image, sample_coords=None)
        decoded = decode_outputs(outputs, intrinsics)
        accumulator.add(decoded, batch)
    return accumulator.summary(), accumulator.score()


def _collate(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([sample[key] for sample in samples], dim=0) for key in samples[0]}


def train_epoch(
    model: CompactDepthPoseNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    orientation_weight: float = 2.0,
) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {}
    count = 0
    for batch in loader:
        image = batch["image"].to(device)
        moved = {
            key: value.to(device)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }
        # Teacher-forced orientation sampling at the GT head cell keeps the
        # rotation head well-conditioned during the first epochs.
        outputs = model(image, sample_coords=moved["head_coord"])
        loss, parts = compute_loss(outputs, moved, orientation_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        for key, value in parts.items():
            totals[key] = totals.get(key, 0.0) + value
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach())
        count += 1
    return {key: value / max(1, count) for key, value in totals.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train compact depth-only head/hand detector")
    parser.add_argument("--data-dir", default="data/neural", help="directory with .npz depth shards")
    parser.add_argument("--out", default="models/neural_depth_pose_v1.npz", help="runtime weights output")
    parser.add_argument("--checkpoint", default="models/neural_depth_pose_v1.pt", help="best checkpoint path")
    parser.add_argument("--metrics-out", default="models/neural_depth_pose_v1.metrics.json")
    parser.add_argument("--train-samples", type=int, default=8000)
    parser.add_argument("--val-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=1000)
    parser.add_argument("--gen-workers", type=int, default=8)
    parser.add_argument("--extra-train", action="append", help="extra annotated .npz shard(s) for training")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--orientation-weight", type=float, default=2.0)
    parser.add_argument("--resume", default=None, help="checkpoint (.pt) to start from")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-train-augment", action="store_true")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--evaluate-test-each", type=int, default=0, help="also run test metrics every N epochs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested for training but torch.cuda.is_available() is False")
    device = torch.device(
        "cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    )
    if device.type == "cuda":
        print(f"[device] training on {torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("[device] training on CPU", flush=True)

    if args.skip_generation:
        data_dir = Path(args.data_dir)
        shards: dict[str, list[Path]] = {}
        for split, shard_seed, default_count in SHARD_SPECS:
            count = {"train": args.train_samples, "val": args.val_samples, "test": args.test_samples}[split]
            shards[split] = [data_dir / f"synthetic_{split}_{SHARD_VERSION}_s{shard_seed}_{count}.npz"]
        if args.extra_train:
            shards["train"].extend(Path(p) for p in args.extra_train)
    else:
        shards = ensure_shards(args)

    intrinsics = default_intrinsics()
    train_arrays = load_shards(shards["train"])
    val_arrays = load_shards(shards["val"])
    test_arrays = load_shards(shards["test"])
    print(
        f"[data] train={train_arrays['depth_mm'].shape[0]} val={val_arrays['depth_mm'].shape[0]} "
        f"test={test_arrays['depth_mm'].shape[0]}",
        flush=True,
    )
    train_dataset = DepthAnchorDataset(
        train_arrays, intrinsics=intrinsics, augment=not args.no_train_augment, seed=args.seed
    )
    val_dataset = DepthAnchorDataset(val_arrays, intrinsics=intrinsics, augment=False)
    test_dataset = DepthAnchorDataset(test_arrays, intrinsics=intrinsics, augment=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        collate_fn=_collate,
    )

    model = CompactDepthPoseNet().to(device)
    if args.resume:
        start = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(start["model"])
        model.to(device)
        print(f"[resume] {args.resume} (epoch {start.get('epoch')})", flush=True)
    print(f"[model] parameters: {model.num_parameters:,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    output_path = Path(args.out)
    checkpoint_path = Path(args.checkpoint)
    metrics_path = Path(args.metrics_out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_score = float("inf")
    best_epoch = -1
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    test_every = max(0, args.evaluate_test_each)

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        train_stats = train_epoch(
            model, train_loader, optimizer, device, args.orientation_weight
        )
        scheduler.step()
        val_metrics, val_score = evaluate(model, val_dataset, device, intrinsics, args.eval_batch_size)
        elapsed = time.perf_counter() - started
        record: dict[str, Any] = {
            "epoch": epoch,
            "seconds": round(elapsed, 2),
            "lr": optimizer.param_groups[0]["lr"],
            "train": {k: round(v, 4) for k, v in train_stats.items()},
            "val_score": round(val_score, 4),
            "val": val_metrics,
        }
        if test_every and epoch % test_every == 0:
            _, test_score = evaluate(model, test_dataset, device, intrinsics, args.eval_batch_size)
            record["test_score"] = round(test_score, 4)
        history.append(record)
        head_m = val_metrics["anchors"]["head"]
        head_err = (
            f"{head_m['position_mean_cm']:.2f}cm"
            if head_m["position_mean_cm"] is not None
            else "n/a"
        )
        head_det = head_m["detection_rate"]
        head_det_text = f"{head_det:.2f}" if head_det is not None else "n/a"
        orient_front = val_metrics["orientation"]["front_mean_deg"]
        orient_text = f"{orient_front:.1f}deg" if orient_front is not None else "n/a"
        print(
            f"[epoch {epoch:02d}/{args.epochs}] {elapsed:5.1f}s loss={train_stats.get('loss', 0):.3f} "
            f"head={head_err} det={head_det_text} orient={orient_text} "
            f"score={val_score:.2f}",
            flush=True,
        )
        if val_score < best_score:
            best_score = val_score
            best_epoch = epoch
            best_metrics = val_metrics
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "val_score": val_score,
                    "args": vars(args),
                    "intrinsics": intrinsics,
                },
                checkpoint_path,
            )

    print(f"[best] epoch {best_epoch} val_score={best_score:.3f}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    test_metrics, test_score = evaluate(model, test_dataset, device, intrinsics, args.eval_batch_size)
    print("[test]", json.dumps(test_metrics, indent=2), flush=True)
    export_runtime_npz(
        model.cpu(),
        str(output_path),
        extra={
            "train_epochs": args.epochs,
            "best_epoch": best_epoch,
            "val_position_score": float(best_score),
            "test_position_score": float(test_score),
            "training_samples": int(train_arrays["depth_mm"].shape[0]),
        },
    )
    print(f"[export] runtime weights -> {output_path} ({output_path.stat().st_size} bytes)", flush=True)
    report = {
        "model": str(output_path),
        "parameters": model.num_parameters,
        "best_epoch": best_epoch,
        "val_metrics": best_metrics,
        "val_score": best_score,
        "test_metrics": test_metrics,
        "test_score": test_score,
        "history": history,
        "notes": (
            "Metrics are measured on procedurally rendered depth-only frames "
            "(synthetic sphere-person), not on real Kinect recordings."
        ),
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[report] {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
