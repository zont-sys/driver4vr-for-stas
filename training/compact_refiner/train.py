"""Train CompactDepthRefiner from build_dataset.py output."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model import (
    DEPTH_SCALE_MM,
    HEATMAP_SIZE,
    INPUT_CHANNELS,
    JOINT_COUNT,
    MODEL_VERSION,
    ROI_SIZE,
    CompactDepthRefiner,
    parameter_count,
    rotation_6d_to_matrix,
    softargmax_xy,
)


class RoiDataset(Dataset):
    def __init__(
        self, arrays: dict[str, np.ndarray], indices: np.ndarray, augment: bool
    ) -> None:
        self.arrays = arrays
        self.indices = indices.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> dict[str, Tensor]:
        index = int(self.indices[item])
        image = torch.from_numpy(self.arrays["images"][index].astype(np.float32))
        depth = torch.from_numpy(self.arrays["joint_depth"][index].astype(np.float32).copy())

        if self.augment:
            valid = image[1] > 0.5
            proposal_shift_mm = random.uniform(-25.0, 25.0)
            image[0] = torch.where(
                valid, image[0] - proposal_shift_mm / 1000.0, image[0]
            )
            depth[self.arrays["depth_mask"][index]] -= (
                proposal_shift_mm / DEPTH_SCALE_MM
            )
            image[0] += torch.randn_like(image[0]) * 0.008 * image[1]
            if random.random() < 0.12:
                height, width = image.shape[-2:]
                hole_w = random.randint(5, 18)
                hole_h = random.randint(5, 18)
                x0 = random.randint(0, width - hole_w)
                y0 = random.randint(0, height - hole_h)
                image[0, y0:y0 + hole_h, x0:x0 + hole_w] = 0.0
                image[1, y0:y0 + hole_h, x0:x0 + hole_w] = 0.0

        return {
            "image": image,
            "head_rotation_6d": torch.from_numpy(
                self.arrays["head_rotation_6d"][index].astype(np.float32)
            ),
            "head_rotation_mask": torch.tensor(
                bool(self.arrays["head_rotation_mask"][index]), dtype=torch.bool
            ),
            "joint_xy": torch.from_numpy(self.arrays["joint_xy"][index].astype(np.float32)),
            "joint_depth": depth,
            "coord_mask": torch.from_numpy(self.arrays["coord_mask"][index].astype(np.bool_)),
            "depth_mask": torch.from_numpy(self.arrays["depth_mask"][index].astype(np.bool_)),
            "visibility": torch.from_numpy(self.arrays["visibility"][index].astype(np.float32)),
            "visibility_mask": torch.from_numpy(
                self.arrays["visibility_mask"][index].astype(np.bool_)
            ),
            "task": torch.tensor(int(self.arrays["task"][index]), dtype=torch.int64),
            "roi_span_px": torch.tensor(
                float(self.arrays["roi_span_px"][index]), dtype=torch.float32
            ),
        }


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    weights = mask.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def make_target_heatmaps(joint_xy: Tensor, coord_mask: Tensor) -> Tensor:
    batch = joint_xy.shape[0]
    axis = torch.linspace(
        0.0, 1.0, HEATMAP_SIZE, device=joint_xy.device, dtype=joint_xy.dtype
    )
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    dx = (
        xx.view(1, 1, HEATMAP_SIZE, HEATMAP_SIZE)
        - joint_xy[:, :, 0].view(batch, JOINT_COUNT, 1, 1)
    )
    dy = (
        yy.view(1, 1, HEATMAP_SIZE, HEATMAP_SIZE)
        - joint_xy[:, :, 1].view(batch, JOINT_COUNT, 1, 1)
    )
    sigma = 1.5 / (HEATMAP_SIZE - 1)
    target = torch.exp(-0.5 * (dx.square() + dy.square()) / (sigma * sigma))
    target = target * coord_mask.to(target.dtype).view(batch, JOINT_COUNT, 1, 1)
    return target / target.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def compute_loss(
    outputs: tuple[Tensor, Tensor, Tensor, Tensor],
    batch: dict[str, Tensor],
) -> tuple[Tensor, dict[str, Tensor]]:
    heatmap_logits, depth_prediction, visibility_logits, rotation_prediction = outputs
    coord_mask = batch["coord_mask"]
    depth_mask = batch["depth_mask"]
    visibility_mask = batch["visibility_mask"]

    heatmap_target = make_target_heatmaps(batch["joint_xy"], coord_mask)
    log_probability = F.log_softmax(
        heatmap_logits.flatten(2), dim=-1
    ).view_as(heatmap_logits)
    heatmap_per_joint = -(heatmap_target * log_probability).sum(dim=(-2, -1))
    heatmap_loss = masked_mean(heatmap_per_joint, coord_mask)

    xy_prediction = softargmax_xy(heatmap_logits)
    xy_per_joint = F.smooth_l1_loss(
        xy_prediction, batch["joint_xy"], reduction="none"
    ).mean(dim=-1)
    xy_loss = masked_mean(xy_per_joint, coord_mask)

    depth_per_joint = F.smooth_l1_loss(
        depth_prediction, batch["joint_depth"], reduction="none"
    )
    depth_loss = masked_mean(depth_per_joint, depth_mask)

    visibility_per_joint = F.binary_cross_entropy_with_logits(
        visibility_logits, batch["visibility"], reduction="none"
    )
    visibility_loss = masked_mean(visibility_per_joint, visibility_mask)

    rotation_per_sample = F.smooth_l1_loss(
        rotation_prediction, batch["head_rotation_6d"], reduction="none"
    ).mean(dim=-1)
    rotation_loss = masked_mean(
        rotation_per_sample, batch["head_rotation_mask"]
    )

    total = (
        heatmap_loss + 2.0 * xy_loss + 0.5 * depth_loss
        + 0.25 * visibility_loss + 0.5 * rotation_loss
    )
    return total, {
        "heatmap": heatmap_loss.detach(),
        "xy": xy_loss.detach(),
        "depth": depth_loss.detach(),
        "visibility": visibility_loss.detach(),
        "rotation": rotation_loss.detach(),
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, Any]:
    model.eval()
    totals: dict[str, float] = {
        "loss": 0.0, "xy_error_px": 0.0, "depth_error_mm": 0.0,
        "visibility_correct": 0.0, "visibility_count": 0.0,
        "rotation_error_deg": 0.0, "rotation_count": 0.0,
        "xy_count": 0.0, "depth_count": 0.0,
    }
    per_task: dict[int, dict[str, float]] = {
        task: {
            "xy_error_px": 0.0, "xy_count": 0.0,
            "depth_error_mm": 0.0, "depth_count": 0.0,
            "visibility_correct": 0.0, "visibility_count": 0.0,
        }
        for task in (0, 1, 2)
    }
    batches = 0
    for batch in loader:
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        outputs = model(batch["image"])
        loss, _ = compute_loss(outputs, batch)
        totals["loss"] += float(loss.item())

        heatmaps, depth_prediction, visibility_logits, rotation_prediction = outputs
        xy_prediction = softargmax_xy(heatmaps)
        xy_error_px = (
            torch.linalg.vector_norm(xy_prediction - batch["joint_xy"], dim=-1)
            * batch["roi_span_px"].view(-1, 1)
        )
        depth_error_mm = (
            (depth_prediction - batch["joint_depth"]).abs() * DEPTH_SCALE_MM
        )
        visibility_correct = (
            (visibility_logits >= 0.0) == (batch["visibility"] >= 0.5)
        )
        predicted_rotation = rotation_6d_to_matrix(rotation_prediction)
        target_rotation = rotation_6d_to_matrix(batch["head_rotation_6d"])
        relative_rotation = predicted_rotation @ target_rotation.transpose(-1, -2)
        cosine = (
            relative_rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0
        ) * 0.5
        rotation_error_deg = torch.acos(
            cosine.clamp(-1.0, 1.0)
        ) * (180.0 / torch.pi)

        xy_mask = batch["coord_mask"]
        depth_mask = batch["depth_mask"]
        vis_mask = batch["visibility_mask"]
        totals["xy_error_px"] += float((xy_error_px * xy_mask).sum().item())
        totals["xy_count"] += float(xy_mask.sum().item())
        totals["depth_error_mm"] += float((depth_error_mm * depth_mask).sum().item())
        totals["depth_count"] += float(depth_mask.sum().item())
        totals["visibility_correct"] += float((visibility_correct & vis_mask).sum().item())
        totals["visibility_count"] += float(vis_mask.sum().item())
        rotation_mask = batch["head_rotation_mask"]
        totals["rotation_error_deg"] += float(
            (rotation_error_deg * rotation_mask).sum().item()
        )
        totals["rotation_count"] += float(rotation_mask.sum().item())

        for task in (0, 1, 2):
            roi_mask = batch["task"] == task
            task_xy = xy_mask & roi_mask.view(-1, 1)
            task_depth = depth_mask & roi_mask.view(-1, 1)
            task_vis = vis_mask & roi_mask.view(-1, 1)
            stats = per_task[task]
            stats["xy_error_px"] += float((xy_error_px * task_xy).sum().item())
            stats["xy_count"] += float(task_xy.sum().item())
            stats["depth_error_mm"] += float((depth_error_mm * task_depth).sum().item())
            stats["depth_count"] += float(task_depth.sum().item())
            stats["visibility_correct"] += float(
                (visibility_correct & task_vis).sum().item()
            )
            stats["visibility_count"] += float(task_vis.sum().item())
        batches += 1

    if batches == 0:
        return {"loss": float("nan")}
    result: dict[str, Any] = {"loss": totals["loss"] / batches}
    for metric, numerator, denominator in (
        ("xy_error_px", "xy_error_px", "xy_count"),
        ("depth_error_mm", "depth_error_mm", "depth_count"),
        ("visibility_accuracy", "visibility_correct", "visibility_count"),
    ):
        count = totals[denominator]
        result[metric] = totals[numerator] / count if count else float("nan")
    result["xy_points"] = int(totals["xy_count"])
    result["depth_points"] = int(totals["depth_count"])
    result["visibility_labels"] = int(totals["visibility_count"])
    result["head_rotation_error_deg"] = (
        totals["rotation_error_deg"] / totals["rotation_count"]
        if totals["rotation_count"] else None
    )
    result["head_pose_labels"] = int(totals["rotation_count"])
    names = {0: "head", 1: "left_hand", 2: "right_hand"}
    result["by_task"] = {
        names[task]: {
            "xy_error_px": stats["xy_error_px"] / stats["xy_count"]
            if stats["xy_count"] else None,
            "xy_points": int(stats["xy_count"]),
            "depth_error_mm": stats["depth_error_mm"] / stats["depth_count"]
            if stats["depth_count"] else None,
            "depth_points": int(stats["depth_count"]),
            "visibility_accuracy": stats["visibility_correct"] / stats["visibility_count"]
            if stats["visibility_count"] else None,
            "visibility_labels": int(stats["visibility_count"]),
        }
        for task, stats in per_task.items()
    }
    return result


def load_dataset(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"dataset not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if int(arrays.get("format_version", np.asarray([0]))[0]) != 3:
        raise ValueError("unsupported dataset format; rebuild with build_dataset.py")
    required = {
        "images", "joint_xy", "joint_depth", "coord_mask", "depth_mask",
        "visibility", "visibility_mask", "task", "split", "roi_span_px",
        "head_rotation_6d", "head_rotation_mask",
    }
    missing = required.difference(arrays)
    if missing:
        raise ValueError(f"dataset is missing arrays: {', '.join(sorted(missing))}")
    count = arrays["images"].shape[0]
    if arrays["images"].shape != (count, INPUT_CHANNELS, ROI_SIZE, ROI_SIZE):
        raise ValueError("images have unexpected shape")
    if arrays["joint_xy"].shape != (count, JOINT_COUNT, 2):
        raise ValueError("joint_xy has unexpected shape")
    return arrays


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training/compact_refiner/runs/kinect-v1"),
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("--epochs, --batch-size and --patience must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is not available")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    arrays = load_dataset(args.dataset)
    train_indices = np.flatnonzero(arrays["split"] == 0)
    validation_indices = np.flatnonzero(arrays["split"] == 1)
    test_indices = np.flatnonzero(arrays["split"] == 2)
    if train_indices.size < 4:
        parser.error(f"only {train_indices.size} training ROIs; annotate more frames")
    if validation_indices.size == 0:
        parser.error("no validation ROIs; annotate more frames or add another session")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_data = RoiDataset(arrays, train_indices, augment=True)
    validation_data = RoiDataset(arrays, validation_indices, augment=False)
    test_data = RoiDataset(arrays, test_indices, augment=False)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    ) if test_indices.size else None

    model = CompactDepthRefiner().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-5
    )

    best_validation = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    print(
        f"Device: {device}; parameters: {parameter_count(model):,}; "
        f"ROIs train/val/test: {len(train_data)}/{len(validation_data)}/"
        f"{len(test_data)}; batch={args.batch_size}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for batch in train_loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["image"])
            loss, _ = compute_loss(outputs, batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item())
            batches += 1

        validation = evaluate(model, validation_loader, device)
        scheduler.step(validation["loss"])
        train_loss = running_loss / max(1, batches)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation": validation,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        head_metrics = validation.get("by_task", {}).get("head", {})
        hand_metrics = validation.get("by_task", {}).get("left_hand", {})
        print(
            f"epoch {epoch:03d}/{args.epochs} train={train_loss:.5f} "
            f"val={validation['loss']:.5f} "
            f"head={head_metrics.get('xy_error_px')}px "
            f"left={hand_metrics.get('xy_error_px')}px "
            f"depth={validation.get('depth_error_mm')}mm "
            f"lr={optimizer.param_groups[0]['lr']:.2g}"
        )

        if validation["loss"] < best_validation:
            best_validation = validation["loss"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_version": MODEL_VERSION,
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "validation": validation,
                    "training_config": {
                        "roi_size": ROI_SIZE,
                        "input_channels": INPUT_CHANNELS,
                        "heatmap_size": HEATMAP_SIZE,
                        "depth_scale_mm": DEPTH_SCALE_MM,
                        "head_pose_label_count": int(
                            np.count_nonzero(arrays["head_rotation_mask"][train_indices])
                        ),
                        "task_ids": {
                            "head": 0, "left_hand": 1, "right_hand": 2
                        },
                        "task_plane_values": {
                            "head": 0.0, "left_hand": 0.5, "right_hand": 1.0
                        },
                    },
                },
                args.output_dir / "best.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}")
                break

    torch.save(
        {
            "model_version": MODEL_VERSION,
            "model": model.state_dict(),
            "epoch": history[-1]["epoch"],
        },
        args.output_dir / "last.pt",
    )

    best_payload = torch.load(
        args.output_dir / "best.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(best_payload["model"], strict=True)
    test_metrics = evaluate(model, test_loader, device) if test_loader is not None else None
    report = {
        "model_version": MODEL_VERSION,
        "parameter_count": parameter_count(model),
        "dataset": str(args.dataset),
        "device": str(device),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation,
        "head_pose_training_labels": int(
            np.count_nonzero(arrays["head_rotation_mask"][train_indices])
        ),
        "test": test_metrics,
        "history": history,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )
    print(f"Best checkpoint: {args.output_dir / 'best.pt'}")
    print(f"Metrics: {args.output_dir / 'metrics.json'}")
    if test_metrics is not None:
        print(
            "Held-out test: "
            f"XY={test_metrics.get('xy_error_px', float('nan')):.2f}px, "
            f"depth={test_metrics.get('depth_error_mm', float('nan')):.1f}mm, "
            f"visibility_acc={test_metrics.get('visibility_accuracy', float('nan')):.3f}"
        )
    else:
        print("No held-out test split was generated; do not treat validation as test.")
    print(
        "Head pose training ROI labels: "
        f"{int(np.count_nonzero(arrays['head_rotation_mask'][train_indices]))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
