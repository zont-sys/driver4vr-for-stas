"""Build a training set from recording folders and manual landmarks.csv.

Only manual labels are used. Proposal jitter creates several ROI variants per
annotated frame; all variants from the same frame are kept in the same split.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from model import DEPTH_SCALE_MM, INPUT_CHANNELS, JOINT_COUNT, ROI_SIZE

HAND_POINTS = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
CSV_FIELDS = [
    "frame_number", "filename", "landmark", "visibility",
    "x_px", "y_px", "depth_mm", "x_m", "y_m", "z_m",
]
SPLIT_TRAIN = 0
SPLIT_VALIDATION = 1
SPLIT_TEST = 2
HEAD_POSE_FIELDS = [
    "frame_number", "filename", "yaw_deg", "pitch_deg", "roll_deg",
]


def read_pgm(path: Path) -> np.ndarray:
    """Read binary or ASCII PGM depth values into a uint16 [H,W] array."""
    raw = path.read_bytes()
    offset = 0

    def token() -> bytes:
        nonlocal offset
        while offset < len(raw):
            value = raw[offset]
            if value in b" \t\r\n\v\f":
                offset += 1
                continue
            if raw[offset] == ord("#"):
                while offset < len(raw) and raw[offset] not in (10, 13):
                    offset += 1
                continue
            break
        if offset >= len(raw):
            raise ValueError(f"{path}: truncated PGM header")
        start = offset
        while offset < len(raw) and raw[offset] not in b" \t\r\n\v\f#":
            offset += 1
        value = raw[start:offset]
        if offset < len(raw):
            delimiter = raw[offset]
            offset += 1
            if delimiter == 13 and offset < len(raw) and raw[offset] == 10:
                offset += 1
            elif delimiter == ord("#"):
                while offset < len(raw) and raw[offset] not in (10, 13):
                    offset += 1
                if offset < len(raw):
                    offset += 1
        return value

    magic = token()
    if magic not in (b"P5", b"P2"):
        raise ValueError(f"{path}: only P5/P2 PGM is supported")
    width, height, max_value = int(token()), int(token()), int(token())
    if width <= 0 or height <= 0 or not 1 <= max_value <= 65535:
        raise ValueError(f"{path}: invalid PGM header")

    count = width * height
    if magic == b"P2":
        image = np.asarray([int(token()) for _ in range(count)], dtype=np.uint16)
    else:
        bytes_per_pixel = 1 if max_value < 256 else 2
        expected_bytes = count * bytes_per_pixel
        payload = raw[offset:offset + expected_bytes]
        if len(payload) != expected_bytes:
            raise ValueError(
                f"{path}: expected {expected_bytes} pixel bytes, got {len(payload)}"
            )
        dtype = np.uint8 if bytes_per_pixel == 1 else np.dtype(">u2")
        image = np.frombuffer(payload, dtype=dtype, count=count).astype(np.uint16)
    return image.reshape(height, width)


def load_intrinsics(path: Path) -> tuple[float, float, float, float]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2 or lines[0].strip() != "DRIVER4VR_KINECT_INTRINSICS_V1":
        raise ValueError(f"{path}: unsupported camera intrinsics file")
    values = [float(item) for item in lines[1].split()]
    if len(values) != 4 or not all(math.isfinite(item) for item in values):
        raise ValueError(f"{path}: expected fx fy cx cy")
    fx, fy, cx, cy = values
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"{path}: focal lengths must be positive")
    return fx, fy, cx, cy


def parse_optional_float(value: str) -> float | None:
    if value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def load_annotations(path: Path) -> dict[str, dict[str, dict[str, str]]]:
    annotations: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(
                f"{path}: unsupported header; expected {','.join(CSV_FIELDS)}"
            )
        for line_number, row in enumerate(reader, start=2):
            filename = row["filename"]
            landmark = row["landmark"]
            if not filename or Path(filename).name != filename:
                raise ValueError(f"{path}:{line_number}: invalid frame filename")
            if not filename.lower().endswith(".pgm"):
                raise ValueError(f"{path}:{line_number}: filename must end in .pgm")
            if row["visibility"] not in ("visible", "occluded"):
                raise ValueError(f"{path}:{line_number}: invalid visibility")
            valid_name = landmark == "head_center" or any(
                landmark == f"{side}_{point}"
                for side in ("left", "right")
                for point in HAND_POINTS
            )
            if not valid_name:
                raise ValueError(f"{path}:{line_number}: unknown landmark {landmark}")
            if landmark in annotations[filename]:
                raise ValueError(f"{path}:{line_number}: duplicate {filename}/{landmark}")
            annotations[filename][landmark] = row
    return annotations


def load_head_pose_annotations(path: Path) -> dict[str, dict[str, float | int]]:
    """Load optional user-labelled camera-space head angles."""
    if not path.is_file():
        return {}
    result: dict[str, dict[str, float | int]] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != HEAD_POSE_FIELDS:
            raise ValueError(
                f"{path}: unsupported header; expected {','.join(HEAD_POSE_FIELDS)}"
            )
        for line_number, row in enumerate(reader, start=2):
            filename = row["filename"]
            if not filename or Path(filename).name != filename or filename in result:
                raise ValueError(f"{path}:{line_number}: invalid or duplicate filename")
            try:
                frame_number = int(row["frame_number"])
                angles = [float(row[name]) for name in ("yaw_deg", "pitch_deg", "roll_deg")]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid frame number or angles") from exc
            if frame_number < 1 or not all(
                math.isfinite(angle) and -180.0 <= angle <= 180.0 for angle in angles
            ):
                raise ValueError(f"{path}:{line_number}: angles must be finite and in [-180,180]")
            result[filename] = {
                "frame_number": frame_number,
                "yaw_deg": angles[0],
                "pitch_deg": angles[1],
                "roll_deg": angles[2],
            }
    return result


def euler_zyx_to_rotation_6d(
    yaw_deg: float, pitch_deg: float, roll_deg: float
) -> np.ndarray:
    """R = Rz(roll) @ Ry(yaw) @ Rx(pitch); store the first two matrix rows."""
    yaw, pitch, roll = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(roll), math.sin(roll)
    return np.asarray(
        [
            cz * cy,
            cz * sy * sx - sz * cx,
            cz * sy * cx + sz * sx,
            sz * cy,
            sz * sy * sx + cz * cx,
            sz * sy * cx - cz * sx,
        ],
        dtype=np.float32,
    )


def valid_depth_values(image: np.ndarray, min_mm: int, max_mm: int) -> np.ndarray:
    return image[(image >= min_mm) & (image <= max_mm)]


def local_depth(
    image: np.ndarray, x: float, y: float, min_mm: int, max_mm: int, radius: int = 4
) -> float | None:
    ix, iy = int(round(x)), int(round(y))
    x0, x1 = max(0, ix - radius), min(image.shape[1], ix + radius + 1)
    y0, y1 = max(0, iy - radius), min(image.shape[0], iy + radius + 1)
    values = valid_depth_values(image[y0:y1, x0:x1], min_mm, max_mm)
    if values.size == 0:
        return None
    return float(np.median(values))


def crop_nearest(image: np.ndarray, center_x: float, center_y: float, span_px: float) -> np.ndarray:
    """Depth-preserving nearest-neighbour square crop, padded with zero."""
    offsets = (np.arange(ROI_SIZE, dtype=np.float32) + 0.5) / ROI_SIZE - 0.5
    xs = np.rint(center_x + offsets * span_px).astype(np.int32)
    ys = np.rint(center_y + offsets * span_px).astype(np.int32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    inside = (
        (grid_x >= 0) & (grid_x < image.shape[1]) &
        (grid_y >= 0) & (grid_y < image.shape[0])
    )
    result = np.zeros((ROI_SIZE, ROI_SIZE), dtype=np.uint16)
    result[inside] = image[grid_y[inside], grid_x[inside]]
    return result


def make_input(
    depth_roi: np.ndarray, proposal_depth_mm: float, task: int,
    min_mm: int, max_mm: int,
) -> np.ndarray:
    valid = (depth_roi >= min_mm) & (depth_roi <= max_mm)
    relative = np.zeros(depth_roi.shape, dtype=np.float32)
    relative[valid] = np.clip(
        (depth_roi[valid].astype(np.float32) - proposal_depth_mm) / 1000.0,
        -1.0, 1.0,
    )
    yy, xx = np.mgrid[0:ROI_SIZE, 0:ROI_SIZE].astype(np.float32)
    prior = np.exp(
        -0.5 * (((xx - 63.5) / 10.0) ** 2 + ((yy - 63.5) / 10.0) ** 2)
    )
    # 0=head, 0.5=left hand, 1=right hand. LEFT/RIGHT is not inferred by NN.
    task_value = float(task) * 0.5
    task_plane = np.full((ROI_SIZE, ROI_SIZE), task_value, dtype=np.float32)
    return np.stack((relative, valid.astype(np.float32), prior, task_plane), axis=0)


def visible_point(row: dict[str, str] | None) -> tuple[float, float] | None:
    if row is None or row["visibility"] != "visible":
        return None
    try:
        x, y = float(row["x_px"]), float(row["y_px"])
    except (ValueError, KeyError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def point_depth_m(
    row: dict[str, str], frame: np.ndarray, x: float, y: float,
    min_mm: int, max_mm: int,
) -> float | None:
    z_m = parse_optional_float(row.get("z_m", ""))
    if z_m is not None and z_m > 0.0:
        return z_m
    depth_mm = parse_optional_float(row.get("depth_mm", ""))
    if depth_mm is not None and min_mm <= depth_mm <= max_mm:
        return depth_mm / 1000.0
    sampled = local_depth(frame, x, y, min_mm, max_mm, radius=3)
    return None if sampled is None else sampled / 1000.0


def make_sample(
    frame: np.ndarray,
    annotations: dict[str, dict[str, str]],
    task: int,
    session_id: str,
    frame_number: int,
    filename: str,
    head_poses: dict[str, dict[str, float | int]],
    rng: random.Random,
    min_mm: int,
    max_mm: int,
    min_visible_hand_points: int,
) -> dict[str, Any] | None:
    if task == 0:
        rows: list[dict[str, str] | None] = [annotations.get("head_center")]
        points = [visible_point(rows[0])]
        if points[0] is None:
            return None
    else:
        side = "left" if task == 1 else "right"
        rows = [annotations.get(f"{side}_{name}") for name in HAND_POINTS]
        points = [visible_point(row) for row in rows]
        if sum(point is not None for point in points) < min_visible_hand_points:
            return None

    known_points = [point for point in points if point is not None]
    wrist_point = points[0]
    if wrist_point is not None:
        base_x, base_y = wrist_point
    else:
        base_x = float(np.mean([point[0] for point in known_points]))
        base_y = float(np.mean([point[1] for point in known_points]))

    span = rng.uniform(148.0, 204.0) if task != 0 else rng.uniform(112.0, 164.0)
    jitter_sigma = 5.0 if task == 0 else 9.0
    proposal_x = base_x + rng.gauss(0.0, jitter_sigma)
    proposal_y = base_y + rng.gauss(0.0, jitter_sigma)

    base_depth = local_depth(frame, base_x, base_y, min_mm, max_mm, radius=5)
    if base_depth is None:
        depth_fallbacks = []
        for index, row in enumerate(rows):
            point = points[index]
            if row is None or point is None:
                continue
            candidate = point_depth_m(row, frame, point[0], point[1], min_mm, max_mm)
            if candidate is not None:
                depth_fallbacks.append(candidate * 1000.0)
        if not depth_fallbacks:
            return None
        base_depth = float(np.median(depth_fallbacks))

    proposal_depth = base_depth + rng.gauss(0.0, 40.0)
    depth_roi = crop_nearest(frame, proposal_x, proposal_y, span)
    image = make_input(
        depth_roi, proposal_depth, task, min_mm, max_mm
    )

    joint_xy = np.zeros((JOINT_COUNT, 2), dtype=np.float32)
    joint_depth = np.zeros((JOINT_COUNT,), dtype=np.float32)
    coord_mask = np.zeros((JOINT_COUNT,), dtype=np.bool_)
    depth_mask = np.zeros((JOINT_COUNT,), dtype=np.bool_)
    visibility = np.zeros((JOINT_COUNT,), dtype=np.float32)
    visibility_mask = np.zeros((JOINT_COUNT,), dtype=np.bool_)

    for index, row in enumerate(rows):
        if row is None:
            continue
        if row["visibility"] == "occluded":
            visibility_mask[index] = True
            visibility[index] = 0.0
            continue
        point = points[index]
        if point is None:
            continue
        x, y = point
        u = (x - (proposal_x - span * 0.5)) / span
        v = (y - (proposal_y - span * 0.5)) / span
        # A visible point outside this proposal crop is not a negative label:
        # it is simply outside the model's field of view, so mask all its losses.
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            continue

        visibility_mask[index] = True
        visibility[index] = 1.0
        joint_xy[index] = (u, v)
        coord_mask[index] = True

        z_m = point_depth_m(row, frame, x, y, min_mm, max_mm)
        if z_m is not None:
            relative_depth = (z_m * 1000.0 - proposal_depth) / DEPTH_SCALE_MM
            if abs(relative_depth) <= 3.5:
                joint_depth[index] = relative_depth
                depth_mask[index] = True

    if not coord_mask.any() and not depth_mask.any():
        return None

    head_rotation_6d = np.asarray(
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32
    )
    head_rotation_mask = False
    pose = head_poses.get(filename) if task == 0 else None
    if pose is not None and int(pose["frame_number"]) == frame_number:
        head_rotation_6d = euler_zyx_to_rotation_6d(
            float(pose["yaw_deg"]),
            float(pose["pitch_deg"]),
            float(pose["roll_deg"]),
        )
        head_rotation_mask = True

    return {
        "image": image.astype(np.float16),
        "head_rotation_6d": head_rotation_6d,
        "head_rotation_mask": head_rotation_mask,
        "joint_xy": joint_xy,
        "joint_depth": joint_depth,
        "coord_mask": coord_mask,
        "depth_mask": depth_mask,
        "visibility": visibility,
        "visibility_mask": visibility_mask,
        "task": task,
        "session_id": session_id,
        "frame_number": frame_number,
        "roi_span_px": span,
        "proposal_depth_mm": proposal_depth,
    }


def temporal_split(
    frames: list[int], train_fraction: float, validation_fraction: float,
    gap_frames: int,
) -> dict[int, int]:
    ordered = sorted(set(frames))
    if len(ordered) < 12:
        raise ValueError(
            f"only {len(ordered)} distinct annotated frames; add at least 12 "
            "frames so train/validation/test can be separated"
        )
    train_end = max(1, min(len(ordered) - 2, int(round(len(ordered) * train_fraction))))
    validation_end = max(
        train_end + 1,
        min(len(ordered) - 1, int(round(len(ordered) * (
            train_fraction + validation_fraction
        )))),
    )
    gap = min(gap_frames, max(0, len(ordered) // 40))
    result: dict[int, int] = {}
    for index, frame in enumerate(ordered):
        if index < train_end - gap:
            result[frame] = SPLIT_TRAIN
        elif train_end + gap <= index < validation_end - gap:
            result[frame] = SPLIT_VALIDATION
        elif index >= validation_end + gap:
            result[frame] = SPLIT_TEST
    return result


def assign_splits(
    samples: list[dict[str, Any]], seed: int, temporal_gap_frames: int
) -> None:
    sessions = sorted({sample["session_id"] for sample in samples})
    rng = random.Random(seed)
    if len(sessions) >= 3:
        shuffled = sessions[:]
        rng.shuffle(shuffled)
        test_count = max(1, round(len(shuffled) * 0.15))
        validation_count = max(1, round(len(shuffled) * 0.15))
        if test_count + validation_count >= len(shuffled):
            test_count, validation_count = 1, 1
        mapping: dict[str, int] = {}
        for session in shuffled[:test_count]:
            mapping[session] = SPLIT_TEST
        for session in shuffled[test_count:test_count + validation_count]:
            mapping[session] = SPLIT_VALIDATION
        for session in shuffled[test_count + validation_count:]:
            mapping[session] = SPLIT_TRAIN
        for sample in samples:
            sample["split"] = mapping[sample["session_id"]]
        return

    if len(sessions) == 2:
        test_session, train_validation_session = sessions[-1], sessions[0]
        for sample in samples:
            sample["split"] = SPLIT_TEST if sample["session_id"] == test_session else -1
        train_validation = [
            sample for sample in samples
            if sample["session_id"] == train_validation_session
        ]
        mapping = temporal_split(
            [sample["frame_number"] for sample in train_validation],
            0.85, 0.15, temporal_gap_frames,
        )
        for sample in train_validation:
            sample["split"] = mapping.get(sample["frame_number"], -1)
        return

    mapping = temporal_split(
        [sample["frame_number"] for sample in samples],
        0.70, 0.15, temporal_gap_frames,
    )
    for sample in samples:
        sample["split"] = mapping.get(sample["frame_number"], -1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--output", type=Path, default=Path("build/compact-refiner-dataset.npz"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-mm", type=int, default=500)
    parser.add_argument("--max-mm", type=int, default=4500)
    parser.add_argument("--min-visible-hand-points", type=int, default=3)
    parser.add_argument("--roi-variants", type=int, default=4)
    parser.add_argument("--temporal-gap-frames", type=int, default=15)
    args = parser.parse_args()

    if args.min_mm <= 0 or args.max_mm <= args.min_mm:
        parser.error("--min-mm and --max-mm must define a positive depth range")
    if not 1 <= args.min_visible_hand_points <= JOINT_COUNT:
        parser.error("--min-visible-hand-points must be in [1, 21]")
    if not 1 <= args.roi_variants <= 32:
        parser.error("--roi-variants must be in [1, 32]")

    rng = random.Random(args.seed)
    samples: list[dict[str, Any]] = []
    recording_dirs = sorted(
        path for path in args.recordings.iterdir()
        if path.is_dir() and (path / "landmarks.csv").is_file()
    ) if args.recordings.is_dir() else []
    if not recording_dirs:
        parser.error(
            f"no recording folders with landmarks.csv found under {args.recordings}; "
            "annotate frames in the offline recording viewer first"
        )

    for recording_dir in recording_dirs:
        intrinsics_path = recording_dir / "camera_intrinsics.txt"
        if not intrinsics_path.is_file():
            raise SystemExit(f"missing camera_intrinsics.txt in {recording_dir}")
        _intrinsics = load_intrinsics(intrinsics_path)
        annotations_by_file = load_annotations(recording_dir / "landmarks.csv")
        head_poses = load_head_pose_annotations(recording_dir / "head_pose.csv")
        for filename, labels in sorted(annotations_by_file.items()):
            frame_path = recording_dir / filename
            if not frame_path.is_file():
                raise SystemExit(f"missing depth frame: {frame_path}")
            frame = read_pgm(frame_path)
            if frame.ndim != 2 or frame.size == 0:
                raise SystemExit(f"invalid depth frame: {frame_path}")
            frame_numbers = {int(row["frame_number"]) for row in labels.values()}
            if len(frame_numbers) != 1:
                raise SystemExit(f"inconsistent frame_number labels in {frame_path.name}")
            frame_number = next(iter(frame_numbers))
            session_id = recording_dir.name

            for _ in range(args.roi_variants):
                for task in (0, 1, 2):
                    sample = make_sample(
                        frame, labels, task, session_id, frame_number, filename,
                        head_poses, rng, args.min_mm, args.max_mm,
                        args.min_visible_hand_points,
                    )
                    if sample is not None:
                        samples.append(sample)

    if not samples:
        parser.error(
            "no usable samples were built; add visible head_center labels and "
            "enough visible hand points"
        )

    assign_splits(samples, args.seed, args.temporal_gap_frames)
    samples = [sample for sample in samples if sample["split"] >= 0]
    split_counts = {
        "train": sum(sample["split"] == SPLIT_TRAIN for sample in samples),
        "validation": sum(sample["split"] == SPLIT_VALIDATION for sample in samples),
        "test": sum(sample["split"] == SPLIT_TEST for sample in samples),
    }
    if not split_counts["train"] or not split_counts["validation"]:
        parser.error(
            "the split produced an empty train/validation set; add more annotated "
            "frames or reduce --temporal-gap-frames"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        images=np.stack([sample["image"] for sample in samples]).astype(np.float16),
        head_rotation_6d=np.stack([
            sample["head_rotation_6d"] for sample in samples
        ]).astype(np.float32),
        head_rotation_mask=np.asarray([
            sample["head_rotation_mask"] for sample in samples
        ], dtype=np.bool_),
        joint_xy=np.stack([sample["joint_xy"] for sample in samples]).astype(np.float32),
        joint_depth=np.stack([sample["joint_depth"] for sample in samples]).astype(np.float32),
        coord_mask=np.stack([sample["coord_mask"] for sample in samples]).astype(np.bool_),
        depth_mask=np.stack([sample["depth_mask"] for sample in samples]).astype(np.bool_),
        visibility=np.stack([sample["visibility"] for sample in samples]).astype(np.float32),
        visibility_mask=np.stack([sample["visibility_mask"] for sample in samples]).astype(np.bool_),
        task=np.asarray([sample["task"] for sample in samples], dtype=np.int8),
        split=np.asarray([sample["split"] for sample in samples], dtype=np.int8),
        session_id=np.asarray([sample["session_id"] for sample in samples], dtype=np.str_),
        frame_number=np.asarray([sample["frame_number"] for sample in samples], dtype=np.int32),
        roi_span_px=np.asarray([sample["roi_span_px"] for sample in samples], dtype=np.float32),
        proposal_depth_mm=np.asarray([sample["proposal_depth_mm"] for sample in samples], dtype=np.float32),
        format_version=np.asarray([3], dtype=np.int32),
    )
    counts = {
        "total": len(samples),
        **split_counts,
        "head": sum(sample["task"] == 0 for sample in samples),
        "left_hand": sum(sample["task"] == 1 for sample in samples),
        "right_hand": sum(sample["task"] == 2 for sample in samples),
        "sessions": len({sample["session_id"] for sample in samples}),
        "annotated_frames": len({
            (sample["session_id"], sample["frame_number"]) for sample in samples
        }),
        "head_pose_labels": sum(
            bool(sample["head_rotation_mask"]) for sample in samples
        ),
    }
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "format_version": 3,
                "input_channels": INPUT_CHANNELS,
                "roi_size": ROI_SIZE,
                "heatmap_size": 32,
                "depth_scale_mm": DEPTH_SCALE_MM,
                "task_ids": {"head": 0, "left_hand": 1, "right_hand": 2},
                "head_pose_file": "optional head_pose.csv",
                "head_pose_convention": "Rz(roll) @ Ry(yaw) @ Rx(pitch), +X right, +Y down, +Z forward",
                "split_ids": {"train": 0, "validation": 1, "test": 2},
                "counts": counts,
                "output": str(args.output),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Dataset: {args.output}")
    print(json.dumps(counts, indent=2))
    print(
        "Head pose labels included: "
        f"{counts['head_pose_labels']} head ROI samples."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
