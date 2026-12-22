#!/usr/bin/env python3
"""Validate manual Kinect head/hand landmark annotations.

The validator uses only the Python standard library. It checks the long-form
landmarks.csv emitted by the C++ offline recording viewer.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = [
    "frame_number", "filename", "landmark", "visibility",
    "x_px", "y_px", "depth_mm", "x_m", "y_m", "z_m",
]
HAND_POINTS = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
VALID_LANDMARKS = {"head_center"} | {
    f"{side}_{point}" for side in ("left", "right") for point in HAND_POINTS
}


def pgm_dimensions(path: Path) -> tuple[int, int]:
    """Read only the PGM header, supporting P2/P5 and comment lines."""
    with path.open("rb") as stream:
        def token() -> bytes:
            while True:
                char = stream.read(1)
                if not char:
                    raise ValueError(f"{path}: truncated PGM header")
                if char.isspace():
                    continue
                if char == b"#":
                    stream.readline()
                    continue
                break
            value = bytearray(char)
            while True:
                char = stream.read(1)
                if not char or char.isspace():
                    break
                if char == b"#":
                    stream.readline()
                    break
                value.extend(char)
            return bytes(value)

        magic = token()
        if magic not in (b"P2", b"P5"):
            raise ValueError(f"{path}: expected P2/P5 PGM, got {magic!r}")
        width = int(token())
        height = int(token())
        max_value = int(token())
        if width <= 0 or height <= 0 or not 1 <= max_value <= 65535:
            raise ValueError(f"{path}: invalid PGM dimensions or maximum value")
        return width, height


def parse_optional_float(value: str, field: str, row_number: int) -> float | None:
    if value == "":
        return None
    try:
        result = float(value)
    except ValueError as exc:
        raise ValueError(f"row {row_number}: invalid {field}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"row {row_number}: {field} must be finite")
    return result


def validate(csv_path: Path, require_complete_hands: bool) -> int:
    if csv_path.is_dir():
        csv_path = csv_path / "landmarks.csv"
    if not csv_path.is_file():
        raise ValueError(f"landmark CSV not found: {csv_path}")

    recording_dir = csv_path.parent
    annotated: dict[str, set[str]] = defaultdict(set)
    visibility_counts: Counter[str] = Counter()
    dimensions: dict[str, tuple[int, int]] = {}
    seen: set[tuple[str, str]] = set()
    frame_numbers: dict[str, int] = {}
    frame_names: dict[int, str] = {}
    errors: list[str] = []
    row_count = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(
                "unexpected CSV header; expected: " + ",".join(FIELDS)
            )
        for row_number, row in enumerate(reader, start=2):
            row_count += 1
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"expected exactly {len(FIELDS)} columns")
                frame_number = int(row["frame_number"])
                filename = row["filename"]
                landmark = row["landmark"]
                visibility = row["visibility"]
                if frame_number < 1:
                    raise ValueError("frame_number must be >= 1")
                if not filename or Path(filename).name != filename:
                    raise ValueError("filename must be a plain PGM filename")
                if not filename.lower().endswith(".pgm"):
                    raise ValueError("filename must end in .pgm")
                if landmark not in VALID_LANDMARKS:
                    raise ValueError(f"unknown landmark {landmark!r}")
                if visibility not in ("visible", "occluded"):
                    raise ValueError("visibility must be visible or occluded")

                key = (filename, landmark)
                if key in seen:
                    raise ValueError(f"duplicate label for {filename}/{landmark}")
                seen.add(key)

                frame_path = recording_dir / filename
                if filename not in dimensions:
                    if not frame_path.is_file():
                        raise ValueError(f"depth frame not found: {frame_path}")
                    dimensions[filename] = pgm_dimensions(frame_path)
                width, height = dimensions[filename]

                coordinate_fields = [
                    row["x_px"], row["y_px"], row["depth_mm"],
                    row["x_m"], row["y_m"], row["z_m"],
                ]
                if visibility == "occluded":
                    if any(value != "" for value in coordinate_fields):
                        raise ValueError("occluded labels must not contain coordinates")
                else:
                    x = parse_optional_float(row["x_px"], "x_px", row_number)
                    y = parse_optional_float(row["y_px"], "y_px", row_number)
                    if x is None or y is None:
                        raise ValueError("visible labels require x_px and y_px")
                    if not (0.0 <= x < width and 0.0 <= y < height):
                        raise ValueError(
                            f"pixel ({x:.2f},{y:.2f}) outside {width}x{height} frame"
                        )

                    depth = row["depth_mm"]
                    if depth:
                        depth_value = int(depth)
                        if not 1 <= depth_value <= 10000:
                            raise ValueError("depth_mm must be in [1, 10000]")

                    xyz = [
                        parse_optional_float(row[name], name, row_number)
                        for name in ("x_m", "y_m", "z_m")
                    ]
                    present_xyz = [value is not None for value in xyz]
                    if any(present_xyz) and not all(present_xyz):
                        raise ValueError("3D coordinates must be all present or all empty")
                    if all(present_xyz) and xyz[2] <= 0.0:
                        raise ValueError("z_m must be positive")

                if (frame_numbers.get(filename, frame_number) != frame_number or
                        frame_names.get(frame_number, filename) != filename):
                    raise ValueError("frame number and filename must identify the same frame")
                frame_numbers[filename] = frame_number
                frame_names[frame_number] = filename

                annotated[filename].add(landmark)
                visibility_counts[visibility] += 1
            except (ValueError, OSError) as exc:
                errors.append(f"line {row_number}: {exc}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise ValueError(f"{len(errors)} invalid annotation row(s)")

    left_set = {f"left_{point}" for point in HAND_POINTS}
    right_set = {f"right_{point}" for point in HAND_POINTS}
    head_frames = sum("head_center" in labels for labels in annotated.values())
    left_complete = sum(left_set.issubset(labels) for labels in annotated.values())
    right_complete = sum(right_set.issubset(labels) for labels in annotated.values())
    both_complete = sum(
        left_set.issubset(labels) and right_set.issubset(labels)
        for labels in annotated.values()
    )

    print(f"Annotation file: {csv_path}")
    print(f"Rows: {row_count}")
    print(f"Frames with at least one label: {len(annotated)}")
    print(f"Frames with head_center: {head_frames}")
    print(f"Frames with all 21 left-hand points: {left_complete}")
    print(f"Frames with all 21 right-hand points: {right_complete}")
    print(f"Frames with both complete hands: {both_complete}")
    print(
        f"Visible labels: {visibility_counts['visible']} | "
        f"Occluded labels: {visibility_counts['occluded']}"
    )

    if require_complete_hands and both_complete == 0:
        raise ValueError(
            "no frame contains all 21 labelled points for both hands; "
            "use --require-complete-hands only after full hand annotation"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording_or_csv",
        type=Path,
        help="recording directory or path to landmarks.csv",
    )
    parser.add_argument(
        "--require-complete-hands",
        action="store_true",
        help="fail unless at least one frame has all 21 points on both hands",
    )
    args = parser.parse_args()
    try:
        return validate(args.recording_or_csv, args.require_complete_hands)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
