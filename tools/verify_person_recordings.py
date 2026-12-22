#!/usr/bin/env python3
"""Replay every annotated depth recording and verify human detection."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


FRAME_FILE = re.compile(r"^frame=\d+ file=(.+) size=\d+x\d+\b")
HEAD_FOUND = re.compile(r"(?:^|\s)head_px=\(")
TWO_HANDS = re.compile(r"(?:^|\s)hand_candidates=2(?:\s|$)")
BODY_STATE = re.compile(r"(?:^|\s)body=(yes|no)(?:\s|$)")
BODY_SIZE = re.compile(
    r"\bbody_size_m=\(([-+0-9.eE]+),([-+0-9.eE]+),([-+0-9.eE]+)\)"
)


@dataclass(frozen=True)
class PersonLabel:
    filename: str
    expected_person: bool
    bounds_mm: tuple[float, float, float, float, float, float] | None


@dataclass(frozen=True)
class FrameResult:
    body_found: bool
    head_found: bool
    two_hands: bool
    body_size_mm: tuple[float, float, float] | None
    line: str


def parse_bool(value: str, *, field: str, filename: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"{filename}: invalid {field} value: {value!r}")


def load_labels(path: Path) -> list[PersonLabel]:
    required = {
        "filename",
        "expected_person",
        "min_width_mm",
        "max_width_mm",
        "min_height_mm",
        "max_height_mm",
        "min_depth_mm",
        "max_depth_mm",
    }
    labels: list[PersonLabel] = []
    seen: set[str] = set()

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(
                f"{path}: missing required CSV columns: {', '.join(missing)}"
            )

        for row_number, row in enumerate(reader, start=2):
            filename = (row.get("filename") or "").strip()
            if not filename or Path(filename).name != filename or not filename.lower().endswith(".pgm"):
                raise ValueError(f"{path}:{row_number}: filename must be a plain .pgm filename")
            if filename in seen:
                raise ValueError(f"{path}:{row_number}: duplicate frame label {filename}")
            seen.add(filename)

            expected = parse_bool(
                row.get("expected_person") or "",
                field="expected_person",
                filename=f"{path}:{row_number}",
            )
            raw_bounds = [
                (row.get(column) or "").strip()
                for column in (
                    "min_width_mm",
                    "max_width_mm",
                    "min_height_mm",
                    "max_height_mm",
                    "min_depth_mm",
                    "max_depth_mm",
                )
            ]
            bounds = None
            if expected:
                if any(not value for value in raw_bounds):
                    raise ValueError(
                        f"{path}:{row_number}: positive person labels require all 3D bounds"
                    )
                parsed = tuple(float(value) for value in raw_bounds)
                if not all(math.isfinite(value) and value > 0 for value in parsed):
                    raise ValueError(f"{path}:{row_number}: 3D bounds must be finite and positive")
                if any(parsed[index] >= parsed[index + 1] for index in (0, 2, 4)):
                    raise ValueError(f"{path}:{row_number}: each minimum bound must be below its maximum")
                bounds = parsed

            labels.append(PersonLabel(filename, expected, bounds))

    if not labels:
        raise ValueError(f"{path}: no frame labels found")
    if not any(label.expected_person for label in labels):
        raise ValueError(f"{path}: annotate at least one frame where a person is visible")
    return labels


def parse_inspector_report(report: str) -> dict[str, FrameResult]:
    frames: dict[str, FrameResult] = {}
    for line in report.splitlines():
        if not line.startswith("frame="):
            continue
        file_match = FRAME_FILE.search(line)
        fields = line[file_match.end():] if file_match is not None else ""
        body_match = BODY_STATE.search(fields)
        if file_match is None or body_match is None:
            raise ValueError(f"unrecognized sequence-inspector frame output: {line}")

        filename = file_match.group(1)
        size_match = BODY_SIZE.search(fields)
        size_mm = None
        if size_match is not None:
            size_mm = tuple(float(size_match.group(index)) * 1000.0 for index in (1, 2, 3))
            if not all(math.isfinite(value) and value > 0 for value in size_mm):
                size_mm = None

        if filename in frames:
            raise ValueError(f"sequence inspector emitted duplicate frame: {filename}")
        frames[filename] = FrameResult(
            body_found=body_match.group(1) == "yes",
            head_found=HEAD_FOUND.search(fields) is not None,
            two_hands=TWO_HANDS.search(fields) is not None,
            body_size_mm=size_mm,
            line=line,
        )
    return frames


def verify_recording(
    inspector: Path,
    recording_dir: Path,
    recordings_root: Path,
    reports_dir: Path,
    min_body_ratio: float,
) -> tuple[str, bool]:
    label_path = recording_dir / "person_presence.csv"
    labels = load_labels(label_path)
    for label in labels:
        if not (recording_dir / label.filename).is_file():
            raise ValueError(f"{label_path}: labelled frame does not exist: {label.filename}")

    result = subprocess.run(
        [str(inspector), str(recording_dir)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    relative_dir = recording_dir.relative_to(recordings_root)
    report_dir = reports_dir / relative_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "sequence.txt").write_text(result.stdout, encoding="utf-8")
    (report_dir / "sequence.stderr.txt").write_text(result.stderr, encoding="utf-8")

    errors: list[str] = []
    if result.returncode != 0:
        errors.append(f"sequence inspector exited with status {result.returncode}")

    try:
        frames = parse_inspector_report(result.stdout)
    except ValueError as error:
        frames = {}
        errors.append(str(error))

    total = len(frames)
    body_count = sum(frame.body_found for frame in frames.values())
    head_count = sum(frame.head_found for frame in frames.values())
    hands_count = sum(frame.two_hands for frame in frames.values())
    profile_count = sum("head_profile=yes" in frame.line for frame in frames.values())

    labelled_negative = {label.filename for label in labels if not label.expected_person}
    coverage = [frame.body_found for filename, frame in frames.items()
                if filename not in labelled_negative]
    coverage_count = sum(coverage)
    coverage_ratio = coverage_count / len(coverage) if coverage else 0.0
    if total == 0:
        errors.append("sequence inspector produced no frame results")
    elif coverage and coverage_ratio < min_body_ratio:
        errors.append(
            f"person detection coverage is {coverage_count}/{len(coverage)} "
            f"({coverage_ratio:.1%}), below the required {min_body_ratio:.1%}"
        )

    checked_positive = 0
    for label in labels:
        frame = frames.get(label.filename)
        if frame is None:
            errors.append(f"{label.filename}: labelled frame is missing from the inspector report")
            continue

        if label.expected_person:
            checked_positive += 1
            if not frame.body_found:
                errors.append(f"{label.filename}: expected a person, but body=no")
                continue
            if frame.body_size_mm is None:
                errors.append(
                    f"{label.filename}: person detected, but valid floor-relative 3D body size is unavailable"
                )
                continue

            assert label.bounds_mm is not None
            dimensions = frame.body_size_mm
            names = ("width", "height", "depth")
            for axis, name in enumerate(names):
                lower = label.bounds_mm[axis * 2]
                upper = label.bounds_mm[axis * 2 + 1]
                value = dimensions[axis]
                if not lower <= value <= upper:
                    errors.append(
                        f"{label.filename}: {name} {value:.0f} mm is outside "
                        f"the annotated range [{lower:.0f}, {upper:.0f}] mm"
                    )
        elif frame.body_found:
            errors.append(f"{label.filename}: expected no person, but body=yes")

    body_ratio = body_count / total if total else 0.0
    head_ratio = head_count / total if total else 0.0
    hands_ratio = hands_count / total if total else 0.0
    profile_ratio = profile_count / total if total else 0.0

    status = "PASS" if not errors else "FAIL"
    summary = (
        f"### {relative_dir.as_posix()} — {status}\n"
        f"- Frames processed: **{total}**\n"
        f"- Person/body detections: **{body_count}/{total} ({body_ratio:.2%})**\n"
        f"- Detection coverage excluding labelled empty frames: "
        f"{coverage_count}/{len(coverage)} ({coverage_ratio:.2%}, minimum {min_body_ratio:.0%})\n"
        f"- Head proposals: {head_count}/{total} ({head_ratio:.2%})\n"
        f"- Two hand candidates: {hands_count}/{total} ({hands_ratio:.2%})\n"
        f"- 3D head-profile detections: {profile_count}/{total} ({profile_ratio:.2%})\n"
        f"- Annotated person frames checked: {checked_positive}\n"
    )
    if errors:
        summary += "\n**Errors:**\n" + "".join(f"- {error}\n" for error in errors)
    return summary, not errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay all annotated recordings and verify person detection."
    )
    parser.add_argument("--inspector", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--min-body-detection-ratio", type=float, default=0.95)
    args = parser.parse_args()

    inspector = args.inspector.resolve()
    recordings_root = args.recordings.resolve()
    reports_dir = args.reports.resolve()
    if not inspector.is_file():
        parser.error(f"sequence inspector executable not found: {inspector}")
    if not recordings_root.is_dir():
        parser.error(f"recordings directory not found: {recordings_root}")
    if not math.isfinite(args.min_body_detection_ratio) or not (
        0.0 < args.min_body_detection_ratio <= 1.0
    ):
        parser.error("--min-body-detection-ratio must be in (0, 1]")

    recording_dirs = sorted(
        path.parent for path in recordings_root.rglob("recording.csv")
    )
    if not recording_dirs:
        print(f"No recording.csv files found under {recordings_root}", file=sys.stderr)
        return 2

    reports_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[str] = []
    all_passed = True
    for recording_dir in recording_dirs:
        try:
            summary, passed = verify_recording(
                inspector,
                recording_dir,
                recordings_root,
                reports_dir,
                args.min_body_detection_ratio,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            relative = recording_dir.relative_to(recordings_root)
            summary = f"### {relative.as_posix()} — FAIL\n- {error}\n"
            passed = False
        summaries.append(summary)
        all_passed = all_passed and passed
        print(summary)

    overall = (
        "## Recorded human-detection verification: "
        + ("PASS" if all_passed else "FAIL")
        + "\n\n"
        + "\n".join(summaries)
    )
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as stream:
            stream.write(overall)

    (reports_dir / "summary.md").write_text(overall, encoding="utf-8")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
