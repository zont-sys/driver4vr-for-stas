#!/usr/bin/env python3
"""Inspect a committed Kinect recording and validate its landmark CSV.

Landmark annotations are intentionally stored as a small sidecar file outside
the large recording ZIP. The raw ZIP therefore does not need to be rewritten
whenever labels are added. If no sidecar exists, this tool also supports a
landmarks.csv embedded in the archive for backwards compatibility.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


def safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe ZIP member path: {name!r}")
    return path


def run_validator(validator: Path, recording_dir: Path) -> int:
    command = [sys.executable, str(validator.resolve()), str(recording_dir)]
    print("Running validator:", " ".join(command), flush=True)
    return subprocess.run(command, check=False).returncode


def inspect_archive(archive_path: Path) -> int:
    with zipfile.ZipFile(archive_path) as archive:
        files = [info for info in archive.infolist() if not info.is_dir()]
        csv_infos = [
            info for info in files
            if PurePosixPath(info.filename).name.lower() == "landmarks.csv"
        ]
        print(f"Archive: {archive_path}")
        print(f"Files: {len(files)}")
        print(f"Landmark CSV files in archive: {len(csv_infos)}")
        for info in csv_infos:
            print(f"  {info.filename} ({info.file_size} bytes)")

        if not csv_infos:
            print("RESULT: archive contains no landmarks.csv")
            return 2
        if len(csv_infos) > 1:
            print("RESULT: multiple landmark CSVs; refusing to guess which recording to validate")
            return 3

        csv_info = csv_infos[0]
        csv_path = safe_member(csv_info.filename)
        parent = csv_path.parent
        pgm_infos = []
        for info in files:
            member = safe_member(info.filename)
            if member.parent == parent and member.suffix.lower() == ".pgm":
                pgm_infos.append(info)

        with archive.open(csv_info) as stream:
            text_stream = __import__("io").TextIOWrapper(
                stream, encoding="utf-8-sig", newline=""
            )
            reader = csv.DictReader(text_stream)
            print("CSV header:", reader.fieldnames)
            counts: Counter[str] = Counter()
            frames: set[str] = set()
            row_count = 0
            sample: list[dict[str, str]] = []
            for row in reader:
                row_count += 1
                counts[row.get("landmark", "<missing>")] += 1
                if row.get("filename"):
                    frames.add(row["filename"])
                if len(sample) < 5:
                    sample.append(row)
            print(f"CSV rows: {row_count}")
            print(f"Distinct frames: {len(frames)}")
            print("Labels by landmark:")
            for name, count in sorted(counts.items()):
                print(f"  {name}: {count}")
            print("First rows:", sample)

        if not pgm_infos:
            print("RESULT: no PGM frames beside landmarks.csv in archive")
            return 4

        with tempfile.TemporaryDirectory(prefix="driver4vr-archive-") as temp:
            root = Path(temp)
            recording_dir = root.joinpath(*parent.parts) if parent.parts else root
            recording_dir.mkdir(parents=True, exist_ok=True)
            for info in [csv_info, *pgm_infos]:
                member = safe_member(info.filename)
                destination = root.joinpath(*member.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, destination.open("wb") as target:
                    while chunk := source.read(1024 * 1024):
                        target.write(chunk)
            print(f"Adjacent PGM frames: {len(pgm_infos)}")
            return run_validator(VALIDATOR_PATH, recording_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="recording ZIP or its expanded recording directory")
    parser.add_argument(
        "--validator",
        type=Path,
        default=Path("tools/validate_landmark_annotations.py"),
    )
    args = parser.parse_args()

    if args.archive.is_dir():
        recording_dir = args.archive
        archive_path = recording_dir.with_suffix(".zip")
    else:
        archive_path = args.archive
        recording_dir = archive_path.parent / archive_path.stem

    if not archive_path.is_file() and not recording_dir.is_dir():
        raise FileNotFoundError(f"neither recording directory nor ZIP exists: {recording_dir}, {archive_path}")

    if recording_dir.is_dir() and (recording_dir / "landmarks.csv").is_file():
        print(f"Using expanded recording sidecar: {recording_dir / 'landmarks.csv'}")
        return run_validator(args.validator, recording_dir)

    if not archive_path.is_file():
        print(f"RESULT: no landmarks.csv in expanded recording directory: {recording_dir}")
        return 2

    # Preserve the embedded-CSV fallback for older archives. The validator
    # path is passed explicitly so this helper also works from unit tests.
    global VALIDATOR_PATH
    VALIDATOR_PATH = args.validator
    result = inspect_archive(archive_path)
    if result == 2:
        print(f"RESULT: no landmarks.csv in expanded recording directory or archive ({recording_dir})")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
