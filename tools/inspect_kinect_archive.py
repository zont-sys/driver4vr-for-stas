#!/usr/bin/env python3
"""Inspect a committed Kinect recording ZIP and validate its landmark CSV.

This is a diagnostic for archives that are stored in GitHub but whose contents
are not expanded into the repository tree. It never modifies the archive.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import PurePosixPath
from pathlib import Path


def safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe ZIP member path: {name!r}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--validator",
        type=Path,
        default=Path("tools/validate_landmark_annotations.py"),
    )
    args = parser.parse_args()

    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)
    with zipfile.ZipFile(args.archive) as archive:
        files = [info for info in archive.infolist() if not info.is_dir()]
        csv_infos = [
            info for info in files
            if PurePosixPath(info.filename).name.lower() == "landmarks.csv"
        ]
        print(f"Archive: {args.archive}")
        print(f"Files: {len(files)}")
        print(f"Landmark CSV files: {len(csv_infos)}")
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
            text_stream = __import__("io").TextIOWrapper(stream, encoding="utf-8-sig", newline="")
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
            command = [
                sys.executable,
                str(args.validator.resolve()),
                str(recording_dir),
            ]
            print("Running validator:", " ".join(command), flush=True)
            return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
