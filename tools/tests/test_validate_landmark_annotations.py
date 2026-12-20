from __future__ import annotations

import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR))

import validate_landmark_annotations as validator  # noqa: E402


class LandmarkValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.recording_dir = Path(self.temporary.name)
        self.frame_path = self.recording_dir / "depth_000001.pgm"
        self.frame_path.write_bytes(b"P5\n2 2\n65535\n" + b"\x05\xdc" * 4)
        self.csv_path = self.recording_dir / "landmarks.csv"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_rows(self, rows: list[list[str]]) -> None:
        with self.csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(validator.FIELDS)
            writer.writerows(rows)

    @staticmethod
    def visible_row(landmark: str, x: str = "0.5", y: str = "0.5") -> list[str]:
        return [
            "1", "depth_000001.pgm", landmark, "visible",
            x, y, "1500", "0.0", "0.0", "1.5",
        ]

    def test_complete_frame_with_both_hands_is_accepted(self) -> None:
        rows = [self.visible_row("head_center")]
        rows.extend(
            self.visible_row(f"{side}_{point}")
            for side in ("left", "right")
            for point in validator.HAND_POINTS
        )
        self.write_rows(rows)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(validator.validate(self.csv_path, True), 0)

    def test_duplicate_landmark_is_rejected(self) -> None:
        self.write_rows([
            self.visible_row("head_center"),
            self.visible_row("head_center"),
        ])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "invalid annotation row"):
                validator.validate(self.csv_path, False)

    def test_pixel_outside_frame_is_rejected(self) -> None:
        self.write_rows([self.visible_row("head_center", x="2.0")])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "invalid annotation row"):
                validator.validate(self.csv_path, False)

    def test_occluded_landmark_has_no_coordinates(self) -> None:
        self.write_rows([[
            "1", "depth_000001.pgm", "left_wrist", "occluded",
            "", "", "", "", "", "",
        ]])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(validator.validate(self.csv_path, False), 0)


if __name__ == "__main__":
    unittest.main()
