from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
SCRIPT = TOOLS_DIR / "inspect_kinect_archive.py"
VALIDATOR = TOOLS_DIR / "validate_landmark_annotations.py"
HEADER = (
    "frame_number,filename,landmark,visibility,x_px,y_px,depth_mm,"
    "x_m,y_m,z_m\n"
)
ROW = "1,depth_000001.pgm,head_center,visible,0.5,0.5,1500,0,0,1.5\n"
PGM = b"P5\n2 2\n65535\n" + b"\x05\xdc" * 4


class KinectArchiveAuditTests(unittest.TestCase):
    def run_audit(self, path: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(path),
                "--validator",
                str(VALIDATOR),
            ],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_expanded_sidecar_is_used_even_when_zip_has_no_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recording = root / "session"
            recording.mkdir()
            (recording / "depth_000001.pgm").write_bytes(PGM)
            (recording / "landmarks.csv").write_text(
                HEADER + ROW, encoding="utf-8"
            )
            with zipfile.ZipFile(root / "session.zip", "w") as archive:
                archive.writestr("session/depth_000001.pgm", PGM)

            result = self.run_audit(root / "session.zip")

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Using expanded recording sidecar", result.stdout)
            self.assertIn("Rows: 1", result.stdout)
            self.assertIn("Frames with head_center: 1", result.stdout)

    def test_embedded_csv_remains_supported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "session.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("session/landmarks.csv", HEADER + ROW)
                archive.writestr("session/depth_000001.pgm", PGM)

            result = self.run_audit(archive_path)

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Landmark CSV files in archive: 1", result.stdout)
            self.assertIn("Rows: 1", result.stdout)

    def test_missing_labels_are_reported_as_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "session.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("session/depth_000001.pgm", PGM)

            result = self.run_audit(archive_path)

            self.assertEqual(result.returncode, 2)
            self.assertIn("no landmarks.csv", result.stdout)


if __name__ == "__main__":
    unittest.main()
