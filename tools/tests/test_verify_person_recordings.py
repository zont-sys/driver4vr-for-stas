from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_person_recordings as verifier


class VerifyPersonRecordingsTests(unittest.TestCase):
    def test_explicitly_empty_frames_do_not_reduce_person_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = root / "session"
            session.mkdir()
            for filename in ("positive.pgm", "negative.pgm"):
                (session / filename).write_bytes(b"P2\n1 1\n255\n10\n")
            with (session / "person_presence.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("filename", "expected_person", "min_width_mm", "max_width_mm",
                                 "min_height_mm", "max_height_mm", "min_depth_mm", "max_depth_mm"))
                writer.writerow(("positive.pgm", "yes", 300, 500, 1500, 1900, 100, 300))
                writer.writerow(("negative.pgm", "no", "", "", "", "", "", ""))
            positive = "frame=0 file=positive.pgm size=1x1 body=yes body_size_m=(0.4,1.7,0.2)\n"
            for body in ("no", "yes"):
                with self.subTest(body=body):
                    negative = f"frame=1 file=negative.pgm size=1x1 body={body} head=lost\n"
                    result = subprocess.CompletedProcess([], 0, positive + negative, "")
                    with patch.object(verifier.subprocess, "run", return_value=result):
                        summary, ok = verifier.verify_recording(
                            Path("inspector"), session, root, root / "reports", 0.95
                        )
                    if body == "no":
                        self.assertTrue(ok, summary)
                    else:
                        self.assertFalse(ok)
                        self.assertIn("expected no person, but body=yes", summary)

    def test_uppercase_extension_and_fresh_stderr_are_supported(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = root / "session"
            session.mkdir()
            (session / "frame.PGM").write_bytes(b"P2\n1 1\n255\n10\n")
            (session / "person_presence.csv").write_text(
                "filename,expected_person,min_width_mm,max_width_mm,min_height_mm,"
                "max_height_mm,min_depth_mm,max_depth_mm\n"
                "frame.PGM,yes,300,500,1500,1900,100,300\n",
                encoding="utf-8",
            )
            self.assertEqual(verifier.load_labels(session / "person_presence.csv")[0].filename,
                             "frame.PGM")
            output = "frame=0 file=frame.PGM size=1x1 body=yes body_size_m=(0.4,1.7,0.2)\n"
            reports = root / "reports"
            stderr_path = reports / "session" / "sequence.stderr.txt"
            for diagnostic in ("first run warning", ""):
                result = subprocess.CompletedProcess([], 0, output, diagnostic)
                with patch.object(verifier.subprocess, "run", return_value=result):
                    _, ok = verifier.verify_recording(Path("inspector"), session, root, reports, 0.95)
                self.assertTrue(ok)
                self.assertEqual(stderr_path.read_text(encoding="utf-8"), diagnostic)

    def test_frame_filenames_with_spaces_are_preserved(self) -> None:
        report = "frame=0 file=some depth frame.pgm size=2x2 body=yes head=lost\n"
        self.assertIn("some depth frame.pgm", verifier.parse_inspector_report(report))
        report = "frame=1 file=part body=no hand_candidates=2.pgm size=2x2 body=yes head=lost\n"
        frame = verifier.parse_inspector_report(report)["part body=no hand_candidates=2.pgm"]
        self.assertTrue(frame.body_found)
        self.assertFalse(frame.two_hands)

    def test_only_explicit_head_and_exact_hand_count_are_counted(self) -> None:
        report = ("frame=0 file=a.pgm size=2x2 body=yes hand_candidates=20\n"
                  "frame=1 file=b.pgm size=2x2 body=yes head_px=(1,1) hand_candidates=2\n")
        frames = verifier.parse_inspector_report(report)
        self.assertFalse(frames["a.pgm"].head_found)
        self.assertFalse(frames["a.pgm"].two_hands)
        self.assertTrue(frames["b.pgm"].head_found)
        self.assertTrue(frames["b.pgm"].two_hands)
