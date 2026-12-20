import unittest

from kinect_vr.sources.libfreenect_ir import FreenectIrFrame


class FakePixels:
    shape = (480, 640)

    def min(self):
        return 1

    def max(self):
        return 255

    def mean(self):
        return 128


class IrFrameTests(unittest.TestCase):
    def test_frame_is_not_rgb_metadata(self):
        stats = FreenectIrFrame(1.0, 10, FakePixels()).statistics()
        self.assertEqual(stats["width"], 640)
        self.assertEqual(stats["height"], 480)
        self.assertEqual(stats["mean"], 128.0)


if __name__ == "__main__":
    unittest.main()
