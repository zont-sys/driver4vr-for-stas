import unittest
from unittest.mock import Mock, patch
from kinect_vr.sources.device_clock import KinectDeviceClock

from kinect_vr.sources.libfreenect import FreenectDepthFrame, LibfreenectDepthSource


class FakeArray:
    shape = (2, 3)

    def copy(self):
        return self


class LibfreenectSourceTests(unittest.TestCase):
    def test_frame_statistics(self):
        class Pixels:
            shape = (2, 3)

            def __gt__(self, value):
                return self

            def __getitem__(self, value):
                return self

            @property
            def size(self):
                return 2

            def min(self):
                return 10

            def max(self):
                return 20

            def mean(self):
                return 15

        stats = FreenectDepthFrame(1.0, 42, Pixels()).statistics()
        self.assertEqual(stats["width"], 3)
        self.assertEqual(stats["height"], 2)
        self.assertEqual(stats["mean"], 15.0)

    def test_callback_copies_and_queues_frame(self):
        fake = Mock()
        fake.copy.return_value = fake
        source = LibfreenectDepthSource.__new__(LibfreenectDepthSource)
        source._stop = __import__("threading").Event()
        source._frames = __import__("queue").Queue(maxsize=2)
        source._clock = KinectDeviceClock()
        source._on_depth(None, fake, 100)
        frame = source._frames.get_nowait()
        fake.copy.assert_called_once_with()
        self.assertEqual(frame.device_timestamp_ticks, 100)


if __name__ == "__main__":
    unittest.main()
