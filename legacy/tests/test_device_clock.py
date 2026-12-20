import unittest

from kinect_vr.sources.device_clock import KinectDeviceClock


class KinectDeviceClockTests(unittest.TestCase):
    def test_converts_60mhz_ticks_to_seconds(self):
        clock = KinectDeviceClock()
        first = clock.convert(100, received_at=50.0)
        second = clock.convert(2_002_255, received_at=50.034)
        self.assertEqual(first, 50.0)
        self.assertAlmostEqual(second - first, 2_002_155 / 60_000_000)
        self.assertAlmostEqual(second - first, 0.03336925)

    def test_handles_uint32_wraparound(self):
        clock = KinectDeviceClock()
        clock.convert(0xFFFFFF00, received_at=100.0)
        converted = clock.convert(0x00000100, received_at=100.001)
        self.assertAlmostEqual(converted - 100.0, 512 / 60_000_000)

    def test_stuck_device_timestamp_falls_back_to_arrival_time(self):
        clock = KinectDeviceClock()
        first = clock.convert(3_076_084_815, received_at=10.0)
        second = clock.convert(3_076_084_815, received_at=10.033)
        third = clock.convert(3_076_084_815, received_at=10.066)
        self.assertEqual(first, 10.0)
        self.assertAlmostEqual(second - first, 0.033)
        self.assertAlmostEqual(third - second, 0.033)

    def test_resumes_tick_mapping_after_stuck_timestamp(self):
        clock = KinectDeviceClock()
        raw = 3_076_084_815
        clock.convert(raw, received_at=10.0)
        clock.convert(raw, received_at=10.033)
        last = clock.convert(raw, received_at=10.066)
        resumed = clock.convert(raw + 2_000_000, received_at=10.2)
        self.assertGreaterEqual(resumed, last)
        self.assertAlmostEqual(resumed - last, 2_000_000 / 60_000_000, places=6)

    def test_does_not_go_backwards_when_arrival_time_repeats(self):
        clock = KinectDeviceClock()
        first = clock.convert(100, received_at=5.0)
        second = clock.convert(100, received_at=5.0)
        third = clock.convert(100, received_at=4.9)
        self.assertEqual(second, first)
        self.assertEqual(third, second)


if __name__ == "__main__":
    unittest.main()
