import unittest

from kinect_vr.sources.v4l2 import unpack_y10b


def pack_y10b(values):
    output = bytearray()
    for offset in range(0, len(values), 4):
        a, b, c, d = (list(values[offset : offset + 4]) + [0, 0, 0, 0])[:4]
        output.extend((a & 0xFF, ((a >> 8) & 3) | ((b & 0x3F) << 2), ((b >> 6) & 0x0F) | ((c & 0x0F) << 4), ((c >> 4) & 0x3F) | ((d & 3) << 6), d >> 2))
    return bytes(output)


class Y10BTests(unittest.TestCase):
    def test_round_trip(self):
        values = [0, 1, 17, 255, 256, 511, 768, 1023]
        self.assertEqual(list(unpack_y10b(pack_y10b(values), len(values))), values)

    def test_rejects_short_payload(self):
        with self.assertRaises(ValueError):
            list(unpack_y10b(b"\0" * 4, 4))


if __name__ == "__main__":
    unittest.main()
