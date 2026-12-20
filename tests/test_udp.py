import json
import socket
import unittest

from kinect_vr import Joint, PoseFrame, Vec3
from kinect_vr.output.udp import UdpJsonOutput
from kinect_vr.tracking.pipeline import TrackingPipeline


class UdpOutputTests(unittest.TestCase):
    def test_preserves_order_sequence_and_timestamps(self):
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(2.0)
        port = receiver.getsockname()[1]
        try:
            pipeline = TrackingPipeline()
            with UdpJsonOutput("127.0.0.1", port) as output:
                for index in range(3):
                    timestamp = index * 0.1
                    estimate = pipeline.process(PoseFrame(
                        timestamp,
                        joints={
                            "head": Joint(Vec3(0.0, 1.7, 2.0)),
                            "hand_left": Joint(Vec3(-0.4, 1.2, 1.8)),
                            "hand_right": Joint(Vec3(0.4, 1.2, 1.8)),
                        },
                    ))
                    self.assertIsNotNone(estimate)
                    output.send(estimate)

            messages = [
                json.loads(receiver.recvfrom(65535)[0]) for _ in range(3)
            ]
        finally:
            receiver.close()

        self.assertEqual([message["sequence"] for message in messages], [0, 1, 2])
        self.assertEqual(
            [message["pose"]["timestamp"] for message in messages],
            [0.0, 0.1, 0.2],
        )
        self.assertEqual(messages[0]["protocol"], "kinect-vr.pose")
        self.assertEqual(messages[0]["version"], 1)
        self.assertEqual(messages[0]["pose"]["format_version"], 2)

    def test_rejects_invalid_endpoint(self):
        with self.assertRaises(ValueError):
            UdpJsonOutput("127.0.0.1", 0)
        with self.assertRaises(ValueError):
            UdpJsonOutput("", 9000)


if __name__ == "__main__":
    unittest.main()
