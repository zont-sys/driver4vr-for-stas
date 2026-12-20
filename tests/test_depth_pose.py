import unittest

import numpy as np

from kinect_vr.tracking.depth_pose import DepthPoseDetector


class DepthPoseDetectorTests(unittest.TestCase):
    def test_detects_head_and_both_foreground_hands(self):
        depth = np.full((480, 640), 4000, dtype=np.uint16)
        # Torso and head at 2 m.
        depth[210:430, 240:400] = 2000
        depth[90:210, 275:365] = 2000
        # Hands in front of the torso.
        depth[250:290, 90:135] = 1500
        depth[250:290, 505:550] = 1500
        pose = DepthPoseDetector().detect(depth, 1.0)
        self.assertIsNotNone(pose)
        assert pose is not None
        self.assertIn("head", pose.joints)
        self.assertIn("hand_left", pose.joints)
        self.assertIn("hand_right", pose.joints)
        self.assertGreater(pose.joints["hand_left"].position.x, -1.0)
        self.assertLess(pose.joints["hand_right"].position.x, 1.0)
        self.assertGreater(pose.joints["head"].position.y, 0.0)

    def test_blob_detector_ignores_tiny_nearby_objects(self):
        depth = np.full((480, 640), 4000, dtype=np.uint16)
        depth[210:430, 240:400] = 2000
        depth[90:210, 275:365] = 2000
        depth[250:290, 90:135] = 1500
        depth[250:290, 505:550] = 1500
        depth[300:304, 12:16] = 1200
        detector = DepthPoseDetector(backend="cpu")
        pose = detector.detect(depth, 1.0)
        self.assertIsNotNone(pose)
        assert pose is not None
        self.assertIn("hand_left", pose.joints)
        self.assertGreater(detector._last_hand_pixels["left"][0], 15.0)

    def test_blob_detector_does_not_call_torso_edges_hands(self):
        depth = np.full((480, 640), 4000, dtype=np.uint16)
        depth[210:430, 240:400] = 2000
        depth[90:210, 275:365] = 2000
        pose = DepthPoseDetector(backend="cpu").detect(depth, 1.0)
        self.assertIsNotNone(pose)
        assert pose is not None
        self.assertNotIn("hand_left", pose.joints)
        self.assertNotIn("hand_right", pose.joints)

    def test_blob_association_prefers_the_previous_hand(self):
        depth = np.full((480, 640), 4000, dtype=np.uint16)
        depth[210:430, 240:400] = 2000
        depth[90:210, 275:365] = 2000
        depth[250:290, 90:135] = 1500
        depth[250:290, 505:550] = 1500
        detector = DepthPoseDetector(backend="cpu")
        self.assertIsNotNone(detector.detect(depth, 1.0))
        first_x = detector._last_hand_pixels["left"][0]
        second_depth = depth.copy()
        second_depth[250:300, 28:76] = 1450
        self.assertIsNotNone(detector.detect(second_depth, 1.033))
        self.assertAlmostEqual(detector._last_hand_pixels["left"][0], first_x, delta=5.0)

    def test_returns_none_without_torso(self):
        depth = np.zeros((480, 640), dtype=np.uint16)
        self.assertIsNone(DepthPoseDetector().detect(depth, 1.0))

    def test_cpu_backend_can_be_forced(self):
        detector = DepthPoseDetector(backend="cpu")
        self.assertEqual(detector.backend, "cpu")
        self.assertIsNone(detector.detect(np.zeros((480, 640), dtype=np.uint16), 1.0))

    def test_auto_backend_is_cpu_or_cuda(self):
        detector = DepthPoseDetector(backend="auto")
        self.assertIn(detector.backend, {"cpu", "cuda"})

    def test_processing_stride_preserves_metric_position(self):
        full = np.full((480, 640), 4000, dtype=np.uint16)
        full[210:430, 240:400] = 2000
        full[90:210, 275:365] = 2000
        full[250:290, 90:135] = 1500
        full[250:290, 505:550] = 1500
        stride_one = DepthPoseDetector(backend="cpu", processing_stride=1).detect(full, 1.0)
        stride_four = DepthPoseDetector(backend="cpu", processing_stride=4).detect(full, 1.0)
        assert stride_one is not None and stride_four is not None
        self.assertAlmostEqual(stride_one.joints["head"].position.z, stride_four.joints["head"].position.z, delta=0.01)
        self.assertAlmostEqual(stride_one.joints["hand_left"].position.z, stride_four.joints["hand_left"].position.z, delta=0.02)


if __name__ == "__main__":
    unittest.main()
