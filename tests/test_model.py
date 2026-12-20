import math
import unittest

from kinect_vr.model import Joint, PoseFrame, Quaternion, Vec3


class ModelValidationTests(unittest.TestCase):
    def test_quaternion_normalizes_at_construction(self):
        q = Quaternion(0, 0, 0, 2)
        self.assertEqual(q, Quaternion())

    def test_pose_rejects_nan_confidence_and_timestamp(self):
        with self.assertRaises(ValueError):
            PoseFrame(0.0, confidence=math.nan)
        with self.assertRaises(ValueError):
            PoseFrame(math.inf)

    def test_joints_are_immutable_snapshot(self):
        joints = {"head": Joint(Vec3(1, 2, 3))}
        pose = PoseFrame(1.0, joints=joints)
        joints.clear()
        self.assertIn("head", pose.joints)
        with self.assertRaises(TypeError):
            pose.joints["hand"] = Joint(Vec3(0, 0, 0))

    def test_vector_rejects_nonfinite_component(self):
        with self.assertRaises(ValueError):
            Vec3(math.nan, 0, 0)


if __name__ == "__main__":
    unittest.main()
