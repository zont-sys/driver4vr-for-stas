import unittest

from kinect_vr import Joint, PoseFrame, Quaternion, Vec3
from kinect_vr.tracking.hands import HandVisibilityTracker


def frame(timestamp: float, left: Vec3 | None, right: Vec3 | None) -> PoseFrame:
    joints = {
        "shoulder_left": Joint(Vec3(-0.2, 1.4, 2.0)),
        "shoulder_right": Joint(Vec3(0.2, 1.4, 2.0)),
    }
    if left is not None:
        joints["hand_left"] = Joint(left)
    if right is not None:
        joints["hand_right"] = Joint(right)
    return PoseFrame(timestamp, Vec3(0, 0, 2), Quaternion(), joints)


class HandVisibilityTests(unittest.TestCase):
    def test_each_hand_has_independent_loss_state(self):
        tracker = HandVisibilityTracker()
        tracker.push(frame(0.0, Vec3(-0.7, 1.2, 1.8), Vec3(0.7, 1.2, 1.8)))
        tracker.push(frame(0.1, None, Vec3(0.8, 1.2, 1.8)))
        result = tracker.estimate(0.1)
        self.assertEqual(result["left"].status, "predicted")
        self.assertTrue(result["right"].visible)
        self.assertNotEqual(result["left"].position, Vec3())

    def test_long_loss_moves_to_neutral_without_zero_marker(self):
        tracker = HandVisibilityTracker()
        tracker.push(frame(0.0, Vec3(-0.7, 1.2, 1.8), Vec3(0.7, 1.2, 1.8)))
        tracker.push(frame(0.1, None, None))
        result = tracker.estimate(0.6)
        self.assertEqual(result["left"].status, "neutral")
        self.assertEqual(result["right"].status, "neutral")
        self.assertNotEqual(result["left"].position, Vec3())
        self.assertNotEqual(result["right"].position, Vec3())
        self.assertLess(result["left"].loss_age, 1.0)

    def test_reacquisition_is_blended(self):
        tracker = HandVisibilityTracker(reacquisition_blend=0.12)
        tracker.push(frame(0.0, Vec3(-0.7, 1.2, 1.8), Vec3(0.7, 1.2, 1.8)))
        tracker.push(frame(0.1, None, Vec3(0.7, 1.2, 1.8)))
        tracker.estimate(0.2)
        tracker.push(frame(0.25, Vec3(-0.2, 1.0, 1.5), Vec3(0.7, 1.2, 1.8)))
        at_start = tracker.estimate(0.25)["left"]
        self.assertEqual(at_start.status, "reacquiring")
        self.assertTrue(at_start.blended)
        after = tracker.estimate(0.5)["left"]
        self.assertEqual(after.status, "visible")
        self.assertFalse(after.blended)


if __name__ == "__main__":
    unittest.main()
