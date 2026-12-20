import math
import unittest

from kinect_vr import Joint, PoseFrame, Quaternion, Vec3
from kinect_vr.tracking.points import PointTracker


def frame(
    timestamp: float,
    *,
    head: Vec3 | None = None,
    left: Vec3 | None = None,
    right: Vec3 | None = None,
    head_rotation: Quaternion | None = None,
    confidence: float = 1.0,
) -> PoseFrame:
    joints: dict[str, Joint] = {}
    if head is not None:
        joints["head"] = Joint(head, confidence)
    if left is not None:
        joints["hand_left"] = Joint(left, confidence)
    if right is not None:
        joints["hand_right"] = Joint(right, confidence)
    return PoseFrame(timestamp, joints=joints, head_rotation=head_rotation)


class PointTrackerTests(unittest.TestCase):
    def test_states_follow_observation_age(self):
        tracker = PointTracker(max_prediction=0.25, confidence_half_life=0.1)
        tracker.push(frame(
            0.0,
            head=Vec3(0, 1.7, 2.0),
            left=Vec3(-0.5, 1.2, 1.8),
            right=Vec3(0.5, 1.2, 1.8),
            head_rotation=Quaternion(),
        ))
        observed = tracker.estimate(0.0)
        self.assertEqual(observed.head.position.state, "observed")
        self.assertEqual(observed.head.rotation_state, "observed")
        self.assertEqual(observed.hands["hand_left"].state, "observed")

        predicted = tracker.estimate(0.1)
        self.assertEqual(predicted.head.position.state, "predicted")
        self.assertEqual(predicted.head.rotation_state, "predicted")
        self.assertAlmostEqual(predicted.head.position.confidence, 0.5, places=5)
        self.assertAlmostEqual(predicted.hands["hand_left"].confidence, 0.5, places=5)

    def test_lost_after_horizon_with_zero_confidence(self):
        tracker = PointTracker(max_prediction=0.25)
        tracker.push(frame(0.0, head=Vec3(0, 1.7, 2.0), left=Vec3(-0.5, 1.2, 1.8)))
        lost = tracker.estimate(0.26)
        self.assertEqual(lost.head.position.state, "lost")
        self.assertEqual(lost.head.position.confidence, 0.0)
        self.assertEqual(lost.head.rotation_state, "lost")
        self.assertEqual(lost.head.rotation_confidence, 0.0)
        self.assertEqual(lost.hands["hand_left"].state, "lost")
        self.assertEqual(lost.hands["hand_left"].confidence, 0.0)
        self.assertNotIn("hand_right", lost.hands)

    def test_losing_one_hand_does_not_reset_head_or_other_hand(self):
        tracker = PointTracker(max_prediction=0.25, confidence_half_life=0.12)
        tracker.push(frame(
            0.0,
            head=Vec3(0, 1.7, 2.0),
            left=Vec3(-0.5, 1.2, 1.8),
            right=Vec3(0.5, 1.2, 1.8),
        ))
        tracker.push(frame(0.1, head=Vec3(0, 1.7, 2.0), right=Vec3(0.5, 1.2, 1.8)))
        result = tracker.estimate(0.30)
        self.assertEqual(result.hands["hand_left"].state, "lost")
        self.assertEqual(result.head.position.state, "predicted")
        self.assertEqual(result.hands["hand_right"].state, "predicted")
        self.assertGreater(result.head.position.confidence, 0.0)
        self.assertGreater(result.hands["hand_right"].confidence, 0.0)

    def test_linear_speed_clamp_limits_outlier(self):
        tracker = PointTracker(
            max_linear_speed={"head": 2.0},
            confidence_half_life=10.0,
        )
        tracker.push(frame(0.0, head=Vec3(0, 1.7, 2.0)))
        tracker.push(frame(0.1, head=Vec3(10, 1.7, 2.0)))
        at_observation = tracker.estimate(0.1).head.position.position
        later = tracker.estimate(0.2).head.position.position
        self.assertLess(at_observation.x, 10.0)
        self.assertLessEqual((later - at_observation).length(), 2.0 * 0.1 + 1e-6)

    def test_angular_speed_clamp_limits_rotation_prediction(self):
        tracker = PointTracker(max_angular_speed=5.0, confidence_half_life=10.0)
        tracker.push(frame(0.0, head=Vec3(0, 1.7, 2.0), head_rotation=Quaternion()))
        tracker.push(frame(
            0.1,
            head=Vec3(0, 1.7, 2.0),
            head_rotation=Quaternion.from_yaw(2.0),
        ))
        observed = tracker.estimate(0.1).head
        predicted = tracker.estimate(0.2).head
        self.assertEqual(predicted.rotation_state, "predicted")
        self.assertLessEqual(
            observed.rotation.angular_distance(predicted.rotation),
            5.0 * 0.1 + 1e-4,
        )

    def test_missing_rotation_is_not_invented(self):
        tracker = PointTracker()
        tracker.push(frame(0.0, head=Vec3(0, 1.7, 2.0)))
        result = tracker.estimate(0.0)
        self.assertEqual(result.head.rotation_state, "lost")
        self.assertEqual(result.head.rotation_confidence, 0.0)
        self.assertAlmostEqual(result.head.yaw_deg, 0.0)

    def test_rejects_nonfinite_and_non_monotonic_time(self):
        tracker = PointTracker()
        tracker.push(frame(1.0, head=Vec3(0, 1.7, 2.0)))
        with self.assertRaises(ValueError):
            tracker.estimate(math.nan)
        with self.assertRaises(ValueError):
            tracker.estimate(0.5)
        with self.assertRaises(ValueError):
            tracker.push(frame(1.0, head=Vec3(0, 1.7, 2.0)))

    def test_low_confidence_joint_counts_as_missing(self):
        tracker = PointTracker(min_confidence=0.4)
        tracker.push(frame(0.0, head=Vec3(0, 1.7, 2.0), left=Vec3(-0.5, 1.2, 1.8)))
        tracker.push(frame(0.1, left=Vec3(-0.5, 1.2, 1.8), confidence=0.1))
        result = tracker.estimate(0.1)
        self.assertEqual(result.hands["hand_left"].state, "predicted")
        self.assertEqual(result.head.position.state, "predicted")


if __name__ == "__main__":
    unittest.main()
