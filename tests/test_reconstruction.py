import json
import math
import unittest

from kinect_vr import BodyCalibration, Joint, PoseFrame, Quaternion, Vec3
from kinect_vr.reconstruction.arm_ik import solve_two_bone_ik
from kinect_vr.reconstruction.body_solver import BodySolver
from kinect_vr.tracking.points import PointTracker
from kinect_vr.tracking.pipeline import TrackingPipeline


def make_frame(
    timestamp: float,
    head: Vec3 | None = Vec3(0.0, 1.7, 2.0),
    left: Vec3 | None = Vec3(-0.45, 1.2, 1.8),
    right: Vec3 | None = Vec3(0.45, 1.2, 1.8),
    head_rotation: Quaternion | None = None,
) -> PoseFrame:
    joints: dict[str, Joint] = {}
    if head is not None:
        joints["head"] = Joint(head)
    if left is not None:
        joints["hand_left"] = Joint(left)
    if right is not None:
        joints["hand_right"] = Joint(right)
    return PoseFrame(timestamp, joints=joints, head_rotation=head_rotation)


class CalibrationTests(unittest.TestCase):
    def test_height_scaling_and_overrides(self):
        calibration = BodyCalibration.from_height(1.90, shoulder_width_m=0.44)
        self.assertAlmostEqual(calibration.shoulder_width_m, 0.44)
        self.assertAlmostEqual(calibration.upper_arm_m, round(1.90 * 0.172, 4))
        with self.assertRaises(ValueError):
            BodyCalibration.from_height(0.1)
        with self.assertRaises(ValueError):
            BodyCalibration.from_height(1.8, unknown_field=1.0)
        with self.assertRaises(ValueError):
            BodyCalibration(shoulder_width_m=-1.0)


class ArmIkTests(unittest.TestCase):
    def setUp(self):
        self.shoulder = Vec3(0.2, 1.4, 2.0)
        self.upper, self.lower = 0.30, 0.26

    def test_reachable_solution_preserves_bone_lengths(self):
        target = Vec3(0.55, 1.15, 1.75)
        solution = solve_two_bone_ik(
            self.shoulder, target, self.upper, self.lower, Vec3(0.0, -1.0, 0.0)
        )
        self.assertFalse(solution.clamped)
        self.assertFalse(solution.ambiguous)
        self.assertAlmostEqual((solution.elbow - solution.shoulder).length(), self.upper, places=6)
        self.assertAlmostEqual((solution.hand - solution.elbow).length(), self.lower, places=6)
        self.assertAlmostEqual((solution.hand - target).length(), 0.0, places=6)

    def test_elbow_follows_pole_side(self):
        target = Vec3(0.45, 1.15, 1.75)
        pole = Vec3(0.0, -1.0, 0.0)
        solution = solve_two_bone_ik(self.shoulder, target, self.upper, self.lower, pole)
        axis = (target - self.shoulder).normalized()
        relative = solution.elbow - self.shoulder
        perpendicular = relative - axis * relative.dot(axis)
        self.assertGreater(perpendicular.dot(pole), 0.0)

    def test_unreachable_target_is_clamped(self):
        target = self.shoulder + Vec3(2.0, 0.0, 0.0)
        solution = solve_two_bone_ik(
            self.shoulder, target, self.upper, self.lower, Vec3(0.0, -1.0, 0.0)
        )
        self.assertTrue(solution.clamped)
        self.assertLessEqual(
            (solution.hand - self.shoulder).length(), self.upper + self.lower + 1e-6
        )
        self.assertAlmostEqual((solution.hand - self.shoulder).length(), self.upper + self.lower - 1e-4, places=6)
        self.assertLess(solution.confidence, 0.6)

    def test_too_close_target_is_clamped(self):
        target = self.shoulder + Vec3(0.01, 0.0, 0.0)
        solution = solve_two_bone_ik(
            self.shoulder, target, self.upper, self.lower, Vec3(0.0, -1.0, 0.0)
        )
        self.assertTrue(solution.clamped)
        self.assertGreaterEqual(
            (solution.hand - self.shoulder).length(), abs(self.upper - self.lower)
        )
        self.assertAlmostEqual((solution.elbow - solution.shoulder).length(), self.upper, places=5)

    def test_degenerate_pole_is_flagged_and_finite(self):
        target = self.shoulder + Vec3(0.3, 0.0, 0.0)
        solution = solve_two_bone_ik(
            self.shoulder, target, self.upper, self.lower, Vec3(1.0, 0.0, 0.0)
        )
        self.assertTrue(solution.ambiguous)
        self.assertTrue(math.isfinite(solution.elbow.x))
        self.assertAlmostEqual((solution.elbow - solution.shoulder).length(), self.upper, places=5)
        self.assertLess(solution.confidence, 0.6)

    def test_rejects_nonpositive_lengths(self):
        with self.assertRaises(ValueError):
            solve_two_bone_ik(self.shoulder, self.shoulder, 0.0, 0.3, Vec3())
        with self.assertRaises(ValueError):
            solve_two_bone_ik(self.shoulder, self.shoulder, 0.3, -0.1, Vec3())


class BodySolverTests(unittest.TestCase):
    def _calibration(self) -> BodyCalibration:
        return BodyCalibration.from_height(1.75)

    def _solve(self, solver: BodySolver, tracker: PointTracker, now: float):
        estimate = solver.solve(tracker.estimate(now))
        self.assertIsNotNone(estimate)
        return estimate

    def test_all_unobserved_joints_are_marked_estimated(self):
        calibration = self._calibration()
        tracker = PointTracker()
        solver = BodySolver(calibration=calibration)
        tracker.push(make_frame(0.0, head_rotation=Quaternion()))
        estimate = self._solve(solver, tracker, 0.0)
        self.assertEqual(estimate.joints["head"].source, "tracked")
        self.assertEqual(estimate.joints["hand_left"].source, "tracked")
        self.assertEqual(estimate.joints["hand_right"].source, "tracked")
        for name in (
            "neck", "shoulder_left", "shoulder_right", "spine_mid",
            "spine_base", "pelvis", "hip_left", "hip_right", "knee_left",
            "knee_right", "ankle_left", "ankle_right", "elbow_left",
            "elbow_right",
        ):
            self.assertEqual(estimate.joints[name].source, "estimated", name)
            self.assertLess(estimate.joints[name].confidence, 1.0, name)
        self.assertEqual(estimate.points["head"]["position"]["state"], "observed")
        self.assertIn("rotation_confidence", estimate.points["head"])

    def test_segment_lengths_match_calibration(self):
        calibration = self._calibration()
        tracker = PointTracker()
        solver = BodySolver(calibration=calibration)
        tracker.push(make_frame(0.0, head_rotation=Quaternion()))
        joints = self._solve(solver, tracker, 0.0).joints
        self.assertAlmostEqual(
            (joints["neck"].position - joints["head"].position).length(),
            calibration.neck_m, places=5,
        )
        self.assertAlmostEqual(
            (joints["shoulder_right"].position - joints["shoulder_left"].position).length(),
            calibration.shoulder_width_m, places=5,
        )
        self.assertAlmostEqual(
            (joints["elbow_left"].position - joints["shoulder_left"].position).length(),
            calibration.upper_arm_m, places=5,
        )
        self.assertAlmostEqual(
            (joints["hand_left"].position - joints["elbow_left"].position).length(),
            calibration.forearm_m, places=5,
        )
        self.assertAlmostEqual(
            (joints["hip_left"].position - joints["pelvis"].position).length(),
            calibration.hip_width_m * 0.5, places=5,
        )
        self.assertAlmostEqual(
            (joints["knee_left"].position - joints["hip_left"].position).length(),
            calibration.thigh_m, places=5,
        )
        self.assertAlmostEqual(
            (joints["ankle_left"].position - joints["knee_left"].position).length(),
            calibration.shin_m, places=5,
        )

    def test_unreachable_hand_is_clamped_and_flagged(self):
        calibration = self._calibration()
        tracker = PointTracker(max_linear_speed={"hand_left": 100.0})
        solver = BodySolver(calibration=calibration)
        tracker.push(make_frame(0.0, left=Vec3(8.0, 1.2, 1.8), head_rotation=Quaternion()))
        estimate = self._solve(solver, tracker, 0.0)
        shoulder = estimate.joints["shoulder_left"].position
        hand = estimate.joints["hand_left"].position
        self.assertLessEqual(
            (hand - shoulder).length(),
            calibration.upper_arm_m + calibration.forearm_m + 1e-4,
        )
        self.assertTrue(estimate.hand_status["hand_left"]["clamped"])

    def test_torso_follows_head_yaw_slowly(self):
        calibration = self._calibration()
        tracker = PointTracker()
        solver = BodySolver(calibration=calibration, body_follow=0.15)
        yaw = math.radians(90.0)
        for index in range(31):
            timestamp = index / 30.0
            tracker.push(make_frame(
                timestamp,
                head=Vec3(0.0, 1.7, 2.0),
                head_rotation=Quaternion.from_yaw(yaw),
            ))
            self._solve(solver, tracker, timestamp)
        expected_limit = math.radians(90.0) * 0.15
        self.assertGreater(solver.body_yaw_rad, 0.0)
        self.assertLessEqual(abs(solver.body_yaw_rad), expected_limit + 1e-6)
        # A 1-metre head shift must move the pelvis with the head, not rotate
        # the torso further.
        yaw_before = solver.body_yaw_rad
        timestamp = 31 / 30.0
        tracker.push(make_frame(timestamp, head=Vec3(1.0, 1.7, 2.0), head_rotation=Quaternion.from_yaw(yaw)))
        self._solve(solver, tracker, timestamp)
        self.assertAlmostEqual(solver.body_yaw_rad, yaw_before, places=6)

    def test_pipeline_lost_hand_does_not_zero_head_or_other_hand(self):
        pipeline = TrackingPipeline(max_prediction=0.25, confidence_half_life=0.12)
        pipeline.process(make_frame(0.0, head_rotation=Quaternion()))
        pipeline.process(make_frame(0.1, left=None, head_rotation=Quaternion()))
        estimate = pipeline.estimate(0.30)
        self.assertIsNotNone(estimate)
        self.assertEqual(estimate.points["hand_left"]["state"], "lost")
        self.assertEqual(estimate.points["hand_right"]["state"], "predicted")
        self.assertEqual(estimate.points["head"]["position"]["state"], "predicted")
        self.assertEqual(estimate.joints["hand_left"].source, "estimated")
        self.assertEqual(estimate.joints["head"].source, "predicted")
        self.assertGreater(estimate.confidence, 0.0)
        # A missing hand is never represented by the zero marker.
        self.assertNotEqual(estimate.joints["hand_left"].position, Vec3())
        self.assertGreater(estimate.joints["hand_left"].position.length(), 0.1)

    def test_pipeline_expires_to_lost_and_zero_confidence(self):
        pipeline = TrackingPipeline(max_prediction=0.25)
        pipeline.process(make_frame(0.0, head_rotation=Quaternion()))
        estimate = pipeline.estimate(0.30)
        self.assertIsNotNone(estimate)
        self.assertEqual(estimate.points["head"]["position"]["state"], "lost")
        self.assertEqual(estimate.confidence, 0.0)
        self.assertEqual(estimate.joints["head"].confidence, 0.0)
        self.assertEqual(estimate.joints["head"].source, "estimated")

    def test_output_is_json_serializable_with_provenance(self):
        pipeline = TrackingPipeline()
        estimate = pipeline.process(make_frame(0.0, head_rotation=Quaternion()))
        payload = json.dumps(estimate.to_dict())
        data = json.loads(payload)
        self.assertEqual(data["format_version"], 2)
        self.assertEqual(data["joints"]["head"]["source"], "tracked")
        self.assertEqual(data["joints"]["pelvis"]["source"], "estimated")
        self.assertIn("points", data)
        self.assertIn("hand_status", data)


if __name__ == "__main__":
    unittest.main()
