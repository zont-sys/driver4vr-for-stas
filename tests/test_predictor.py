import unittest
import math

from kinect_vr import Joint, PoseFrame, PosePredictor, Quaternion, Vec3


class PosePredictorTests(unittest.TestCase):
    def test_predicts_translation_and_yaw(self):
        predictor = PosePredictor(prediction_lead=0.05, max_extrapolation=0.2)
        predictor.push(PoseFrame(1.0, Vec3(0, 0, 0), Quaternion.from_yaw(0)))
        predictor.push(PoseFrame(1.1, Vec3(1, 0, 0), Quaternion.from_yaw(0.2)))

        result = predictor.estimate(1.1)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertAlmostEqual(result.root_position.x, 1.26)
        self.assertAlmostEqual(result.rotation.y, Quaternion.from_yaw(0.3).y, places=5)
        self.assertTrue(result.predicted)

    def test_joint_prediction_and_confidence_decay(self):
        predictor = PosePredictor(prediction_lead=0, max_extrapolation=0.2)
        predictor.push(PoseFrame(0.0, joints={"head": Joint(Vec3(0, 1, 0))}))
        predictor.push(PoseFrame(0.1, joints={"head": Joint(Vec3(0, 2, 0))}))
        result = predictor.estimate(0.15)
        assert result is not None
        self.assertAlmostEqual(result.joints["head"].position.y, 2.4)
        self.assertLess(result.confidence, 1.0)

    def test_prediction_is_clamped_and_confidence_expires(self):
        predictor = PosePredictor(prediction_lead=0, max_extrapolation=0.1)
        predictor.push(PoseFrame(0.0, Vec3(0, 0, 0)))
        predictor.push(PoseFrame(0.1, Vec3(1, 0, 0)))
        result = predictor.estimate(1.0)
        assert result is not None
        self.assertAlmostEqual(result.root_position.x, 1.52)
        self.assertEqual(result.confidence, 0.0)
        self.assertAlmostEqual(result.prediction_age, 0.9)

    def test_rejects_out_of_order_observations(self):
        predictor = PosePredictor()
        predictor.push(PoseFrame(2.0))
        with self.assertRaises(ValueError):
            predictor.push(PoseFrame(1.0))

    def test_empty_predictor_has_no_estimate(self):
        self.assertIsNone(PosePredictor().estimate(0.0))

    def test_prediction_lead_does_not_decay_confidence(self):
        predictor = PosePredictor(prediction_lead=0.035)
        predictor.push(PoseFrame(1.0))
        result = predictor.estimate(1.0)
        assert result is not None
        self.assertEqual(result.confidence, 1.0)

    def test_velocity_resets_after_tracking_gap(self):
        predictor = PosePredictor(prediction_lead=0.05, velocity_reset_gap=0.25)
        predictor.push(PoseFrame(0.0, Vec3(0, 0, 0)))
        predictor.push(PoseFrame(0.1, Vec3(0.1, 0, 0)))
        predictor.push(PoseFrame(1.0, Vec3(5.0, 0, 0)))
        result = predictor.estimate(1.0)
        assert result is not None
        self.assertAlmostEqual(result.root_position.x, 5.0)

    def test_limits_velocity_after_position_spike(self):
        predictor = PosePredictor(prediction_lead=0.05, max_linear_speed=2.0, velocity_smoothing=1.0)
        predictor.push(PoseFrame(0.0, Vec3(0, 0, 0)))
        predictor.push(PoseFrame(0.1, Vec3(100, 0, 0)))
        result = predictor.estimate(0.1)
        assert result is not None
        self.assertAlmostEqual(result.root_position.x, 100.1)

    def test_rejects_nonfinite_now(self):
        predictor = PosePredictor()
        predictor.push(PoseFrame(0.0))
        with self.assertRaises(ValueError):
            predictor.estimate(math.nan)

    def test_rejects_time_earlier_than_latest_frame(self):
        predictor = PosePredictor()
        predictor.push(PoseFrame(1.0))
        with self.assertRaises(ValueError):
            predictor.estimate(0.9)


if __name__ == "__main__":
    unittest.main()
