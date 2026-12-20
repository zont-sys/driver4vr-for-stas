import json
import math
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from kinect_vr import Joint, PoseFrame, Quaternion, Vec3
from kinect_vr.neural_spec import FEATURE_HEIGHT, FEATURE_WIDTH, INPUT_HEIGHT, INPUT_WIDTH
from kinect_vr.rotation import (
    geodesic_angle_deg,
    matrix_to_quaternion,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)
from kinect_vr.tracking.depth_pose import DepthPoseDetector, KinectDepthIntrinsics
from kinect_vr.tracking.detectors import HybridDepthPoseDetector, create_detector
from kinect_vr.tracking.neural import (
    NeuralDepthPoseDetector,
    default_model_path,
    preprocess_depth,
)
from kinect_vr.tracking.pipeline import TrackingPipeline
from kinect_vr.tracking.points import PointTracker

MODEL_PATH = default_model_path()


def _quaternion_matrix(q: Quaternion) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class RotationTests(unittest.TestCase):
    def test_6d_round_trip_matches_rotation_matrix(self):
        q = Quaternion.from_axis_angle(Vec3(0.2, 1.0, -0.3), 0.9)
        matrix = _quaternion_matrix(q)
        recovered = rotation_6d_to_matrix(matrix_to_rotation_6d(matrix))
        np.testing.assert_allclose(recovered, matrix, atol=1e-5)

    def test_6d_orthonormalises_unnormalised_vector(self):
        matrix = _quaternion_matrix(Quaternion.from_yaw(0.7) * Quaternion.from_axis_angle(Vec3(1, 0, 0), 0.3))
        vector = matrix_to_rotation_6d(matrix)
        noisy = vector * 2.3 + 0.1
        recovered = rotation_6d_to_matrix(noisy)
        self.assertTrue(np.allclose(recovered.T @ recovered, np.eye(3), atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.det(recovered)), 1.0, places=6)
        self.assertLess(float(geodesic_angle_deg(recovered, matrix)), 5.0)

    def test_matrix_to_quaternion_matches_source_quaternion(self):
        for axis, angle in ((Vec3(0, 1, 0), 0.8), (Vec3(1, 0, 0), -0.4), (Vec3(0.3, -0.5, 1.0), 2.5)):
            q = Quaternion.from_axis_angle(axis, angle)
            x, y, z, w = matrix_to_quaternion(_quaternion_matrix(q))
            self.assertLess(Quaternion(x, y, z, w).angular_distance(q), 1e-6)

    def test_geodesic_angle_degrees(self):
        identity = np.eye(3)
        self.assertAlmostEqual(float(geodesic_angle_deg(identity, identity)), 0.0, places=5)
        rotated = _quaternion_matrix(Quaternion.from_yaw(math.radians(90.0)))
        self.assertAlmostEqual(float(geodesic_angle_deg(identity, rotated)), 90.0, places=4)


class PreprocessTests(unittest.TestCase):
    def test_downscales_kinect_medium_depth_to_network_input(self):
        depth = np.zeros((480, 640), dtype=np.uint16)
        depth[:, :] = 2000
        depth[0:40, :] = 0  # holes
        depth[:, 0:40] = 65000  # out of range
        tensor, valid_fraction = preprocess_depth(depth)
        self.assertEqual(tensor.shape, (2, INPUT_HEIGHT, INPUT_WIDTH))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(np.all((tensor[0] >= -1.0) & (tensor[0] <= 1.0)))
        self.assertTrue(np.all((tensor[1] == 0.0) | (tensor[1] == 1.0)))
        # Invalid depth is exactly zero in both channels.
        self.assertTrue(np.all(tensor[0][tensor[1] == 0.0] == 0.0))
        self.assertGreater(valid_fraction, 0.5)
        self.assertLess(valid_fraction, 1.0)
        # 2.0 m maps to (2.0 - 2.65) / 2.35 inside the valid band.
        valid_values = tensor[0][tensor[1] == 1.0]
        self.assertTrue(np.allclose(valid_values, (2.0 - 2.65) / 2.35, atol=1e-5))

    def test_rejects_invalid_arrays(self):
        with self.assertRaises(ValueError):
            preprocess_depth(np.zeros((0, 0), dtype=np.uint16))
        with self.assertRaises(ValueError):
            preprocess_depth(np.zeros((4, 4, 4), dtype=np.uint16))


class NeuralRuntimeTests(unittest.TestCase):
    def test_bundled_model_file_is_small_and_present(self):
        self.assertTrue(MODEL_PATH.is_file(), f"missing trained weights: {MODEL_PATH}")
        self.assertLess(MODEL_PATH.stat().st_size, 4_000_000)

    def test_missing_model_reports_actionable_error(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            NeuralDepthPoseDetector(model_path="/nonexistent/model.npz")
        self.assertIn("training", str(ctx.exception))

    def test_invalid_model_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npz"
            np.savez(path, foo=np.zeros(1))
            with self.assertRaises(ValueError):
                NeuralDepthPoseDetector(model_path=path)

    def test_runtime_geometry_constants_match_spec(self):
        detector = NeuralDepthPoseDetector(model_path=MODEL_PATH)
        self.assertEqual((detector.input_width, detector.input_height), (INPUT_WIDTH, INPUT_HEIGHT))
        self.assertEqual((detector.feature_width, detector.feature_height), (FEATURE_WIDTH, FEATURE_HEIGHT))
        self.assertEqual(detector.backend, "cpu")
        self.assertEqual(detector.name, "neural")

    def test_detects_head_hands_and_orientation_on_rendered_depth(self):
        from kinect_vr.training.synthetic_depth import render_synthetic_frame

        if not MODEL_PATH.is_file():
            self.skipTest("neural weights not trained yet")
        detector = NeuralDepthPoseDetector(model_path=MODEL_PATH)
        tested = 0
        for seed in range(12):
            frame = render_synthetic_frame(seed)
            if not frame.visible[0] or not (0.8 <= frame.head_xyz[2] <= 2.8):
                continue
            observation = detector.detect(frame.depth_mm, timestamp=1.5 + seed)
            self.assertIsNotNone(observation)
            assert observation is not None
            self.assertEqual(observation.timestamp, 1.5 + seed)
            self.assertIn("head", observation.joints)
            head = observation.joints["head"]
            error = (head.position - Vec3(*map(float, frame.head_xyz))).length()
            self.assertLess(error, 0.35)
            self.assertEqual(head.source, "tracked")
            self.assertIsNotNone(observation.head_rotation)
            self.assertIsNotNone(observation.head_rotation_confidence)
            self.assertGreaterEqual(observation.head_rotation_confidence, 0.0)
            self.assertLessEqual(observation.head_rotation_confidence, 1.0)
            for name in ("hand_left", "hand_right"):
                if name in observation.joints:
                    position = observation.joints[name].position
                    for value in (position.x, position.y, position.z):
                        self.assertTrue(math.isfinite(value))
            # Re-running the same frame is deterministic.
            again = detector.detect(frame.depth_mm, timestamp=1.5 + seed)
            self.assertEqual(observation.joints["head"].position, again.joints["head"].position)
            tested += 1
            if tested >= 3:
                break
        self.assertGreater(tested, 0, "no suitable synthetic validation frame")

    def test_blank_depth_returns_no_observation(self):
        detector = NeuralDepthPoseDetector(model_path=MODEL_PATH)
        self.assertIsNone(detector.detect(np.zeros((480, 640), dtype=np.uint16), 0.0))

    def test_detector_integrates_with_tracking_pipeline_and_body_solver(self):
        from kinect_vr.training.synthetic_depth import render_synthetic_frame

        if not MODEL_PATH.is_file():
            self.skipTest("neural weights not trained yet")
        detector = NeuralDepthPoseDetector(model_path=MODEL_PATH)
        pipeline = TrackingPipeline()
        frame = render_synthetic_frame(1)
        observation = detector.detect(frame.depth_mm, 10.0)
        self.assertIsNotNone(observation)
        estimate = pipeline.process(observation)
        self.assertIsNotNone(estimate)
        assert estimate is not None
        self.assertIn("head", estimate.joints)
        self.assertEqual(estimate.joints["head"].source, "tracked")
        self.assertEqual((estimate.points["head"]["rotation_state"]), "observed")
        self.assertGreater(estimate.points["head"]["rotation_confidence"], 0.0)
        # Estimated body joints must never be labelled tracked.
        for name in ("pelvis", "knee_left", "ankle_right", "elbow_left"):
            self.assertEqual(estimate.joints[name].source, "estimated")

    def test_hybrid_uses_blob_hands_and_keeps_neural_head_rotation(self):
        neural_head = Joint(Vec3(0.0, 1.65, 2.0), 0.9)
        neural_left = Joint(Vec3(-0.3, 1.2, 1.8), 0.5)
        blob_left = Joint(Vec3(-0.55, 1.15, 1.6), 0.85)
        blob_right = Joint(Vec3(0.55, 1.15, 1.6), 0.85)
        rotation = Quaternion.from_yaw(0.35)
        neural_frame = PoseFrame(
            timestamp=2.0,
            root_position=neural_head.position,
            joints={"head": neural_head, "hand_left": neural_left},
            head_rotation=rotation,
            head_rotation_confidence=0.72,
        )
        geometric_frame = PoseFrame(
            timestamp=2.0,
            root_position=Vec3(0.0, 1.6, 2.0),
            joints={
                "head": Joint(Vec3(0.0, 1.6, 2.0), 0.7),
                "hand_left": blob_left,
                "hand_right": blob_right,
            },
        )
        neural = SimpleNamespace(
            backend="cpu",
            detect=lambda _data, _timestamp: neural_frame,
            intrinsics_for=lambda width, height: KinectDepthIntrinsics(),
        )
        geometric = SimpleNamespace(detect=lambda _data, _timestamp: geometric_frame)
        hybrid = HybridDepthPoseDetector(neural, geometric)
        result = hybrid.detect(None, 2.0)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.joints["head"], neural_head)
        self.assertEqual(result.joints["hand_left"], blob_left)
        self.assertEqual(result.joints["hand_right"], blob_right)
        self.assertEqual(result.head_rotation, rotation)
        self.assertAlmostEqual(result.head_rotation_confidence or 0.0, 0.72)

    def test_create_detector_factory_and_auto_fallback(self):
        geometric = create_detector("geometric", backend="cpu")
        self.assertIsInstance(geometric, DepthPoseDetector)
        self.assertEqual(geometric.name, "geometric")
        if MODEL_PATH.is_file():
            auto = create_detector("auto", backend="cpu")
            self.assertIsInstance(auto, HybridDepthPoseDetector)
            self.assertEqual(auto.name, "hybrid")
            self.assertIsInstance(auto.neural, NeuralDepthPoseDetector)
            self.assertIsInstance(auto.geometric, DepthPoseDetector)
            hybrid = create_detector("hybrid", backend="cpu")
            self.assertIsInstance(hybrid, HybridDepthPoseDetector)
        fallback = create_detector("auto", backend="cpu", model_path="/nonexistent/model.npz")
        self.assertIsInstance(fallback, DepthPoseDetector)
        with self.assertRaises(FileNotFoundError):
            create_detector("neural", backend="cpu", model_path="/nonexistent/model.npz")
        with self.assertRaises(ValueError):
            create_detector("unknown")
        with self.assertRaises(ValueError):
            create_detector("neural", backend="tpu", model_path=MODEL_PATH)


class OrientationConfidenceTests(unittest.TestCase):
    def test_pose_frame_serialises_rotation_confidence_additively(self):
        frame = PoseFrame(
            timestamp=1.0,
            root_position=Vec3(0.0, 1.6, 2.0),
            head_rotation=Quaternion.from_yaw(0.3),
            head_rotation_confidence=0.42,
        )
        payload = frame.to_dict()
        self.assertEqual(payload["head_rotation_confidence"], 0.42)
        restored = PoseFrame.from_dict(payload)
        self.assertEqual(restored.head_rotation_confidence, 0.42)
        self.assertAlmostEqual(restored.head_rotation.angular_distance(frame.head_rotation), 0.0, places=6)
        # Without the additive field the old payload shape stays unchanged.
        legacy = frame.to_dict()
        legacy.pop("head_rotation_confidence")
        self.assertNotIn("head_rotation_confidence", PoseFrame.from_dict(legacy).to_dict())

    def test_rotation_confidence_lives_independently_from_position_confidence(self):
        tracker = PointTracker(max_prediction=0.25, confidence_half_life=0.1)
        tracker.push(
            PoseFrame(
                timestamp=0.0,
                joints={"head": Joint(Vec3(0.0, 1.6, 2.0), 1.0), "hand_left": Joint(Vec3(-0.4, 1.2, 1.8), 1.0)},
                head_rotation=Quaternion.from_yaw(0.5),
                head_rotation_confidence=0.4,
            )
        )
        observed = tracker.estimate(0.0)
        self.assertAlmostEqual(observed.head.position.confidence, 1.0)
        self.assertAlmostEqual(observed.head.rotation_confidence, 0.4)
        self.assertEqual(observed.head.rotation_state, "observed")
        predicted = tracker.estimate(0.1)
        self.assertAlmostEqual(predicted.head.position.confidence, 0.5, places=5)
        self.assertAlmostEqual(predicted.head.rotation_confidence, 0.2, places=5)
        self.assertEqual(predicted.head.rotation_state, "predicted")
        lost = tracker.estimate(0.3)
        self.assertEqual(lost.head.rotation_state, "lost")
        self.assertEqual(lost.head.rotation_confidence, 0.0)
        self.assertEqual(lost.head.position.state, "lost")


class GuiDetectorStateTests(unittest.TestCase):
    def test_gui_accepts_detector_and_model_parameters(self):
        from kinect_vr.gui import KinectGui, _PAGE

        gui = KinectGui(backend="cpu", detector="neural")
        self.assertEqual(gui.detector, "neural")
        self.assertIn("d.detected", _PAGE)
        self.assertIn("d.detector", _PAGE)
        gui_default = KinectGui()
        self.assertEqual(gui_default.detector, "auto")


if __name__ == "__main__":
    unittest.main()
