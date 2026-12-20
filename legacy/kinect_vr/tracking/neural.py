"""Compact depth-only neural detector for head position/orientation and hands.

The model is a small fully-convolutional CNN trained by the optional PyTorch
scripts in :mod:`kinect_vr.training`.  Runtime inference is implemented with
basic array operations only, so it runs on CPU with NumPy (the default and
preferred backend) or, when explicitly requested with ``backend="cuda"``, on
CuPy.  CUDA is never selected automatically: the project plan requires a
measured benefit before GPU inference becomes a default.

The detector tracks exactly three anchors (head, left hand, right hand) from
the metric depth image.  Shoulders, elbows, torso and legs are reconstructed
later by the mathematical body solver, not by this network.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from ..model import Joint, PoseFrame, Quaternion, Vec3
from ..neural_spec import (
    ANCHORS,
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    FEATURE_HEIGHT,
    FEATURE_WIDTH,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    MODEL_FORMAT,
)
from ..rotation import matrix_to_quaternion, rotation_6d_to_matrix
from .depth_pose import KinectDepthIntrinsics


MODEL_FILENAME = "neural_depth_pose_v1.npz"


def default_model_path() -> Path:
    """Location of the bundled trained weights (``<project>/models``)."""
    return Path(__file__).resolve().parents[2] / "models" / MODEL_FILENAME


def preprocess_depth(
    depth_mm: Any,
    input_width: int = INPUT_WIDTH,
    input_height: int = INPUT_HEIGHT,
    min_depth_m: float = DEPTH_MIN_M,
    max_depth_m: float = DEPTH_MAX_M,
) -> tuple[Any, float]:
    """Convert raw ``DEPTH_MM`` to the network input ``(2, H, W)`` float32.

    Channel 0 is depth normalised to ``[-1, 1]`` (zero where invalid), channel
    1 is the validity mask.  Resampling is nearest-neighbour on a regular
    grid so training (native 160x120 synthetic depth) and live Kinect input
    (640x480 decimated 4x) see the same geometry.  Returns ``(tensor,
    valid_fraction)``.
    """
    import numpy as np

    depth = np.asarray(depth_mm)
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError("DEPTH_MM must be a non-empty 2-D array")
    src_h, src_w = depth.shape
    if (src_h, src_w) != (input_height, input_width):
        ys = np.minimum(
            ((np.arange(input_height) + 0.5) * src_h / input_height).astype(np.int64),
            src_h - 1,
        )
        xs = np.minimum(
            ((np.arange(input_width) + 0.5) * src_w / input_width).astype(np.int64),
            src_w - 1,
        )
        depth = depth[np.ix_(ys, xs)]
    depth_m = depth.astype(np.float32) * 0.001
    valid = np.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    center = 0.5 * (min_depth_m + max_depth_m)
    half_range = 0.5 * (max_depth_m - min_depth_m)
    normalized = np.clip((depth_m - center) / half_range, -1.0, 1.0) * valid
    out = np.empty((2, input_height, input_width), dtype=np.float32)
    out[0] = normalized
    out[1] = valid
    valid_fraction = float(np.count_nonzero(valid)) / float(valid.size)
    return out, valid_fraction


@dataclass(frozen=True)
class NeuralAnchor:
    name: str
    position: Vec3
    confidence: float
    image_x: float
    image_y: float


@dataclass(frozen=True)
class NeuralResult:
    head: NeuralAnchor
    rotation: Quaternion | None
    rotation_confidence: float
    hands: dict[str, NeuralAnchor]


class NeuralDepthPoseDetector:
    """Run the compact depth-only CNN and return head/hand observations.

    Interface-compatible with :class:`DepthPoseDetector`: ``detect(depth_mm,
    timestamp)`` returns a :class:`PoseFrame` with ``head`` and detected hand
    joints, or ``None`` when no head is found.
    """

    name = "neural"

    def __init__(
        self,
        model_path: str | Path | None = None,
        intrinsics: KinectDepthIntrinsics | None = None,
        backend: str = "auto",
        detect_threshold: float = 0.35,
        rotation_min_confidence: float = 0.05,
        min_camera_depth_m: float = 0.30,
        max_camera_depth_m: float = 5.0,
        validate_model: bool = True,
    ) -> None:
        if backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("backend must be auto, cpu, or cuda")
        if not 0.0 <= detect_threshold < 1.0:
            raise ValueError("detect_threshold must be in [0, 1)")
        if not 0.0 <= rotation_min_confidence < 1.0:
            raise ValueError("rotation_min_confidence must be in [0, 1)")
        self.intrinsics = intrinsics or KinectDepthIntrinsics()
        self.detect_threshold = detect_threshold
        self.rotation_min_confidence = rotation_min_confidence
        self.min_camera_depth_m = min_camera_depth_m
        self.max_camera_depth_m = max_camera_depth_m
        self.requested_backend = backend
        self._xp: Any = None
        self.backend = "cpu"
        self._cupy = None
        if backend == "cuda":
            try:
                import cupy as cp

                if cp.cuda.runtime.getDeviceCount() > 0:
                    self._cupy = cp
                    self._xp = cp
                    self.backend = "cuda"
                    # Fail early on an unusable driver.
                    _ = cp.zeros(1, dtype=cp.float32)
                else:
                    raise RuntimeError("CuPy is installed but no CUDA GPU is available")
            except ImportError:
                raise RuntimeError("CUDA backend requested; install python-cupy") from None
            except Exception as exc:
                if isinstance(exc, RuntimeError) and str(exc).startswith("CuPy is installed"):
                    raise
                raise RuntimeError(f"CUDA backend unavailable: {exc}") from exc

        path = Path(model_path) if model_path is not None else default_model_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"neural detector weights not found: {path} (run python3 -m kinect_vr.training.train)"
            )
        self.model_path = str(path)
        self._load_weights(path, validate=validate_model)

        if self._xp is None:
            import numpy as xp

            self._xp = xp
        else:
            # Move weights once; the hot loop only passes the small input.
            for key, value in list(self._weights.items()):
                self._weights[key] = self._cupy.asarray(value, dtype=self._cupy.float32)

    # ------------------------------------------------------------------ load
    def _load_weights(self, path: Path, validate: bool) -> None:
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            required = {"format", "input_width", "input_height", "depth_min_m", "depth_max_m"}
            if not required.issubset(files):
                raise ValueError(f"invalid neural weights file: {path}")
            fmt = int(data["format"])
            if fmt != MODEL_FORMAT:
                raise ValueError(f"unsupported neural model format {fmt}")
            self.input_width = int(data["input_width"])
            self.input_height = int(data["input_height"])
            self.feature_width = int(data["feature_width"]) if "feature_width" in files else self.input_width // 4
            self.feature_height = int(data["feature_height"]) if "feature_height" in files else self.input_height // 4
            self.depth_min_m = float(data["depth_min_m"])
            self.depth_max_m = float(data["depth_max_m"])
            self.model_name = str(data["model_name"]) if "model_name" in files else "neural-depth-pose"
            weights: dict[str, Any] = {}
            for key in files:
                if "." in key:
                    weights[key] = np.array(data[key], dtype=np.float32)
        if (self.feature_width * 4, self.feature_height * 4) != (self.input_width, self.input_height):
            raise ValueError("model feature grid does not match the 4x stride layout")
        for layer in ("enc0", "enc1", "enc2", "enc3", "enc4", "up", "fuse1", "fuse2"):
            if f"{layer}.w" not in weights or f"{layer}.b" not in weights:
                raise ValueError(f"model is missing layer {layer}")
        for head in ("heat", "offset", "depth"):
            if f"{head}.w" not in weights or f"{head}.b" not in weights:
                raise ValueError(f"model is missing head {head}")
        for name in ("fc1.w", "fc1.b", "fc2.w", "fc2.b"):
            if name not in weights:
                raise ValueError("model is missing the orientation head")
        if validate:
            self._validate_shapes(weights)
        self._weights = weights

    def _validate_shapes(self, w: dict[str, Any]) -> None:
        # Local imports avoid a hard NumPy requirement simply to inspect shapes.
        import numpy as np

        def expect(name: str, shape: tuple[int, ...]) -> None:
            actual = tuple(w[name].shape)
            if actual != shape:
                raise ValueError(f"unexpected shape for {name}: {actual}, expected {shape}")

        c0, c1, c2, c3, c4 = (int(np.shape(w[f"enc{i}.w"])[0]) for i in range(5))
        cu = int(np.shape(w["up.w"])[0])
        cf1 = int(np.shape(w["fuse1.w"])[0])
        cf2 = int(np.shape(w["fuse2.w"])[0])
        expect("enc0.w", (c0, 2, 3, 3))
        expect("enc1.w", (c1, c0, 3, 3))
        expect("enc2.w", (c2, c1, 3, 3))
        expect("enc3.w", (c3, c2, 3, 3))
        expect("enc4.w", (c4, c3, 3, 3))
        expect("up.w", (cu, c4, 3, 3))
        expect("fuse1.w", (cf1, cu + c2, 1, 1))
        expect("fuse2.w", (cf2, cf1, 3, 3))
        expect("heat.w", (len(ANCHORS), cf2, 1, 1))
        expect("offset.w", (2 * len(ANCHORS), cf2, 1, 1))
        expect("depth.w", (len(ANCHORS), cf2, 1, 1))
        expect("fc1.w", (int(np.shape(w["fc1.w"])[0]), cf2))
        hidden = int(np.shape(w["fc1.w"])[0])
        expect("fc2.w", (7, hidden))

    # ------------------------------------------------------------- geometry
    def intrinsics_for(self, width: int, height: int) -> KinectDepthIntrinsics:
        """Scale the default medium-mode calibration to an image size.

        Mirrors :meth:`DepthPoseDetector.intrinsics_for` so the GUI can
        project output joints onto a raw depth frame for either detector.
        """
        scale_x, scale_y = width / 640.0, height / 488.0
        return KinectDepthIntrinsics(
            fx=self.intrinsics.fx * scale_x,
            fy=self.intrinsics.fy * scale_y,
            cx=self.intrinsics.cx * scale_x,
            cy=self.intrinsics.cy * scale_y,
        )

    def _network_intrinsics(self) -> KinectDepthIntrinsics:
        sx = self.input_width / 640.0
        sy = self.input_height / 488.0
        return KinectDepthIntrinsics(
            fx=self.intrinsics.fx * sx,
            fy=self.intrinsics.fy * sy,
            cx=self.intrinsics.cx * sx,
            cy=self.intrinsics.cy * sy,
        )

    # -------------------------------------------------------------- forward
    def _conv(self, x: Any, name: str, stride: int = 1, pad: int = 1) -> Any:
        xp = self._xp
        w = self._weights[name + ".w"]
        b = self._weights[name + ".b"]
        cout, cin, kh, kw = w.shape
        _, height, width = x.shape
        if pad:
            x = xp.pad(x, ((0, 0), (pad, pad), (pad, pad)))
        hout = (height + 2 * pad - kh) // stride + 1
        wout = (width + 2 * pad - kw) // stride + 1
        if kh == 1 and kw == 1:
            out = xp.tensordot(w[:, :, 0, 0], x, axes=([1], [0]))
            return out + b[:, None, None]
        cols = xp.stack(
            [
                x[:, ky : ky + (hout - 1) * stride + 1 : stride,
                  kx : kx + (wout - 1) * stride + 1 : stride]
                for ky in range(kh)
                for kx in range(kw)
            ],
            axis=1,
        )
        cols = cols.reshape(cin * kh * kw, hout * wout)
        out = w.reshape(cout, cin * kh * kw) @ cols
        return out.reshape(cout, hout, wout) + b[:, None, None]

    def _point_map(self, features: Any, name: str) -> Any:
        xp = self._xp
        w = self._weights[name + ".w"]
        b = self._weights[name + ".b"]
        out = xp.tensordot(w[:, :, 0, 0], features, axes=([1], [0]))
        return out + b[:, None, None]

    def _features(self, x: Any) -> Any:
        xp = self._xp
        relu = lambda tensor: xp.maximum(tensor, 0.0)
        h0 = relu(self._conv(x, "enc0", stride=2))
        h1 = relu(self._conv(h0, "enc1", stride=2))
        h2 = relu(self._conv(h1, "enc2", stride=1))
        h3 = relu(self._conv(h2, "enc3", stride=2))
        h4 = relu(self._conv(h3, "enc4", stride=1))
        up = xp.repeat(xp.repeat(h4, 2, axis=1), 2, axis=2)
        up = relu(self._conv(up, "up", stride=1))
        fused = xp.concatenate((up, h2), axis=0)
        fused = relu(self._conv(fused, "fuse1", stride=1, pad=0))
        return relu(self._conv(fused, "fuse2", stride=1, pad=1))

    @staticmethod
    def _scalar(value: Any) -> float:
        # NumPy scalars and 0-d arrays convert directly; CuPy scalars expose
        # ``item`` as well, and one tiny readback is paid per anchor.
        return float(value.item() if hasattr(value, "item") else value)

    def _bilinear_scalar(self, plane: Any, gx: float, gy: float) -> float:
        xp = self._xp
        fh, fw = int(plane.shape[0]), int(plane.shape[1])
        x = min(max(gx, 0.0), fw - 1.0)
        y = min(max(gy, 0.0), fh - 1.0)
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        x1, y1 = min(x0 + 1, fw - 1), min(y0 + 1, fh - 1)
        wx, wy = x - x0, y - y0
        top = plane[y0, x0] * (1.0 - wx) + plane[y0, x1] * wx
        bottom = plane[y1, x0] * (1.0 - wx) + plane[y1, x1] * wx
        return self._scalar(top * (1.0 - wy) + bottom * wy)

    def _bilinear_vector(self, volume: Any, gx: float, gy: float) -> Any:
        import numpy as np

        xp = self._xp
        channels, fh, fw = int(volume.shape[0]), int(volume.shape[1]), int(volume.shape[2])
        x = min(max(gx, 0.0), fw - 1.0)
        y = min(max(gy, 0.0), fh - 1.0)
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        x1, y1 = min(x0 + 1, fw - 1), min(y0 + 1, fh - 1)
        wx, wy = x - x0, y - y0
        sampled = (
            volume[:, y0, x0] * ((1.0 - wx) * (1.0 - wy))
            + volume[:, y0, x1] * (wx * (1.0 - wy))
            + volume[:, y1, x0] * ((1.0 - wx) * wy)
            + volume[:, y1, x1] * (wx * wy)
        )
        if self.backend == "cuda" and self._cupy is not None:
            sampled = self._cupy.asnumpy(sampled)
        return np.asarray(sampled, dtype=np.float32)

    def _orientation(
        self, features: Any, gx: float, gy: float
    ) -> tuple[Quaternion | None, float]:
        import numpy as np

        vector = self._bilinear_vector(features, gx - 0.5, gy - 0.5)
        w1 = self._weights["fc1.w"]
        b1 = self._weights["fc1.b"]
        w2 = self._weights["fc2.w"]
        b2 = self._weights["fc2.b"]
        if self.backend == "cuda" and self._cupy is not None:
            w1, b1 = self._cupy.asnumpy(w1), self._cupy.asnumpy(b1)
            w2, b2 = self._cupy.asnumpy(w2), self._cupy.asnumpy(b2)
        hidden = np.maximum(vector @ w1.T + b1, 0.0)
        output = hidden @ w2.T + b2
        rotation_confidence = float(1.0 / (1.0 + math.exp(-float(output[6]))))
        if rotation_confidence < self.rotation_min_confidence:
            return None, rotation_confidence
        matrix = rotation_6d_to_matrix(output[:6])
        x, y, z, w = matrix_to_quaternion(matrix)
        return Quaternion(x, y, z, w), rotation_confidence

    def infer(self, depth_mm: Any) -> NeuralResult | None:
        """Run detection on one depth frame without constructing a PoseFrame."""
        x, valid_fraction = preprocess_depth(
            depth_mm,
            self.input_width,
            self.input_height,
            self.depth_min_m,
            self.depth_max_m,
        )
        if valid_fraction < 0.01:
            return None
        xp = self._xp
        tensor = xp.asarray(x) if self.backend == "cuda" else x
        features = self._features(tensor)
        heat = 1.0 / (1.0 + xp.exp(-self._point_map(features, "heat")))
        offsets = 0.5 * xp.tanh(self._point_map(features, "offset"))
        depth_span = self.depth_max_m - self.depth_min_m
        depth_map = self.depth_min_m + depth_span * (
            1.0 / (1.0 + xp.exp(-self._point_map(features, "depth")))
        )
        fh, fw = self.feature_height, self.feature_width
        scale_x = self.input_width / float(fw)
        scale_y = self.input_height / float(fh)
        intr = self._network_intrinsics()

        anchors: dict[str, NeuralAnchor] = {}
        for index, name in enumerate(ANCHORS):
            heat_plane = heat[index]
            flat = xp.argmax(heat_plane)
            idx = int(flat)
            cy, cx = divmod(idx, fw)
            probability = self._scalar(heat_plane[cy, cx])
            dx = self._scalar(offsets[2 * index, cy, cx])
            dy = self._scalar(offsets[2 * index + 1, cy, cx])
            gx = cx + 0.5 + dx
            gy = cy + 0.5 + dy
            u = gx * scale_x
            v = gy * scale_y
            z = self._bilinear_scalar(depth_map[index], gx - 0.5, gy - 0.5)
            min_z = max(self.depth_min_m, self.min_camera_depth_m)
            max_z = min(self.depth_max_m, self.max_camera_depth_m)
            z = min(max(z, min_z), max_z)
            position = Vec3(
                (u - intr.cx) * z / intr.fx,
                (intr.cy - v) * z / intr.fy,
                z,
            )
            anchors[name] = NeuralAnchor(
                name=name,
                position=position,
                confidence=max(0.0, min(1.0, probability)),
                image_x=u,
                image_y=v,
            )

        head = anchors["head"]
        if not math.isfinite(head.confidence) or head.confidence < self.detect_threshold:
            return None
        # Orientation is sampled at the predicted head cell; the feature grid
        # coordinate is index-space, i.e. centre-based (gx - 0.5).
        rotation, rotation_confidence = self._orientation(
            features, head.image_x / scale_x, head.image_y / scale_y
        )
        hands = {
            name: anchor
            for name, anchor in anchors.items()
            if name != "head" and anchor.confidence >= self.detect_threshold
        }
        return NeuralResult(
            head=head,
            rotation=rotation,
            rotation_confidence=rotation_confidence,
            hands=hands,
        )

    # -------------------------------------------------------------- runtime
    def detect(self, data: Any, timestamp: float) -> PoseFrame | None:
        """Return a normalized observation, or ``None`` when no head is found."""
        result = self.infer(data)
        if result is None:
            return None
        joints: dict[str, Joint] = {
            "head": Joint(result.head.position, result.head.confidence, "tracked"),
        }
        for name, anchor in result.hands.items():
            joints[name] = Joint(anchor.position, anchor.confidence, "tracked")
        return PoseFrame(
            timestamp=timestamp,
            root_position=result.head.position,
            joints=joints,
            confidence=result.head.confidence,
            head_rotation=result.rotation,
            head_rotation_confidence=(
                result.rotation_confidence if result.rotation is not None else None
            ),
        )
