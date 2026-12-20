"""Lightweight head/hand detector operating on Kinect DEPTH_MM only.

This is deliberately a conservative geometric baseline. It does not claim to
be a Kinect skeleton SDK: it estimates a central head blob and side hand blobs
from a stationary-camera depth image, then leaves missing hands out of the
PoseFrame so HandVisibilityTracker can predict them safely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..model import Joint, PoseFrame, Vec3


@dataclass(frozen=True)
class KinectDepthIntrinsics:
    """Approximate Kinect v1 depth-camera intrinsics, configurable by calibration."""

    fx: float = 594.214342
    fy: float = 591.040536
    cx: float = 339.307809
    cy: float = 242.739137


@dataclass(frozen=True)
class Detection:
    point: Vec3
    confidence: float
    pixels: int
    image_x: float
    image_y: float


class DepthPoseDetector:
    """Find a head and two hands from a metric Kinect depth image.

    Coordinate convention: x points to the camera's right, y points up, z
    points away from the camera. The input is a numpy-like uint16 array in
    millimetres, as returned by ``freenect.DEPTH_MM``.
    """

    name = "geometric"

    def __init__(
        self,
        intrinsics: KinectDepthIntrinsics | None = None,
        min_depth_m: float = 0.35,
        max_depth_m: float = 5.0,
        foreground_margin_m: float = 0.08,
        backend: str = "auto",
        max_person_jump_m: float = 0.9,
        processing_stride: int = 4,
    ) -> None:
        if min_depth_m <= 0 or max_depth_m <= min_depth_m or foreground_margin_m < 0:
            raise ValueError("invalid depth detector range")
        self.intrinsics = intrinsics or KinectDepthIntrinsics()
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.foreground_margin_m = foreground_margin_m
        if max_person_jump_m <= 0:
            raise ValueError("max_person_jump_m must be positive")
        self.max_person_jump_m = max_person_jump_m
        if processing_stride < 1:
            raise ValueError("processing_stride must be at least 1")
        self.processing_stride = processing_stride
        if backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("backend must be auto, cpu, or cuda")
        self.requested_backend = backend
        self._xp = None
        self.backend = "cpu"
        self._last_accepted_head: Vec3 | None = None
        if backend == "cuda":
            try:
                import cupy as cp

                if cp.cuda.runtime.getDeviceCount() > 0:
                    self._xp = cp
                    self.backend = "cuda"
                else:
                    raise RuntimeError("CuPy is installed but no CUDA GPU is available")
            except ImportError:
                raise RuntimeError("CUDA backend requested; install python-cupy") from None
            except Exception as exc:
                if isinstance(exc, RuntimeError) and str(exc).startswith("CuPy is installed"):
                    raise
                raise RuntimeError(f"CUDA backend unavailable: {exc}") from exc

    def _point(self, x: Any, y: Any, depth_m: Any, intrinsics: KinectDepthIntrinsics | None = None) -> Vec3:
        # Median coordinates are passed in by the detector, so float conversion
        # is enough and avoids requiring a specific numpy scalar type.
        z = float(depth_m)
        intr = intrinsics or self.intrinsics
        return Vec3(
            (float(x) - intr.cx) * z / intr.fx,
            (intr.cy - float(y)) * z / intr.fy,
            z,
        )

    def intrinsics_for(self, width: int, height: int) -> KinectDepthIntrinsics:
        """Scale the default medium-mode calibration to an input image size."""
        scale_x, scale_y = width / 640.0, height / 488.0
        return KinectDepthIntrinsics(
            fx=self.intrinsics.fx * scale_x,
            fy=self.intrinsics.fy * scale_y,
            cx=self.intrinsics.cx * scale_x,
            cy=self.intrinsics.cy * scale_y,
        )

    def _median_point(self, mask: Any, depth_m: Any, intrinsics: KinectDepthIntrinsics) -> Detection | None:
        xp = self._xp
        if xp is None:
            import numpy as xp

        ys, xs = xp.nonzero(mask)
        if len(xs) < 8:
            return None
        z = depth_m[ys, xs]
        valid = xp.isfinite(z) & (z > 0)
        if int(valid.sum()) < 8:
            return None
        xs, ys, z = xs[valid], ys[valid], z[valid]
        return Detection(
            Vec3(
                (float(xp.median(xs)) - intrinsics.cx) * float(xp.median(z)) / intrinsics.fx,
                (intrinsics.cy - float(xp.median(ys))) * float(xp.median(z)) / intrinsics.fy,
                float(xp.median(z)),
            ),
            min(1.0, float(xs.size) / 250.0),
            int(len(xs)),
            float(xp.median(xs)),
            float(xp.median(ys)),
        )

    def _side_hand(
        self,
        depth_m: Any,
        valid: Any,
        torso_depth: float,
        head_y: float,
        side: str,
        intrinsics: KinectDepthIntrinsics,
    ) -> Detection | None:
        xp = self._xp
        if xp is None:
            import numpy as xp

        height, width = depth_m.shape
        yy, xx = xp.indices(depth_m.shape)
        if side == "left":
            side_region = xx < width * 0.49
        else:
            side_region = xx > width * 0.51
        vertical_region = (yy > head_y + height * 0.04) & (yy < height * 0.86)
        # Hands held in front of the torso are nearer to Kinect than the torso.
        # A ceiling prevents a random very-near object from being accepted as a
        # hand; the detector is intended for a single person in a clear area.
        candidate = valid & side_region & vertical_region
        candidate &= depth_m < torso_depth - self.foreground_margin_m
        candidate &= depth_m > max(self.min_depth_m, torso_depth - 1.0)
        if int(candidate.sum()) < 8:
            # When the arm is beside the torso rather than in front, use the
            # outer silhouette of the person's depth band as a fallback.
            candidate = valid & side_region & vertical_region
            candidate &= xp.abs(depth_m - torso_depth) < 0.45
            if int(candidate.sum()) < 8:
                return None

        # A held object (keyboard/phone/controller) can form a much larger
        # foreground blob than the hand. Use the distal, lateral end of each
        # side's candidate region, then estimate only a compact neighborhood
        # around that endpoint instead of averaging the whole object/arm.
        candidate_x = xx[candidate]
        if candidate_x.size < 8:
            return None
        endpoint_x = float(xp.percentile(candidate_x, 5 if side == "left" else 95))
        endpoint_band = max(6.0, width * 0.075)
        if side == "left":
            local = candidate & (xx <= endpoint_x + endpoint_band)
        else:
            local = candidate & (xx >= endpoint_x - endpoint_band)
        if int(local.sum()) < 8:
            return None

        # Prefer a compact depth slice at the distal endpoint. This reduces
        # keyboard/forearm influence while retaining the hand surface when it
        # touches an object. A very broad selected region is low-confidence.
        local_depth = depth_m[local]
        near_cutoff = float(xp.percentile(local_depth, 35))
        near = local & (depth_m <= near_cutoff + 0.035)
        result = self._median_point(near, depth_m, intrinsics)
        if result is None:
            return None
        area_fraction = int(near.sum()) / max(1, int(candidate.sum()))
        # Large objects may still share the hand's endpoint band; preserve the
        # candidate but lower confidence instead of inventing a precise point.
        confidence = result.confidence * (0.65 if area_fraction > 0.55 else 1.0)
        return Detection(result.point, confidence, result.pixels, result.image_x, result.image_y)

    def detect(self, data: Any, timestamp: float) -> PoseFrame | None:
        """Return a normalized observation or None when no person is plausible."""
        xp = self._xp
        if xp is None:
            import numpy as xp

        input_depth_mm = xp.asarray(data)
        if input_depth_mm.ndim != 2 or input_depth_mm.size == 0:
            raise ValueError("DEPTH_MM must be a non-empty 2-D array")
        source_height, source_width = input_depth_mm.shape
        stride = self.processing_stride
        # The detector uses robust regions/statistics rather than pixel-level
        # segmentation. Decimating the working image greatly reduces CPU/GPU
        # overhead while calibration keeps the resulting 3-D points metric.
        depth_mm = input_depth_mm[::stride, ::stride] if stride > 1 else input_depth_mm
        depth_m = depth_mm.astype(xp.float32, copy=False) / 1000.0
        height, width = depth_m.shape
        # Stored calibration is for 640x488 medium mode. Scale it directly to
        # the decimated working grid, including the low-resolution sensor mode.
        intrinsics = self.intrinsics_for(source_width, source_height)
        intrinsics = KinectDepthIntrinsics(
            fx=intrinsics.fx * width / source_width,
            fy=intrinsics.fy * height / source_height,
            cx=intrinsics.cx * width / source_width,
            cy=intrinsics.cy * height / source_height,
        )
        valid = (depth_m >= self.min_depth_m) & (depth_m <= self.max_depth_m)

        # The central lower image is the most stable torso estimate for a
        # stationary Kinect. Percentiles tolerate holes in the depth map.
        yy, xx = xp.indices(depth_m.shape)
        torso_roi = valid & (xx > width * 0.34) & (xx < width * 0.66)
        torso_roi &= (yy > height * 0.42) & (yy < height * 0.80)
        torso_values = depth_m[torso_roi]
        if torso_values.size < 20:
            return None
        torso_depth = float(xp.median(torso_values))

        body_band = valid & (depth_m > torso_depth - 0.65) & (depth_m < torso_depth + 0.25)
        head_region = body_band & (xx > width * 0.28) & (xx < width * 0.72)
        head_region &= (yy > height * 0.08) & (yy < height * 0.50)
        # Select the nearer, denser central part of the upper body, avoiding a
        # wall behind the subject.
        if int(head_region.sum()) >= 8:
            head_cutoff = float(xp.percentile(depth_m[head_region], 45))
            head_region &= depth_m <= head_cutoff + 0.04
        head = self._median_point(head_region, depth_m, intrinsics)
        if head is None:
            return None

        joints: dict[str, Joint] = {"head": Joint(head.point, head.confidence)}

        # Approximate shoulder anchors in the same camera coordinate system.
        # They stabilize hand-local coordinates without pretending to be
        # independently observed skeleton joints.
        shoulder_y = max(0.0, min(height - 1.0, height * 0.48))
        shoulder_z = torso_depth
        left_shoulder = self._point(width * 0.39, shoulder_y, shoulder_z, intrinsics)
        right_shoulder = self._point(width * 0.61, shoulder_y, shoulder_z, intrinsics)
        joints["shoulder_left"] = Joint(left_shoulder, 0.45, "estimated")
        joints["shoulder_right"] = Joint(right_shoulder, 0.45, "estimated")

        head_y = float(xp.median(xp.nonzero(head_region)[0]))
        left = self._side_hand(depth_m, valid, torso_depth, head_y, "left", intrinsics)
        right = self._side_hand(depth_m, valid, torso_depth, head_y, "right", intrinsics)
        if left is not None:
            joints["hand_left"] = Joint(left.point, left.confidence)
        if right is not None:
            joints["hand_right"] = Joint(right.point, right.confidence)

        # Pose root is the observed head; rotation is intentionally identity
        # until a multi-point head orientation estimator is added.
        # A stationary Kinect cannot see a person's head teleport several
        # metres between adjacent observations. Reject background/dead-zone
        # substitutions instead of injecting them into velocity prediction.
        if self._last_accepted_head is not None:
            if (head.point - self._last_accepted_head).length() > self.max_person_jump_m:
                return None
        self._last_accepted_head = head.point
        return PoseFrame(timestamp=timestamp, root_position=head.point, joints=joints, confidence=head.confidence)
