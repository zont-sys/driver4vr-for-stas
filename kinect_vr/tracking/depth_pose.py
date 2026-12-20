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




@dataclass(frozen=True)
class _BlobComponent:
    """An 8-connected component in a thresholded depth image."""

    xs: Any
    ys: Any
    area: int
    center_x: float
    center_y: float
    bounds: tuple[int, int, int, int]


def _connected_components(mask: Any) -> list[_BlobComponent]:
    """Label 8-connected regions with scanline runs and union-find."""
    import numpy as np

    binary = np.asarray(mask, dtype=np.bool_)
    if binary.ndim != 2 or not binary.size:
        return []

    parent = [0]
    rank = [0]
    runs: list[tuple[int, int, int, int]] = []
    previous: list[tuple[int, int, int]] = []

    def find(label: int) -> int:
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    def union(first: int, second: int) -> None:
        a, b = find(first), find(second)
        if a == b:
            return
        if rank[a] < rank[b]:
            a, b = b, a
        parent[b] = a
        if rank[a] == rank[b]:
            rank[a] += 1

    for y, row in enumerate(binary):
        edges = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), (1, 1))))
        current: list[tuple[int, int, int]] = []
        prev_index = 0
        for raw_x0, raw_x1 in zip(edges[::2], edges[1::2]):
            x0, x1 = int(raw_x0), int(raw_x1)
            label = len(parent)
            parent.append(label)
            rank.append(0)
            while prev_index < len(previous) and previous[prev_index][1] < x0:
                prev_index += 1
            scan = prev_index
            while scan < len(previous) and previous[scan][0] <= x1:
                px0, px1, previous_label = previous[scan]
                if px1 >= x0:
                    union(label, previous_label)
                scan += 1
            current.append((x0, x1, label))
            runs.append((y, x0, x1, label))
        previous = current

    grouped: dict[int, dict[str, Any]] = {}
    for y, x0, x1, label in runs:
        root = find(label)
        group = grouped.get(root)
        if group is None:
            group = {
                "area": 0, "min_x": x0, "max_x": x1 - 1,
                "min_y": y, "max_y": y, "xs": [], "ys": [],
            }
            grouped[root] = group
        n = x1 - x0
        group["area"] += n
        group["min_x"] = min(group["min_x"], x0)
        group["max_x"] = max(group["max_x"], x1 - 1)
        group["min_y"] = min(group["min_y"], y)
        group["max_y"] = max(group["max_y"], y)
        group["xs"].append(np.arange(x0, x1, dtype=np.int32))
        group["ys"].append(np.full(n, y, dtype=np.int32))

    result: list[_BlobComponent] = []
    for group in grouped.values():
        xs, ys = np.concatenate(group["xs"]), np.concatenate(group["ys"])
        result.append(_BlobComponent(
            xs, ys, int(group["area"]), float(xs.mean()), float(ys.mean()),
            (int(group["min_x"]), int(group["min_y"]),
             int(group["max_x"]), int(group["max_y"])),
        ))
    return result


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
        self._last_hand_pixels: dict[str, tuple[float, float, float]] = {}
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

    def _side_hand_blob(
        self,
        depth_m: Any,
        valid: Any,
        torso_depth: float,
        head_y: float,
        side: str,
        intrinsics: KinectDepthIntrinsics,
        timestamp: float,
    ) -> Detection | None:
        """Detect one hand from depth blobs and associate it with the last frame."""
        import math
        import numpy as np

        height, width = depth_m.shape
        yy, xx = np.indices(depth_m.shape)
        if side == "left":
            side_region, lateral_limit = xx < width * 0.49, width * 0.40
        else:
            side_region, lateral_limit = xx > width * 0.51, width * 0.60
        vertical = (yy > head_y + height * 0.04) & (yy < height * 0.86)

        near_far = valid & side_region & vertical
        near_far &= depth_m < torso_depth - self.foreground_margin_m
        near_far &= depth_m > max(self.min_depth_m, torso_depth - 1.0)
        silhouette = valid & side_region & vertical
        silhouette &= np.abs(depth_m - torso_depth) < 0.45

        min_area = max(6, int(round(96.0 / (self.processing_stride ** 2))))
        max_area = max(min_area + 1, int(depth_m.size * 0.08))
        previous = self._last_hand_pixels.get(side)

        for mask, fallback_penalty in ((near_far, 1.0), (silhouette, 0.78)):
            candidates = []
            for blob in _connected_components(mask):
                if not min_area <= blob.area <= max_area:
                    continue
                x, y = blob.center_x, blob.center_y
                if (side == "left" and x >= lateral_limit) or (
                    side == "right" and x <= lateral_limit
                ):
                    continue
                x0, y0, x1, y1 = blob.bounds
                box_area = max(1, (x1 - x0 + 1) * (y1 - y0 + 1))
                compactness = min(1.0, blob.area / float(box_area))
                median_depth = float(np.median(depth_m[blob.ys, blob.xs]))
                if not math.isfinite(median_depth):
                    continue

                lateral = abs(x - width * 0.5) / max(1.0, width * 0.5)
                depth_score = min(1.0, max(0.0, torso_depth - median_depth) / 0.5)
                score = 1.10 * lateral + 0.30 * compactness + 0.25 * depth_score
                score -= 0.35 * max(0.0, y / max(1.0, height) - 0.78)
                if previous is not None:
                    old_x, old_y, old_time = previous
                    age = timestamp - old_time
                    if 0.0 <= age <= 0.6:
                        distance = math.hypot(
                            (x - old_x) / max(1.0, width),
                            (y - old_y) / max(1.0, height),
                        )
                        score -= min(distance, 1.0) * 3.0
                candidates.append((score, blob, compactness, fallback_penalty))

            if not candidates:
                continue
            _, blob, compactness, fallback_penalty = max(candidates, key=lambda item: item[0])
            xs, ys = blob.xs, blob.ys
            x0, y0, x1, y1 = blob.bounds
            if (x1 - x0 + 1) > (y1 - y0 + 1) * 1.7:
                edge_width = max(2, int(round((x1 - x0 + 1) * 0.25)))
                edge_mask = xs <= x0 + edge_width - 1 if side == "left" else xs >= x1 - edge_width + 1
                if int(np.count_nonzero(edge_mask)) >= min_area:
                    xs, ys = xs[edge_mask], ys[edge_mask]

            image_x, image_y = float(np.median(xs)), float(np.median(ys))
            z = float(np.median(depth_m[ys, xs]))
            if not math.isfinite(z) or z <= 0:
                return None
            confidence = min(1.0, blob.area / float(min_area * 4))
            confidence *= 0.65 + 0.35 * min(1.0, compactness / 0.5)
            confidence *= fallback_penalty
            point = Vec3(
                (image_x - intrinsics.cx) * z / intrinsics.fx,
                (intrinsics.cy - image_y) * z / intrinsics.fy,
                z,
            )
            return Detection(point, max(0.0, min(1.0, confidence)),
                             blob.area, image_x, image_y)
        return None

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
        if self._xp is None:
            left = self._side_hand_blob(depth_m, valid, torso_depth, head_y, "left", intrinsics, timestamp)
            right = self._side_hand_blob(depth_m, valid, torso_depth, head_y, "right", intrinsics, timestamp)
        else:
            left = self._side_hand(depth_m, valid, torso_depth, head_y, "left", intrinsics)
            right = self._side_hand(depth_m, valid, torso_depth, head_y, "right", intrinsics)
        if left is not None:
            joints["hand_left"] = Joint(left.point, left.confidence)
            self._last_hand_pixels["left"] = (left.image_x, left.image_y, timestamp)
        if right is not None:
            joints["hand_right"] = Joint(right.point, right.confidence)
            self._last_hand_pixels["right"] = (right.image_x, right.image_y, timestamp)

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
