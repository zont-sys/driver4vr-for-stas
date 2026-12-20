"""Procedural depth-only dataset: articulated person, Kinect-like artifacts.

The renderer produces exactly the modality required by the project plan:
metric depth in millimetres plus labels for the three anchors tracked by the
neural detector (head with orientation, left hand, right hand).  No RGB is
generated or used.

Coordinates follow the runtime contract: x right, y up, z away from camera
(towards the person); an identity head rotation faces the camera (local -Z).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from ..model import Quaternion, Vec3
from ..reconstruction.arm_ik import solve_two_bone_ik
from ..reconstruction.calibration import BodyCalibration
from ..tracking.depth_pose import KinectDepthIntrinsics


# Canonical working grid: 640x480 Kinect medium depth decimated 4x.
WIDTH = 160
HEIGHT = 120
BASE_INTRINSICS = KinectDepthIntrinsics()


def working_intrinsics() -> KinectDepthIntrinsics:
    sx = WIDTH / 640.0
    sy = HEIGHT / 488.0
    return KinectDepthIntrinsics(
        fx=BASE_INTRINSICS.fx * sx,
        fy=BASE_INTRINSICS.fy * sy,
        cx=BASE_INTRINSICS.cx * sx,
        cy=BASE_INTRINSICS.cy * sy,
    )


INTRINSICS = working_intrinsics()
_U, _V = np.meshgrid(
    np.arange(WIDTH, dtype=np.float32),
    np.arange(HEIGHT, dtype=np.float32),
)
_RAY_X = (_U - INTRINSICS.cx) / INTRINSICS.fx
_RAY_Y = -(_V - INTRINSICS.cy) / INTRINSICS.fy


@dataclass(frozen=True)
class SyntheticFrame:
    depth_mm: np.ndarray  # uint16, (HEIGHT, WIDTH)
    head_xyz: np.ndarray  # float32, (3,)
    head_rotation: np.ndarray  # float32 3x3 rotation matrix
    hand_left_xyz: np.ndarray
    hand_right_xyz: np.ndarray
    visible: np.ndarray  # bool (3,): head, left, right
    rotation_confidence: float


def _draw_sphere(zbuf: np.ndarray, center: np.ndarray, radius: float) -> None:
    """Rasterize a sphere into a z-buffer using exact ray intersections."""
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    if cz - radius <= 0.15 or cz - radius > 6.0:
        return
    intr = INTRINSICS
    u0 = intr.cx + intr.fx * cx / cz
    v0 = intr.cy - intr.fy * cy / cz
    rpix = max(intr.fx, intr.fy) * radius / max(0.2, cz - radius) * 1.35 + 2.0
    x0 = max(0, int(math.floor(u0 - rpix)))
    x1 = min(WIDTH, int(math.ceil(u0 + rpix)) + 1)
    y0 = max(0, int(math.floor(v0 - rpix)))
    y1 = min(HEIGHT, int(math.ceil(v0 + rpix)) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    dx = _RAY_X[y0:y1, x0:x1]
    dy = _RAY_Y[y0:y1, x0:x1]
    a = dx * dx + dy * dy + 1.0
    b = -2.0 * (dx * cx + dy * cy + cz)
    c = cx * cx + cy * cy + cz * cz - radius * radius
    disc = b * b - 4.0 * a * c
    hit = disc > 0.0
    if not hit.any():
        return
    root = np.sqrt(np.where(hit, disc, 0.0))
    z = (-b - root) / (2.0 * a)
    valid = hit & (z > 0.2) & (z < 6.0)
    region = zbuf[y0:y1, x0:x1]
    np.minimum(region, np.where(valid, z, region), out=region)


def _sphere_hit_depth(center: Vec3, radius: float, u: int, v: int) -> float | None:
    """Front-surface depth of one sphere at a particular pixel, if it hits."""
    dx = (u - INTRINSICS.cx) / INTRINSICS.fx
    dy = -(v - INTRINSICS.cy) / INTRINSICS.fy
    a = dx * dx + dy * dy + 1.0
    b = -2.0 * (dx * center.x + dy * center.y + center.z)
    c = center.length() ** 2 - radius * radius
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        return None
    return (-b - math.sqrt(disc)) / (2.0 * a)


def _visible_anchor(
    zbuf: np.ndarray, center: np.ndarray, radius: float, margin: int = 2
) -> bool:
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    if cz <= 0.3:
        return False
    u = int(round(INTRINSICS.cx + INTRINSICS.fx * cx / cz))
    v = int(round(INTRINSICS.cy - INTRINSICS.fy * cy / cz))
    if not (margin <= u < WIDTH - margin and margin <= v < HEIGHT - margin):
        return False
    expected = _sphere_hit_depth(Vec3(cx, cy, cz), radius, u, v)
    if expected is None:
        return False
    observed = float(zbuf[v, u])
    # The anchor wins at its projected center unless another surface is in
    # front of it (occlusion) or the sphere itself misses the ray.
    return abs(observed - expected) < 0.035


def _rotation_matrix(quaternion: Quaternion) -> np.ndarray:
    x, y, z, w = quaternion.x, quaternion.y, quaternion.z, quaternion.w
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _arm_chain(
    shoulder: np.ndarray,
    target: np.ndarray,
    calibration: BodyCalibration,
    side_sign: float,
    right: np.ndarray,
    forward: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return elbow and clamped hand target using the project's IK module."""
    pole = (right * (-0.8 * side_sign) + np.array([0.0, -0.55, 0.0]) - forward * 0.2)
    length = float(np.linalg.norm(pole))
    if length < 1e-6:
        pole = np.array([0.0, -1.0, 0.0])
    else:
        pole = pole / length
    solution = solve_two_bone_ik(
        Vec3(*map(float, shoulder)),
        Vec3(*map(float, target)),
        calibration.upper_arm_m,
        calibration.forearm_m,
        Vec3(*map(float, pole)),
    )
    return (
        np.array([solution.elbow.x, solution.elbow.y, solution.elbow.z], dtype=np.float32),
        np.array([solution.hand.x, solution.hand.y, solution.hand.z], dtype=np.float32),
    )


def _limb_spheres(
    start: np.ndarray, end: np.ndarray, r_start: float, r_end: float, count: int
) -> list[tuple[np.ndarray, float]]:
    spheres = []
    for index in range(count):
        t = (index + 0.5) / count
        spheres.append(((start * (1 - t) + end * t).astype(np.float32), r_start * (1 - t) + r_end * t))
    return spheres


@dataclass
class _PersonGeometry:
    spheres: list[tuple[np.ndarray, float]]
    head: np.ndarray
    head_radius: float
    hand_left: np.ndarray
    hand_right: np.ndarray
    rotation: Quaternion
    rotation_conf_target: float


def _build_person(rng: np.random.Generator, yaw_deg: float | None = None) -> _PersonGeometry:
    height_m = rng.uniform(1.55, 1.92)
    calibration = BodyCalibration.from_height(height_m)
    camera_height = rng.uniform(0.9, 1.2)
    floor_y = -camera_height
    distance = rng.uniform(0.9, 3.1)
    # Bias slightly toward the working range and sometimes close/far.
    if rng.random() < 0.25:
        distance = rng.uniform(2.4, 3.3)
    x0 = rng.uniform(-0.75, 0.75) * min(1.0, distance / 2.0)
    z0 = distance + rng.uniform(-0.12, 0.12)
    body_yaw = math.radians(rng.uniform(-65.0, 65.0))
    body_yaw += rng.normal(0.0, math.radians(5.0))
    body_q = Quaternion.from_yaw(body_yaw)
    right = np.array(
        [body_q.rotate(Vec3(1.0, 0.0, 0.0)).x,
         body_q.rotate(Vec3(1.0, 0.0, 0.0)).y,
         body_q.rotate(Vec3(1.0, 0.0, 0.0)).z],
        dtype=np.float32,
    )
    forward = np.array(
        [body_q.rotate(Vec3(0.0, 0.0, -1.0)).x,
         body_q.rotate(Vec3(0.0, 0.0, -1.0)).y,
         body_q.rotate(Vec3(0.0, 0.0, -1.0)).z],
        dtype=np.float32,
    )
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    # Slight weight shift/lean while keeping feet on the ground.
    lean_x = rng.normal(0.0, 0.015)
    hip_y = floor_y + 0.52 * height_m
    shoulder_y = floor_y + 0.82 * height_m
    shoulder_center = np.array(
        [x0 + lean_x, shoulder_y, z0 + rng.uniform(-0.03, 0.03)], dtype=np.float32
    )
    hip_center = np.array([x0, hip_y, z0], dtype=np.float32)
    head_radius = rng.uniform(0.092, 0.112)

    if yaw_deg is None:
        # Mostly front/side views, with some back-of-head cases where the
        # orientation confidence target is deliberately lower.
        if rng.random() < 0.78:
            yaw_deg = rng.uniform(-85.0, 85.0)
        else:
            yaw_deg = rng.uniform(-155.0, 155.0)
    pitch_deg = rng.uniform(-35.0, 35.0)
    roll_deg = rng.uniform(-30.0, 30.0)
    yaw_q = Quaternion.from_yaw(math.radians(yaw_deg))
    pitch_q = Quaternion.from_axis_angle(Vec3(1.0, 0.0, 0.0), math.radians(pitch_deg))
    roll_q = Quaternion.from_axis_angle(Vec3(0.0, 0.0, 1.0), math.radians(roll_deg))
    rotation = (yaw_q * pitch_q * roll_q).normalized()

    neck_height = rng.uniform(0.04, 0.07)
    head_center = shoulder_center + up * (rng.uniform(0.20, 0.25) + neck_height) + forward * rng.uniform(-0.02, 0.04)
    head_center += right * rng.uniform(-0.025, 0.025)
    head = head_center.astype(np.float32)

    spheres: list[tuple[np.ndarray, float]] = []

    def add(center: np.ndarray, radius: float) -> None:
        spheres.append((np.asarray(center, dtype=np.float32), float(radius)))

    # Head: sphere plus a stronger face profile (nose, brow, chin, cheeks,
    # ears) so a single depth view carries orientation information.  The local
    # -Z axis is "towards the camera" when the rotation is identity.
    add(head, head_radius)
    face_features = [
        ((0.0, -0.012, -0.088), 0.038),   # nose
        ((0.0, 0.036, -0.072), 0.045),    # brow / forehead
        ((0.0, -0.068, -0.055), 0.050),   # chin / jaw
        ((-0.042, -0.030, -0.062), 0.038),  # left cheek
        ((0.042, -0.030, -0.062), 0.038),   # right cheek
        ((-0.098, 0.004, 0.004), 0.028),  # left ear
        ((0.098, 0.004, 0.004), 0.028),   # right ear
    ]
    for (lx, ly, lz), radius in face_features:
        offset = rotation.rotate(Vec3(lx, ly, lz))
        add(head + np.array([offset.x, offset.y, offset.z], dtype=np.float32), radius)

    # Torso: stacked spheres from shoulders to pelvis plus shoulder caps.
    for t, radius in ((0.05, 0.155), (0.30, 0.15), (0.58, 0.135), (0.85, 0.145)):
        center = shoulder_center * (1 - t) + hip_center * t
        add(center, radius)
    add(shoulder_center - right * 0.17, 0.095)
    add(shoulder_center + right * 0.17, 0.095)
    add(hip_center - right * 0.09, 0.085)
    add(hip_center + right * 0.09, 0.085)

    # Legs standing with small stance variation.
    for sign in (-1.0, 1.0):
        hip = hip_center + right * (sign * 0.09)
        foot_x = hip[0] + rng.uniform(-0.04, 0.04)
        foot_z = hip[2] + rng.uniform(-0.04, 0.04)
        knee = np.array(
            [foot_x * 0.7 + hip[0] * 0.3, floor_y + 0.27 * height_m, foot_z + 0.01],
            dtype=np.float32,
        )
        ankle = np.array([foot_x, floor_y + 0.045, foot_z], dtype=np.float32)
        spheres.extend(_limb_spheres(hip, knee, 0.075, 0.058, 4))
        spheres.extend(_limb_spheres(knee, ankle, 0.055, 0.042, 4))
        add(ankle + forward * 0.045, 0.045)

    # Hands. Mix of relaxed sides, forward reaching, raised and crossing
    # configurations; targets are clamped by two-bone IK to human reach.
    mode = rng.random()
    shoulders = {
        "left": shoulder_center - right * 0.19,
        "right": shoulder_center + right * 0.19,
    }
    hand_targets: dict[str, np.ndarray] = {}
    for side, sign in (("left", -1.0), ("right", 1.0)):
        shoulder = shoulders[side]
        if mode < 0.45:
            # Hands in front of the torso, near a keyboard or at waist height.
            target = shoulder + forward * rng.uniform(0.22, 0.42) + up * rng.uniform(-0.30, -0.05)
            target += right * (-sign * rng.uniform(0.05, 0.25))
        elif mode < 0.70:
            # One or both hands raised near face/above shoulders.
            target = shoulder + forward * rng.uniform(0.10, 0.30) + up * rng.uniform(0.0, 0.28)
            target += right * (-sign * rng.uniform(0.03, 0.25))
        elif mode < 0.88:
            # Arms relaxed beside the body.
            target = shoulder + up * rng.uniform(-0.48, -0.30) + right * (sign * rng.uniform(0.05, 0.20))
            target += forward * rng.uniform(0.0, 0.12)
        else:
            # Cross-body reaching/random near torso.
            target = shoulder + forward * rng.uniform(0.12, 0.32) + right * (sign * rng.uniform(-0.25, 0.15))
            target += up * rng.uniform(-0.25, 0.10)
        target += rng.normal(0.0, 0.015, size=3)
        hand_targets[side] = target.astype(np.float32)

    # Occasionally let the two hands cross near the center.
    if mode > 0.92:
        center = shoulder_center + forward * rng.uniform(0.22, 0.35) + up * rng.uniform(-0.25, -0.08)
        hand_targets["left"] = (center - right * 0.06).astype(np.float32)
        hand_targets["right"] = (center + right * 0.06).astype(np.float32)

    solved_hands: dict[str, np.ndarray] = {}
    for side, sign in (("left", -1.0), ("right", 1.0)):
        shoulder = shoulders[side]
        elbow, hand = _arm_chain(
            shoulder, hand_targets[side], calibration, sign, right, forward
        )
        solved_hands[side] = hand
        spheres.extend(_limb_spheres(shoulder, elbow, 0.052, 0.043, 4))
        spheres.extend(_limb_spheres(elbow, hand, 0.043, 0.036, 4))
        add(hand, 0.048)
        # Hold an object in the left hand sometimes (keyboard/controller),
        # positioned slightly below/forward of the hand centre.
        if side == "left" and rng.random() < 0.35:
            obj = hand + forward * 0.025 - up * 0.02
            add(obj, 0.055)

    rot_conf = 1.0 if abs(yaw_deg) <= 105.0 else 0.35
    return _PersonGeometry(
        spheres=spheres,
        head=head,
        head_radius=head_radius,
        hand_left=solved_hands["left"],
        hand_right=solved_hands["right"],
        rotation=rotation,
        rotation_conf_target=rot_conf,
    )


def _render_background(rng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(2.8, 4.6)
    slope_x = rng.uniform(-0.45, 0.45)
    slope_y = rng.uniform(-0.35, 0.35)
    return (base + slope_x * _RAY_X + slope_y * _RAY_Y + rng.normal(0.0, 0.004)).astype(np.float32)


def render_synthetic_frame(seed: int, yaw_deg: float | None = None) -> SyntheticFrame:
    """Render one depth-only training sample deterministic for ``seed``."""
    rng = np.random.default_rng(seed)
    background = _render_background(rng)
    zbuf = background.copy()

    # A couple of background clutter blobs far behind the person.
    for _ in range(int(rng.integers(0, 3))):
        radius = rng.uniform(0.15, 0.4)
        angle_x = rng.uniform(-0.55, 0.55)
        angle_y = rng.uniform(-0.25, 0.35)
        z = rng.uniform(3.0, 4.4)
        center = np.array(
            [
                (angle_x * z),
                (-angle_y * z),
                z,
            ],
            dtype=np.float32,
        )
        _draw_sphere(zbuf, center, float(radius))

    person = _build_person(rng, yaw_deg=yaw_deg)
    for center, radius in person.spheres:
        _draw_sphere(zbuf, center, radius)

    visible = np.array(
        [
            _visible_anchor(zbuf, person.head, person.head_radius * 0.94),
            _visible_anchor(zbuf, person.hand_left, 0.048),
            _visible_anchor(zbuf, person.hand_right, 0.048),
        ],
        dtype=bool,
    )

    # Sensor simulation: Kinect v1 minimum range, axial noise growing with z,
    # millimetre quantization and structured/random depth holes.
    depth = zbuf.copy()
    depth[depth < 0.5] = 0.0
    depth[depth > 5.0] = 0.0
    noise_sigma = 0.0015 + 0.0011 * np.square(np.clip(depth, 0.0, 5.0))
    depth = depth + rng.normal(0.0, noise_sigma).astype(np.float32)
    depth[depth < 0.0] = 0.0
    depth_mm = np.rint(np.clip(depth, 0.0, 5.0) * 1000.0).astype(np.uint16)

    # Random dropouts: speckle, rectangles and occasional horizontal bands.
    speckle_p = rng.uniform(0.0, 0.04)
    if speckle_p > 0:
        depth_mm[rng.random(depth_mm.shape) < speckle_p] = 0
    for _ in range(int(rng.integers(0, 4))):
        if rng.random() < 0.55:
            w = int(rng.integers(3, 34))
            h = int(rng.integers(3, 32))
            x = int(rng.integers(0, WIDTH))
            y = int(rng.integers(0, HEIGHT))
            depth_mm[y : y + h, x : x + w] = 0
    for _ in range(int(rng.integers(0, 3))):
        if rng.random() < 0.25:
            y = int(rng.integers(0, HEIGHT))
            h = int(rng.integers(1, 4))
            depth_mm[y : y + h, :] = 0

    # Invalid depth on an anchor lowers visibility for training; recompute
    # visibility conservatively from the corrupted image support.
    for idx, (point, radius) in enumerate(
        (
            (person.head, person.head_radius),
            (person.hand_left, 0.048),
            (person.hand_right, 0.048),
        )
    ):
        if visible[idx]:
            cz = float(point[2])
            if cz <= 0.4:
                visible[idx] = False
                continue
            u = int(round(INTRINSICS.cx + INTRINSICS.fx * point[0] / cz))
            v = int(round(INTRINSICS.cy - INTRINSICS.fy * point[1] / cz))
            patch = depth_mm[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3]
            if patch.size == 0 or np.count_nonzero(patch) < max(3, patch.size // 3):
                visible[idx] = False

    return SyntheticFrame(
        depth_mm=depth_mm,
        head_xyz=person.head.astype(np.float32),
        head_rotation=_rotation_matrix(person.rotation),
        hand_left_xyz=person.hand_left.astype(np.float32),
        hand_right_xyz=person.hand_right.astype(np.float32),
        visible=visible,
        rotation_confidence=float(person.rotation_conf_target),
    )


def generate_dataset_file(
    path: str,
    num_samples: int,
    seed: int = 0,
    workers: int = 1,
) -> None:
    """Generate a compact ``.npz`` shard consumed by the training script."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    tasks = list(range(seed * 1_000_000, seed * 1_000_000 + num_samples))
    if workers <= 1:
        frames = [render_synthetic_frame(sample_seed) for sample_seed in tasks]
    else:
        # Chunked workers reduce pickling overhead for large shards. "fork"
        # avoids re-importing the caller on Linux (and works from -c/stdin).
        methods = multiprocessing.get_all_start_methods()
        context = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
        chunks = [tasks[i::workers] for i in range(workers)]
        frames = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for chunk_frames in pool.map(_render_chunk, chunks):
                frames.extend(chunk_frames)

    depth = np.stack([f.depth_mm for f in frames])
    head = np.stack([f.head_xyz for f in frames])
    rotation = np.stack([f.head_rotation for f in frames])
    hand_left = np.stack([f.hand_left_xyz for f in frames])
    hand_right = np.stack([f.hand_right_xyz for f in frames])
    visible = np.stack([f.visible for f in frames])
    rot_conf = np.array([f.rotation_confidence for f in frames], dtype=np.float32)
    np.savez(
        path,
        depth_mm=depth,
        head_xyz=head,
        head_rotation=rotation,
        hand_left_xyz=hand_left,
        hand_right_xyz=hand_right,
        visible=visible,
        rotation_confidence=rot_conf,
    )


def _render_chunk(seeds: list[int]) -> list[SyntheticFrame]:
    return [render_synthetic_frame(sample_seed) for sample_seed in seeds]
