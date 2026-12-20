"""Rotation helpers shared by neural training and runtime inference.

A rotation is predicted as a continuous 6-D vector: the first two columns of
the rotation matrix (Zhou et al., "On the Continuity of Rotation
Representations in Neural Networks", 2019).  Unlike Euler angles this has no
wrap-around discontinuity at +/-180 degrees.  Quaternions remain the public
runtime representation (``x, y, z, w``).
"""

from __future__ import annotations

import math

import numpy as np


def rotation_6d_to_matrix(vector: np.ndarray) -> np.ndarray:
    """Convert a raw 6-D vector (batched or not) to rotation matrices.

    Gram-Schmidt orthonormalisation turns the two 3-vectors into the first
    two columns of a proper rotation matrix; the third is their cross product.
    Shape ``(..., 6)`` -> ``(..., 3, 3)``.
    """
    v = np.asarray(vector, dtype=np.float64)
    if v.shape[-1] != 6:
        raise ValueError("rotation 6-D vector must have last dimension 6")
    a1 = v[..., 0:3]
    a2 = v[..., 3:6]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = a1 / np.maximum(n1, 1e-9)
    # If the first vector collapses, fall back to the x axis.
    collapsed = (n1[..., 0] < 1e-9)
    if np.any(collapsed):
        b1 = np.where(collapsed[..., None], np.array([1.0, 0.0, 0.0]), b1)
    dot = np.sum(b1 * a2, axis=-1, keepdims=True)
    b2 = a2 - dot * b1
    n2 = np.linalg.norm(b2, axis=-1, keepdims=True)
    b2 = b2 / np.maximum(n2, 1e-9)
    collapsed2 = (n2[..., 0] < 1e-9)
    if np.any(collapsed2):
        b2 = np.where(collapsed2[..., None], np.array([0.0, 1.0, 0.0]), b2)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-1)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """First two columns of a rotation matrix, flattened to six values."""
    m = np.asarray(matrix, dtype=np.float32)
    if m.shape[-2:] != (3, 3):
        raise ValueError("rotation matrix must be 3x3")
    return np.concatenate((m[..., 0], m[..., 1]), axis=-1)


def matrix_to_quaternion(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Return ``(x, y, z, w)`` for a 3x3 rotation matrix (robust branches)."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if length < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    return x / length, y / length, z / length, w / length


def geodesic_angle_deg(
    matrix_a: np.ndarray, matrix_b: np.ndarray
) -> np.ndarray:
    """Angle in degrees between rotation matrices, batched over leading dims."""
    a = np.asarray(matrix_a, dtype=np.float64)
    b = np.asarray(matrix_b, dtype=np.float64)
    relative = np.swapaxes(a, -1, -2) @ b
    trace = relative[..., 0, 0] + relative[..., 1, 1] + relative[..., 2, 2]
    cosine = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))
