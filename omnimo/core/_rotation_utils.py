"""
omnimo/core/_rotation_utils.py

Internal vectorised rotation conversion utilities.
All functions operate on entire (T, J, ...) arrays — no per-frame loops.
Built on scipy.spatial.transform.Rotation.

Not part of the public API — import from omnimo.core.clip instead.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation


def rotmat_to(
    poses: np.ndarray,
    representation: Literal['rotmat', 'quat', 'sixd', 'axis_angle', 'euler'],
) -> np.ndarray:
    """Convert (T, J, 3, 3) rotation matrices to another representation.

    Returns
    -------
    rotmat     → (T, J, 3, 3)  unchanged
    quat       → (T, J, 4)     [x, y, z, w]
    sixd       → (T, J, 6)     first two columns of rotmat, concatenated
    axis_angle → (T, J, 3)     rotation vector (magnitude = angle, radians)
    euler      → (T, J, 3)     ZXY Euler angles, degrees
    """
    if representation == 'rotmat':
        return poses

    T, J = poses.shape[:2]

    if representation == 'sixd':
        # First two columns of each rotation matrix, flattened
        # poses: (T, J, 3, 3) → columns 0 and 1 → (T, J, 3, 2) → (T, J, 6)
        return np.concatenate(
            [poses[..., 0], poses[..., 1]], axis=-1
        ).astype(np.float32)

    # For remaining: reshape to (T*J, 3, 3), convert, reshape back
    flat = poses.reshape(T * J, 3, 3)
    rot  = Rotation.from_matrix(flat)

    if representation == 'quat':
        out = rot.as_quat().reshape(T, J, 4)       # [x,y,z,w]
    elif representation == 'axis_angle':
        out = rot.as_rotvec().reshape(T, J, 3)
    elif representation == 'euler':
        out = rot.as_euler('ZXY', degrees=True).reshape(T, J, 3)
    else:
        raise ValueError(
            f'Unknown representation {representation!r}. '
            f'Choose: rotmat, quat, sixd, axis_angle, euler'
        )

    return out.astype(np.float32)


def rotmat_from(
    values: np.ndarray,
    representation: Literal['rotmat', 'quat', 'sixd', 'axis_angle', 'euler'],
) -> np.ndarray:
    """Inverse of `rotmat_to`: bring a representation back to (T, J, 3, 3).

    Takes what `rotmat_to` returns under the same name — (T, J, 3, 3) for
    'rotmat', (T, J, d) otherwise — and gives back rotation matrices whatever
    the numbers were: 6-D is orthonormalised by Gram–Schmidt, a quaternion is
    normalised, a 3×3 block is replaced by its nearest rotation. So the values
    may come from a network rather than from `rotmat_to`, and the result is
    still a valid pose. On `rotmat_to`'s own output it is exact to float32.
    """
    if representation == 'rotmat':
        return nearest_rotation(values)
    if representation == 'sixd':
        return sixd_to_rotmat(values)
    if representation == 'quat':
        return quat_to_rotmat(values)
    if representation == 'axis_angle':
        return axis_angle_to_rotmat(values)
    if representation == 'euler':
        return euler_to_rotmat(values, order='ZXY', degrees=True)
    raise ValueError(
        f'Unknown representation {representation!r}. '
        f'Choose: rotmat, quat, sixd, axis_angle, euler'
    )


def nearest_rotation(matrices: np.ndarray) -> np.ndarray:
    """Project (..., 3, 3) matrices onto the nearest proper rotation.

    Orthogonal Procrustes: with `M = U S Vᵀ` the closest orthogonal matrix is
    `U Vᵀ`, and when that is a reflection the last singular direction is
    flipped, which gives the closest *rotation*. The identity on anything
    already in SO(3). scipy's `Rotation.from_matrix` orthonormalises too, but
    raises on a non-positive determinant — and a network's raw 3×3 output can
    have one, which is exactly when a projection is wanted.
    """
    U, _, Vt = np.linalg.svd(np.asarray(matrices, dtype=np.float64))
    flip = np.sign(np.linalg.det(U @ Vt))          # (...,) ±1, never 0
    U[..., :, -1] *= flip[..., None]
    return (U @ Vt).astype(np.float32)


def rotmat_to_euler(
    poses: np.ndarray,
    order: str = 'ZXY',
    degrees: bool = True,
) -> np.ndarray:
    """Convert (T, J, 3, 3) to Euler angles (T, J, 3).

    Used by MotionClip.to_dataframe() for PyMO-compatible output.
    """
    T, J = poses.shape[:2]
    flat = poses.reshape(T * J, 3, 3)
    out  = Rotation.from_matrix(flat).as_euler(order, degrees=degrees)
    return out.reshape(T, J, 3).astype(np.float32)


def euler_to_rotmat(
    angles: np.ndarray,
    order:  str  = 'ZXY',
    degrees: bool = True,
) -> np.ndarray:
    """Convert Euler angles (..., 3) to rotation matrices (..., 3, 3).

    Handles arbitrary leading dimensions — passes a flat array to scipy
    then reshapes back.

    Used by BVH parser to convert per-joint Euler channels.
    """
    leading = angles.shape[:-1]
    flat    = angles.reshape(-1, 3)
    rotmats = Rotation.from_euler(order, flat, degrees=degrees).as_matrix()
    return rotmats.reshape(*leading, 3, 3).astype(np.float32)


def axis_angle_to_rotmat(rotvecs: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors (..., 3) to rotation matrices (..., 3, 3).

    Used by SMPL-X parser (body_pose is stored as axis-angle per joint).
    """
    leading = rotvecs.shape[:-1]
    flat    = rotvecs.reshape(-1, 3)
    rotmats = Rotation.from_rotvec(flat).as_matrix()
    return rotmats.reshape(*leading, 3, 3).astype(np.float32)


def quat_to_rotmat(quats: np.ndarray) -> np.ndarray:
    """Convert quaternions (..., 4) [x,y,z,w] to rotation matrices (..., 3, 3)."""
    leading = quats.shape[:-1]
    flat    = quats.reshape(-1, 4)
    rotmats = Rotation.from_quat(flat).as_matrix()
    return rotmats.reshape(*leading, 3, 3).astype(np.float32)


def sixd_to_rotmat(sixd: np.ndarray) -> np.ndarray:
    """Convert 6D continuous representation (..., 6) to rotation matrices (..., 3, 3).

    6D representation: first two columns of the rotation matrix.
    Third column reconstructed via cross product (Zhou et al. 2019).
    """
    leading = sixd.shape[:-1]
    flat    = sixd.reshape(-1, 6)

    col0 = flat[:, :3]
    col1 = flat[:, 3:]

    # Gram-Schmidt orthogonalisation
    col0 = col0 / (np.linalg.norm(col0, axis=-1, keepdims=True) + 1e-8)
    col1 = col1 - (col1 * col0).sum(axis=-1, keepdims=True) * col0
    col1 = col1 / (np.linalg.norm(col1, axis=-1, keepdims=True) + 1e-8)
    col2 = np.cross(col0, col1)

    rotmats = np.stack([col0, col1, col2], axis=-1)  # (..., 3, 3)
    return rotmats.reshape(*leading, 3, 3).astype(np.float32)
