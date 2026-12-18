"""Read FineDance body and hand parameters with explicit ground conventions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from omnimo.parsers.base import RawMotion
from omnimo.parsers.smplx_parser import SmplxParser

WIDTH = 315              # 3 translation + 52 joints x 6
SMPLH_JOINTS = 52
SMPLX_JOINTS = 55
BODY_JOINTS = 22         # the same joints, in the same order, in both
SMPLX_HANDS_FROM = 25    # after SMPL-X's jaw and two eyes
FPS = 30.0


def sixd_rows_to_rotmat(sixd: np.ndarray) -> np.ndarray:
    """pytorch3d's `rotation_6d_to_matrix`: (..., 6) -> (..., 3, 3).

    The six numbers are the first two ROWS of the matrix, re-orthonormalised by
    Gram-Schmidt, with the third row their cross product -- the transpose of
    what `omnimo.core._rotation_utils.sixd_to_rotmat` builds from the same
    numbers.
    """
    a1, a2 = sixd[..., :3], sixd[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-2)


class FineDanceParser(SmplxParser):
    """Parser for FineDance (SMPL-H, pytorch3d 6-D rotations)."""

    DATASET_NAME = 'finedance'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'unresolved-ground'
    FINGER_DIRECTION_HANDS = frozenset({'LeftHand', 'RightHand'})

    def parse_raw(self, path: Path) -> RawMotion:
        data = np.load(path).astype(np.float64)
        if data.ndim != 2 or data.shape[1] != WIDTH:
            raise ValueError(
                f'{path.name}: array is {data.shape}, expected (T, {WIDTH}) -- '
                f'pelvis translation, then {SMPLH_JOINTS} joints as 6-D'
            )
        frames = data.shape[0]

        rotations = sixd_rows_to_rotmat(
            data[:, 3:].reshape(frames, SMPLH_JOINTS, 6))
        rotvecs = Rotation.from_matrix(
            rotations.reshape(-1, 3, 3)).as_rotvec().reshape(frames, SMPLH_JOINTS, 3)

        poses = np.zeros((frames, SMPLX_JOINTS, 3))
        poses[:, :BODY_JOINTS] = rotvecs[:, :BODY_JOINTS]
        poses[:, SMPLX_HANDS_FROM:] = rotvecs[:, BODY_JOINTS:]

        return self._assemble(
            poses.reshape(frames, SMPLX_JOINTS * 3), None, data[:, :3], FPS,
            label=path.name, sequence_id=path.stem, source_format='smplh',
        )
