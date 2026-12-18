"""Read Embody 3D per-capture body parameters from local arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from omnimo.parsers._retarget import LIMB_DIRECTION_JOINTS
from omnimo.parsers.base import RawMotion
from omnimo.parsers.smplx_parser import SmplxParser

# Column widths once each array is loaded, and the order they assemble into
# the (T, 165) axis-angle vector -- see SMPLX_JOINTS in smplx_parser.py:
# joint 0 is the pelvis (global_orient), 1-21 are body_pose, 22-24 are
# jaw/eyes (not shipped here, left at zero), 25-39 left hand, 40-54 right.
_WIDTHS = {
    'smplx_mesh_global_orient': 3,
    'smplx_mesh_body_pose': 63,
    'smplx_mesh_left_hand_pose': 45,
    'smplx_mesh_right_hand_pose': 45,
    'smplx_mesh_transl': 3,
}

# Embody 3D carries no per-take rate field the way BEAT2's npz carries
# `mocap_frame_rate` -- there is no metadata file at all beside the six
# arrays. 30 fps is the corpus's own documented and measured rate throughout
# so it is a constant here rather than something read
# per file.
_FPS = 30.0


class Embody3DParser(SmplxParser):
    """Parser for Embody 3D (SMPL-X, six per-feature arrays per person-take)."""

    DATASET_NAME = 'embody3d'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'world-floor'
    FINGER_DIRECTION_HANDS = frozenset({'LeftHand', 'RightHand'})
    BODY_DIRECTION_JOINTS = LIMB_DIRECTION_JOINTS  # first valid per-take shape.

    def parse_raw(self, path: Path) -> RawMotion:
        """`path` is a person directory: `<capture>/<PID>/`.

        The capture name lives in the *parent* directory's name -- every
        feature file inside is `<capture>.npy`, never `<PID>.npy` -- so it is
        derived from `path.parent.name` rather than passed separately.
        """
        path = Path(path)
        capture = path.parent.name
        pid = path.name

        arrays: dict[str, np.ndarray] = {
            feature: np.asarray(
                np.load(path / feature / f'{capture}.npy'), dtype=np.float64
            )
            for feature in _WIDTHS
        }

        frames = arrays['smplx_mesh_global_orient'].shape[0]
        for feature, width in _WIDTHS.items():
            if arrays[feature].shape != (frames, width):
                raise ValueError(
                    f'{capture}/{pid}: {feature} is {arrays[feature].shape}, '
                    f'expected ({frames}, {width}) to match '
                    f"global_orient's {frames} frames"
                )

        # read betas from the first frame that is not the all-zero
        # tracking-lost fallback, not unconditionally frame 0. `global_orient`
        # is already loaded whole, so this costs nothing extra to check.
        valid = np.flatnonzero(
            np.any(arrays['smplx_mesh_global_orient'] != 0, axis=1)
        )
        beta_row = int(valid[0]) if len(valid) else 0
        # mmap_mode='r' touches one page of the (T, 300) file rather than
        # reading it whole -- see the module docstring. np.array(...) (not
        # asarray) copies immediately, so the returned betas do not keep the
        # memory-mapped file open.
        betas = np.array(
            np.load(path / 'smplx_mesh_betas' / f'{capture}.npy',
                   mmap_mode='r')[beta_row],
            dtype=np.float64,
        )

        # Jaw and eyes (columns 66:75, joints 22-24) are left at zero -- the
        # only SMPL-X joints this corpus omits, and SJS does not model them.
        poses = np.zeros((frames, 165), dtype=np.float64)
        poses[:, 0:3]     = arrays['smplx_mesh_global_orient']
        poses[:, 3:66]    = arrays['smplx_mesh_body_pose']
        poses[:, 75:120]  = arrays['smplx_mesh_left_hand_pose']
        poses[:, 120:165] = arrays['smplx_mesh_right_hand_pose']

        raw = self._assemble(
            poses, betas, arrays['smplx_mesh_transl'], _FPS,
            label=f'{capture}/{pid}', sequence_id=f'{capture}/{pid}',
            subject_id=pid, gender='neutral', source_format='smplx',
        )
        raw.metadata['scene_world'] = f'embody3d/{capture}'
        return raw
