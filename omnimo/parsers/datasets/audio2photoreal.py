"""Decode Audio2Photoreal body parameters with a user-supplied Momentum rig."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import numpy as np
from scipy.spatial.transform import Rotation

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._retarget import LEG_DIRECTION_JOINTS
from omnimo.parsers.base import BaseParser, RawMotion

CHANNELS = 7             # tx ty tz rx ry rz sc, per bone
FPS = 30.0               # 9,018 body frames against 300.60 s of audio


def load_rig(path: str) -> dict[str, np.ndarray]:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return _load_rig_file(str(resolved), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=4)
def _load_rig_file(path: str, size: int, mtime_ns: int) -> dict[str, np.ndarray]:
    """One subject's Momentum rig, from the npz the builder extracts.

    Keys: names (J,), parents (J,) with -1 for the root, pre_rotation (J, 4)
    as x y z w, translation_offset (J, 3) in cm, transform (7J, P),
    transform_offsets (7J,), lbs_scale (P - n_pose,), n_pose ().
    """
    with np.load(path, allow_pickle=False) as rig:
        return {key: rig[key] for key in rig.files}


def quaternion_to_matrix(quaternions: np.ndarray) -> np.ndarray:
    """(..., 4) quaternions stored x, y, z, w -> (..., 3, 3)."""
    flat = Rotation.from_quat(quaternions.reshape(-1, 4)).as_matrix()
    return flat.reshape(*quaternions.shape[:-1], 3, 3)


class Audio2PhotorealParser(BaseParser):
    """Parser for Audio2Photoreal body pose (Meta Momentum parameters)."""

    DATASET_NAME = 'audio2photoreal'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'unresolved-ground'
    DECLARED_ARM_FRAMES: ClassVar[bool] = True  # Independent complete-take + mesh PASS.
    FINGER_DIRECTION_HANDS = frozenset({'LeftHand', 'RightHand'})

    def _declared_arm_axes(self) -> dict[str, tuple[float, float, float]]:
        """Use each rig's declared single-Z forearm parameter, not actor poses."""
        rig = load_rig(self.rig_path)
        names = [str(n) for n in rig['names']]
        parents = rig['parents'].astype(int)
        pre = quaternion_to_matrix(rig['pre_rotation'])
        bind = self.joint_parameters(np.zeros((1, int(rig['n_pose']))))[0]
        if not np.allclose(bind[:, 3:6], 0.):
            raise ValueError('Declared arm frames require zero Momentum bind rotations')
        world = np.empty_like(pre)
        for j, parent in enumerate(parents):
            world[j] = pre[j] if parent < 0 else world[parent] @ pre[j]
        transform = rig['transform'][:, :int(rig['n_pose'])].reshape(len(names), 7, -1)
        mapping = {v: k for k, v in self.SJS_MAPPING.items()}
        mirror = np.diag(self.SOURCE_BASIS_MIRROR)
        result = {}
        for side in ('Left', 'Right'):
            lower = names.index(mapping[side + 'LowerArm'])
            upper = names.index(mapping[side + 'UpperArm'])
            weights = transform[lower, 3:6]
            columns = np.flatnonzero(np.any(abs(weights) > 1e-9, axis=0))
            if (parents[lower] != upper or len(columns) != 1
                    or not np.allclose(weights[:, columns[0]], [0., 0., 1.])):
                raise ValueError('Declared arm frames require one forearm rz under each arm')
            affected = np.flatnonzero(np.any(abs(transform[:, :, columns[0]]) > 1e-9, axis=1))
            if affected.tolist() != [lower]:
                raise ValueError('Elbow parameter also affects other joints; unsupported arm frame')
            axis = np.linalg.det(mirror) * mirror @ (world[lower] @ np.array([0., 0., 1.]))
            for part in ('UpperArm', 'LowerArm'):
                result[side + part] = (float(axis[0]), float(axis[1]), float(axis[2]))
        return result

    def _anatomical_hinge_axes(
        self, raw: RawMotion, source_path: Path,
    ) -> dict[str, tuple[float, float, float]]:
        if self.DECLARED_ARM_FRAMES:
            return self._declared_arm_axes()
        return super()._anatomical_hinge_axes(raw, source_path)
    HAS_HANDS: ClassVar[bool] = True

    # Momentum works in centimetres: pelvis at 92.4 in the bind pose.
    UNIT_SCALE_TO_METRES: ClassVar[float] = 0.01

    # Left at +X and facing +Z, measured on the bind pose -- wrists at +60.8
    # and -60.8 cm, the eyes 5.7 cm in front of the head. BVH's convention,
    # so the same mirror every BVH parser declares.
    SOURCE_BASIS_MIRROR: ClassVar[tuple[float, float, float]] = (-1.0, 1.0, 1.0)

    # The bind pose holds both arms 35.9 degrees below horizontal; see
    # "The bind pose is an A-pose" above.
    FIT_SUBTREES: ClassVar[frozenset[str]] = frozenset({'arm'})
    # static anatomical leg axes; source knee translations remain model
    # animation that a fixed SJS skeleton cannot reproduce exactly.
    BODY_DIRECTION_JOINTS: ClassVar[frozenset[str]] = LEG_DIRECTION_JOINTS

    SJS_MAPPING: ClassVar[dict[str, str]] = {
        # ── Spine, as TWH: b_spine3 has no SJS slot and folds into Neck ──
        'b_root':       'Hips',
        'b_spine0':     'Spine',
        'b_spine1':     'Chest',
        'b_spine2':     'UpperChest',
        'b_neck0':      'Neck',
        'b_head':       'Head',
        # ── Arms; p_*_scap and the twist helpers are absorbed ────────────
        'b_l_shoulder': 'LeftShoulder',
        'b_l_arm':      'LeftUpperArm',
        'b_l_forearm':  'LeftLowerArm',
        'b_l_wrist':    'LeftHand',
        'b_r_shoulder': 'RightShoulder',
        'b_r_arm':      'RightUpperArm',
        'b_r_forearm':  'RightLowerArm',
        'b_r_wrist':    'RightHand',
        # ── Legs: the ankle is the talocrural joint, see the docstring ───
        'b_l_upleg':      'LeftUpperLeg',
        'b_l_leg':        'LeftLowerLeg',
        'b_l_talocrural': 'LeftFoot',
        'b_l_ball':       'LeftToes',
        'b_r_upleg':      'RightUpperLeg',
        'b_r_leg':        'RightLowerLeg',
        'b_r_talocrural': 'RightFoot',
        'b_r_ball':       'RightToes',
        # ── Hands: thumb0 is the metacarpal and has no SJS slot ──────────
        'b_l_thumb1':  'LeftThumbProximal',
        'b_l_thumb2':  'LeftThumbIntermediate',
        'b_l_thumb3':  'LeftThumbDistal',
        'b_l_index1':  'LeftIndexProximal',
        'b_l_index2':  'LeftIndexIntermediate',
        'b_l_index3':  'LeftIndexDistal',
        'b_l_middle1': 'LeftMiddleProximal',
        'b_l_middle2': 'LeftMiddleIntermediate',
        'b_l_middle3': 'LeftMiddleDistal',
        'b_l_ring1':   'LeftRingProximal',
        'b_l_ring2':   'LeftRingIntermediate',
        'b_l_ring3':   'LeftRingDistal',
        'b_l_pinky1':  'LeftLittleProximal',
        'b_l_pinky2':  'LeftLittleIntermediate',
        'b_l_pinky3':  'LeftLittleDistal',
        'b_r_thumb1':  'RightThumbProximal',
        'b_r_thumb2':  'RightThumbIntermediate',
        'b_r_thumb3':  'RightThumbDistal',
        'b_r_index1':  'RightIndexProximal',
        'b_r_index2':  'RightIndexIntermediate',
        'b_r_index3':  'RightIndexDistal',
        'b_r_middle1': 'RightMiddleProximal',
        'b_r_middle2': 'RightMiddleIntermediate',
        'b_r_middle3': 'RightMiddleDistal',
        'b_r_ring1':   'RightRingProximal',
        'b_r_ring2':   'RightRingIntermediate',
        'b_r_ring3':   'RightRingDistal',
        'b_r_pinky1':  'RightLittleProximal',
        'b_r_pinky2':  'RightLittleIntermediate',
        'b_r_pinky3':  'RightLittleDistal',
    }

    def __init__(self, *args, rig_path: str | Path, **kwargs):
        super().__init__(*args, **kwargs)
        self.rig_path = str(rig_path)
        if not Path(self.rig_path).is_file():
            raise FileNotFoundError(
                f'Momentum rig not found: {self.rig_path}. Audio2Photoreal pose '
                f'is model parameters, meaningless without the subject\'s rig; '
                f'provide a local rig extracted from the matching ca_body '
                f'static_assets.pt.'
            )

    # ------------------------------------------------------------------
    def joint_parameters(self, pose: np.ndarray) -> np.ndarray:
        """(T, n_pose) model parameters -> (T, J, 7) joint parameters."""
        rig = load_rig(self.rig_path)
        n_pose = int(rig['n_pose'])
        if pose.ndim != 2 or pose.shape[1] != n_pose:
            raise ValueError(f'pose is {pose.shape}, expected (T, {n_pose}) '
                             f'Momentum model parameters')
        scale = np.broadcast_to(rig['lbs_scale'], (len(pose), len(rig['lbs_scale'])))
        params = np.concatenate([pose, scale], axis=1)
        joint = params @ rig['transform'].T + rig['transform_offsets']
        return joint.reshape(len(pose), len(rig['names']), CHANNELS)

    def _cache_dependencies(self, source: Path) -> dict[str, Path]:
        return {**super()._cache_dependencies(source), 'momentum_rig': Path(self.rig_path)}

    def parse_raw(self, path: Path) -> RawMotion:
        rig = load_rig(self.rig_path)
        names = [str(name) for name in rig['names']]
        parents = [int(p) for p in rig['parents']]

        joint = self.joint_parameters(np.load(path).astype(np.float64))
        bind = self.joint_parameters(np.zeros((1, int(rig['n_pose']))))[0]

        # Two things the bake below relies on, asserted rather than assumed: a
        # bone's scale is the subject's alone (a pose parameter reaching a
        # scale channel would change a bone's length frame to frame), and the
        # bind pose rotates nothing beyond the PreRotations.
        if not np.allclose(joint[..., 6], bind[None, :, 6]):
            raise ValueError(f'{path.name}: a pose parameter moves a scale channel')
        if not np.allclose(bind[:, 3:6], 0.0):
            raise ValueError(f'{path.name}: the rig rotates a joint at bind')

        world_scale = np.ones(len(names))
        for j, p in enumerate(parents):
            world_scale[j] = (world_scale[p] if p >= 0 else 1.0) * 2.0 ** bind[j, 6]
        parent_scale = np.array([world_scale[p] if p >= 0 else 1.0 for p in parents])

        # Every joint's world rotation at bind, B. Joints are listed parent
        # first, so one forward pass resolves them.
        pre = quaternion_to_matrix(rig['pre_rotation'])
        bind_rotation = np.empty_like(pre)
        for j, p in enumerate(parents):
            bind_rotation[j] = pre[j] if p < 0 else bind_rotation[p] @ pre[j]
        parent_bind = np.array([bind_rotation[p] if p >= 0 else np.eye(3)
                                for p in parents])

        # Re-expressed in frames aligned with the world at bind -- see "Left in
        # its own axes" in the module docstring.
        frames, joints = joint.shape[:2]
        euler = Rotation.from_euler(
            'xyz', joint[..., 3:6].reshape(-1, 3)).as_matrix().reshape(frames, joints, 3, 3)
        rotations = bind_rotation[None] @ euler @ np.swapaxes(bind_rotation, -1, -2)[None]

        offsets = rig['translation_offset']
        local = (offsets[None] + joint[..., 0:3]) * parent_scale[None, :, None]
        translations = np.einsum('jab,tjb->tja', parent_bind, local)
        rest = np.einsum('jab,jb->ja', parent_bind,
                         (offsets + bind[:, 0:3]) * parent_scale[:, None])

        skeleton = Skeleton.from_hierarchy([
            (name, names[p] if p >= 0 else None, rest[j].astype(np.float32))
            for j, (name, p) in enumerate(zip(names, parents))
        ])
        return RawMotion(
            fps=FPS,
            source_skeleton=skeleton,
            local_rotations=rotations.astype(np.float32),
            local_translations=translations.astype(np.float32),
            has_hands=self.HAS_HANDS,
            metadata={
                'subject_id':    Path(path).parent.name,
                'sequence_id':   Path(path).name.removesuffix('_body_pose.npy'),
                'source_format': 'momentum',
            },
        )
