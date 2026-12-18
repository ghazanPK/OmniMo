"""Read SMPL-X parameter arrays with a user-supplied body model."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import numpy as np
from scipy.spatial.transform import Rotation

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._hand_frames import FingerEndpoint
from omnimo.parsers.base import BaseParser, RawMotion

# Anatomical tip landmarks in the official10475-vertex SMPL-X topology.
# Source: https://github.com/vchoutas/smplx/blob/main/smplx/vertex_ids.py
_FINGERTIP_VERTICES = {
    'LeftThumbDistal': 5361, 'LeftIndexDistal': 4933, 'LeftMiddleDistal': 5058,
    'LeftRingDistal': 5169, 'LeftLittleDistal': 5286,
    'RightThumbDistal': 8079, 'RightIndexDistal': 7669, 'RightMiddleDistal': 7794,
    'RightRingDistal': 7905, 'RightLittleDistal': 8022,
}

# Joint order is fixed by the format: 55 joints, parent-relative axis-angle,
# pelvis first. Names come from the model's own `joint2num`, so this table is a
# readability aid rather than a second source of truth -- `_joint_names` checks
# it against the file and complains if a model disagrees.
SMPLX_JOINTS = (
    'Pelvis', 'L_Hip', 'R_Hip', 'Spine1', 'L_Knee', 'R_Knee', 'Spine2',
    'L_Ankle', 'R_Ankle', 'Spine3', 'L_Foot', 'R_Foot', 'Neck', 'L_Collar',
    'R_Collar', 'Head', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow',
    'L_Wrist', 'R_Wrist', 'Jaw', 'L_Eye', 'R_Eye',
    'L_Index1', 'L_Index2', 'L_Index3', 'L_Middle1', 'L_Middle2', 'L_Middle3',
    'L_Pinky1', 'L_Pinky2', 'L_Pinky3', 'L_Ring1', 'L_Ring2', 'L_Ring3',
    'L_Thumb1', 'L_Thumb2', 'L_Thumb3',
    'R_Index1', 'R_Index2', 'R_Index3', 'R_Middle1', 'R_Middle2', 'R_Middle3',
    'R_Pinky1', 'R_Pinky2', 'R_Pinky3', 'R_Ring1', 'R_Ring2', 'R_Ring3',
    'R_Thumb1', 'R_Thumb2', 'R_Thumb3',
)

# SMPL-X's 55 joints are Unity Humanoid's 55: SJS's 52, plus the jaw and two
# eyes SJS does not model. Every SJS joint is driven; nothing is left at T-pose.
SMPLX_TO_SJS = {
    'Pelvis': 'Hips',
    # Spine1 -> Chest and Spine2 -> UpperChest, with Spine3 unmapped and its
    # rotation absorbed into Neck. See SPINE_ASSIGNMENT below: this is not the
    # assignment the rest-pose heights suggest, and the reason is recorded
    # because it is exactly the kind of choice that looks arbitrary later.
    'Spine1': 'Chest', 'Spine2': 'UpperChest',
    'Neck': 'Neck', 'Head': 'Head',

    'L_Collar': 'LeftShoulder', 'L_Shoulder': 'LeftUpperArm',
    'L_Elbow': 'LeftLowerArm', 'L_Wrist': 'LeftHand',
    'R_Collar': 'RightShoulder', 'R_Shoulder': 'RightUpperArm',
    'R_Elbow': 'RightLowerArm', 'R_Wrist': 'RightHand',

    'L_Hip': 'LeftUpperLeg', 'L_Knee': 'LeftLowerLeg',
    'L_Ankle': 'LeftFoot', 'L_Foot': 'LeftToes',
    'R_Hip': 'RightUpperLeg', 'R_Knee': 'RightLowerLeg',
    'R_Ankle': 'RightFoot', 'R_Foot': 'RightToes',
}
# Fingers, where SMPL-X's "Pinky" is SJS's "Little" and the three phalanges are
# Proximal / Intermediate / Distal in both.
for _side, _sjs_side in (('L', 'Left'), ('R', 'Right')):
    for _src, _dst in (('Thumb', 'Thumb'), ('Index', 'Index'),
                       ('Middle', 'Middle'), ('Ring', 'Ring'),
                       ('Pinky', 'Little')):
        for _n, _phalanx in ((1, 'Proximal'), (2, 'Intermediate'), (3, 'Distal')):
            SMPLX_TO_SJS[f'{_side}_{_src}{_n}'] = f'{_sjs_side}{_dst}{_phalanx}'


def _level(offset: np.ndarray) -> np.ndarray:
    """The same bone, same length, rotated to horizontal.

    Used on the clavicles. See LEVEL_CLAVICLES.
    """
    lateral = float(np.hypot(offset[0], offset[2]))
    if lateral < 1e-9:
        return offset
    length = float(np.linalg.norm(offset))
    return np.array([offset[0], 0.0, offset[2]]) * (length / lateral)


def _load_model(model_path: str, trust_model_pickle: bool = False):
    path = Path(model_path).resolve()
    stat = path.stat()
    return _load_model_file(str(path), stat.st_size, stat.st_mtime_ns, trust_model_pickle)


@lru_cache(maxsize=4)
def _load_model_file(model_path: str, size: int, mtime_ns: int, trust_model_pickle: bool = False):
    """Rest-pose machinery from a SMPL-X body model. Cached: the file is 167 MB.

    Returns `(v_template, shapedirs, J_regressor, parents, names)`.
    """
    with np.load(model_path, allow_pickle=trust_model_pickle) as model:
        v_template = np.asarray(model['v_template'], dtype=np.float64)
        shapedirs = np.asarray(model['shapedirs'], dtype=np.float64)
        j_regressor = np.asarray(model['J_regressor'], dtype=np.float64)

        parents = np.asarray(model['kintree_table'][0], dtype=np.int32).copy()
        parents[0] = -1

        names = list(SMPLX_JOINTS)
        if 'joint2num' in model.files:
            # joint2num maps name -> index; invert it back into index order.
            try:
                declared = model['joint2num'].item()
            except ValueError as exc:
                if trust_model_pickle:
                    raise
                raise ValueError(
                    'Could not read the model joint order without pickle. Only for a '
                    'verified trusted legacy model, set trust_model_pickle=True. '
                    'Loading pickle may execute arbitrary code.'
                ) from exc
            names = [n for n, _ in sorted(declared.items(), key=lambda kv: kv[1])]

    if len(names) != len(parents):
        raise ValueError(
            f'{model_path}: {len(names)} joint names for {len(parents)} joints'
        )
    return v_template, shapedirs, j_regressor, parents, tuple(names)


class SmplxParser(BaseParser):
    """Base for corpora distributed as SMPL-X parameters.

    Subclasses set `DATASET_NAME`; the format handling is all here.
    """

    SJS_MAPPING: ClassVar[dict[str, str]] = SMPLX_TO_SJS
    HAS_HANDS: ClassVar[bool] = True

    # SMPL-X is metres already.
    UNIT_SCALE_TO_METRES: ClassVar[float] = 1.0

    # Right-handed with the character's left at +X, same as BVH; SJS follows
    # Unity and puts it at -X. Measured on the neutral model, not assumed.
    SOURCE_BASIS_MIRROR: ClassVar[tuple[float, float, float]] = (-1.0, 1.0, 1.0)

    # Align clavicles with the template without changing their lengths.
    LEVEL_CLAVICLES: ClassVar[bool] = True

    def __init__(self, *args, model_path: str | Path | None = None,
                 trust_model_pickle: bool = False, **kwargs):
        """Enable trust_model_pickle only for verified legacy model files.

        Pickles may run arbitrary code. Motion files always use numeric loading.
        """
        if not isinstance(trust_model_pickle, bool):
            raise TypeError('trust_model_pickle must be a boolean')
        self.trust_model_pickle = trust_model_pickle
        super().__init__(*args, **kwargs)
        path = model_path or os.environ.get('OMNIMO_SMPLX_MODEL')
        if not path:
            raise ValueError(
                'SMPL-X motion cannot be read without the body model: joint '
                'positions are a function of `betas` and are not in the take '
                'files. Pass model_path=..., or set OMNIMO_SMPLX_MODEL. The '
                'model is licensed separately and is not shipped with OmniMo '
                '(https://smpl-x.is.tue.mpg.de); SMPLX_NEUTRAL_2020.npz is '
                'enough for a neutral-gender corpus.'
            )
        self.model_path = str(Path(path))
        if not Path(self.model_path).is_file():
            raise FileNotFoundError(f'SMPL-X model not found: {self.model_path}')

        # Keyed on the exact bytes of `betas`, not on which take asked: a
        # rest skeleton is a pure function of shape, and shape repeats far
        # more than takes do. Embody 3D shares one beta per (participant,
        # session) -- 235 distinct values over 26,767 takes -- so a parser
        # instance that lives for one participant's whole build (every
        # builder here constructs one per group) would otherwise redo the
        # same `J_regressor @ (v_template + shapedirs @ betas)` and
        # `Skeleton.from_hierarchy` up to hundreds of times over. Safe to
        # share the resulting Skeleton across takes: nothing downstream
        # mutates one (`tree.py`'s own `Group.skeleton` already reuses a
        # single instance across a whole group's takes on the read side).
        self._rest_skeleton_cache: dict[tuple[str, int, int, bool, bytes], Skeleton] = {}
        self._finger_endpoint_cache: dict[
            tuple[str, int, int, bytes], dict[str, FingerEndpoint]] = {}

    def _finger_direction_endpoints(
        self, raw: RawMotion, source_path: Path,
    ) -> dict[str, FingerEndpoint]:
        """Shape-dependent declared mesh tips; no extra observed motion joints."""
        value = raw.metadata.get('betas')
        betas = np.asarray(value if value is not None else [], dtype=np.float64)
        stat = Path(self.model_path).stat()
        key = (self.model_path, stat.st_size, stat.st_mtime_ns, betas.tobytes())
        cached = self._finger_endpoint_cache.get(key)
        if cached is not None:
            return cached
        template, shapedirs, _, _, names = _load_model(self.model_path, self.trust_model_pickle)
        if len(template) != 10475:
            raise ValueError('Finger endpoints require the10475-vertex SMPL-X topology')
        joints = self.rest_joints(betas)
        mapping = {v: k for k, v in self.SJS_MAPPING.items()}
        usable = min(len(betas), shapedirs.shape[2])
        result = {}
        for name, vertex in _FINGERTIP_VERTICES.items():
            point = template[vertex].astype(np.float64).copy()
            if usable:
                point += shapedirs[vertex, :, :usable] @ betas[:usable]
            direction = point - joints[names.index(mapping[name])]
            result[name] = FingerEndpoint(direction, f'SMPL-X-model-vertex:{vertex}')
        self._finger_endpoint_cache[key] = result
        return result

    def _cache_options(self):
        return {**super()._cache_options(), 'trust_model_pickle': self.trust_model_pickle}

    def _cache_dependencies(self, source: Path) -> dict[str, Path]:
        return {**super()._cache_dependencies(source), 'body_model': Path(self.model_path)}

    # ------------------------------------------------------------------
    def rest_joints(self, betas: np.ndarray | None) -> np.ndarray:
        """(55, 3) rest joint positions for one body shape, in metres."""
        v_template, shapedirs, j_regressor, _, _ = _load_model(self.model_path, self.trust_model_pickle)
        vertices = v_template
        if betas is not None and len(betas):
            usable = min(len(betas), shapedirs.shape[2])
            vertices = vertices + shapedirs[:, :, :usable] @ betas[:usable]
        return j_regressor @ vertices

    def rest_skeleton(self, betas: np.ndarray | None) -> Skeleton:
        """The subject's own rest skeleton, as a Skeleton.

        Computed once per distinct `betas` and cached, not once per corpus:
        `betas` move stature by around 10 cm, and the rest *directions* are
        what the alignment fit reads, so the skeleton still has to be this
        subject's -- but "this subject's" repeats across every take that
        shares a body shape, which is the common case, not the rare one.
        """
        model_path = Path(self.model_path).resolve()
        stat = model_path.stat()
        key = (None if betas is None else
               (str(model_path), stat.st_size, stat.st_mtime_ns,
                bool(self.LEVEL_CLAVICLES), betas.tobytes()))
        if key is not None and key in self._rest_skeleton_cache:
            return self._rest_skeleton_cache[key]

        _, _, _, parents, names = _load_model(self.model_path, self.trust_model_pickle)
        joints = self.rest_joints(betas)

        specs = []
        for index, name in enumerate(names):
            parent = int(parents[index])
            offset = (joints[index] - joints[parent]) if parent >= 0 \
                else np.zeros(3)
            if self.LEVEL_CLAVICLES and name in ('L_Shoulder', 'R_Shoulder'):
                offset = _level(offset)
            specs.append((name,
                          names[parent] if parent >= 0 else None,
                          offset.astype(np.float32)))
        skeleton = Skeleton.from_hierarchy(specs)

        if key is not None:
            self._rest_skeleton_cache[key] = skeleton
        return skeleton

    # ------------------------------------------------------------------
    def parse_raw(self, path: Path) -> RawMotion:
        with np.load(path, allow_pickle=False) as take:
            poses = np.asarray(take['poses'], dtype=np.float64)
            betas = np.asarray(take['betas'], dtype=np.float64) \
                if 'betas' in take else None
            trans = np.asarray(take['trans'], dtype=np.float64) \
                if 'trans' in take else None
            fps = float(take['mocap_frame_rate']) \
                if 'mocap_frame_rate' in take else 30.0
            gender = str(take['gender']) if 'gender' in take else 'neutral'

        return self._assemble(
            poses, betas, trans, fps, gender=gender, label=path.name,
            sequence_id=path.stem,
        )

    # ------------------------------------------------------------------
    def _assemble(
        self,
        poses: np.ndarray,
        betas: np.ndarray | None,
        trans: np.ndarray | None,
        fps: float,
        *,
        label: str,
        sequence_id: str,
        subject_id: str | None = None,
        gender: str = 'neutral',
        source_format: str = 'smplx',
    ) -> RawMotion:
        """Build a `RawMotion` from decoded SMPL-X parameter arrays.

        The shared tail of every SMPL-X parser: given `poses` (T, 165)
        axis-angle, this is the same whether the 165 columns came from one
        npz's `poses` member (BEAT2) or were assembled from several separate
        `.npy` files (Embody 3D, which ships one array per feature rather
        than one array per take). `label` is only for error messages, so it
        can be a filename or, for a parser with no single file, a
        `capture/participant` pair.
        """
        _, _, _, parents, names = _load_model(self.model_path, self.trust_model_pickle)
        num_joints = len(parents)

        if poses.ndim != 2 or poses.shape[1] != num_joints * 3:
            raise ValueError(
                f'{label}: poses is {poses.shape}, expected (T, '
                f'{num_joints * 3}) for {num_joints} axis-angle joints. A file '
                f'storing hand pose as PCA coefficients would land here.'
            )

        frames = poses.shape[0]
        skeleton = self.rest_skeleton(betas)

        # Axis-angle -> rotation matrices, one scipy call for the whole take.
        rotations = Rotation.from_rotvec(
            poses.reshape(frames * num_joints, 3)
        ).as_matrix().reshape(frames, num_joints, 3, 3)

        # Static offsets every frame, with the root row carrying the
        # trajectory. SMPL places the pelvis at J[0] and adds `trans` to the
        # whole body, so the pelvis in world space is J[0] + trans -- and
        # forgetting J[0] drops the character to the floor by about 35 cm.
        translations = np.tile(skeleton.offsets().astype(np.float32),
                               (frames, 1, 1))
        root_rest = self.rest_joints(betas)[0]
        translations[:, 0] = (
            (root_rest + trans) if trans is not None
            else np.tile(root_rest, (frames, 1))
        ).astype(np.float32)

        return RawMotion(
            fps=fps,
            source_skeleton=skeleton,
            local_rotations=rotations.astype(np.float32),
            local_translations=translations,
            has_hands=self.HAS_HANDS,
            metadata={
                'subject_id': subject_id,
                'sequence_id': sequence_id,
                'gender': gender,
                'source_format': source_format,
                'betas': betas.tolist() if betas is not None else None,
            },
        )
