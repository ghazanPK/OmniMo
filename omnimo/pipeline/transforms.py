"""
omnimo/pipeline/transforms.py

Transform protocol and all built-in pipeline transforms.

All transforms follow the same contract:
    fit(clips)              → self          (learn statistics if needed)
    transform(clips)        → list[clip]    (apply transform)
    fit_transform(clips)    → list[clip]    (fit then transform)
    inverse_transform(clips)→ list[clip]    (undo transform, where defined)

Writing a custom transform
--------------------------
    class MyTransform:
        def fit(self, clips: list[MotionClip]) -> MyTransform:
            return self

        def transform(self, clips: list[MotionClip]) -> list[MotionClip]:
            return [self._apply(c) for c in clips]

        def fit_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
            return self.fit(clips).transform(clips)

        def inverse_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
            raise NotImplementedError('MyTransform is not invertible.')

        def _apply(self, clip: MotionClip) -> MotionClip:
            ...
"""

from __future__ import annotations

import math
from copy import copy
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import yaml

from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core._rotation_utils import rotmat_from, rotmat_to
from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.sjs import SJS_YAML

# ---------------------------------------------------------------------------
# Transform protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class Transform(Protocol):
    """Duck-type protocol for all pipeline transforms.

    Any class implementing these four methods is a valid Transform.
    No inheritance required — implement the protocol and plug it in.
    """

    def fit(self, clips: list[MotionClip]) -> Transform: ...
    def transform(self, clips: list[MotionClip]) -> list[MotionClip]: ...
    def fit_transform(self, clips: list[MotionClip]) -> list[MotionClip]: ...
    def inverse_transform(self, clips: list[MotionClip]) -> list[MotionClip]: ...


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class Pipeline:
    """Compose a sequence of transforms into a single Transform.

    A RepresentationConverter emits arrays. Follow it only with array
    transforms such as Standardizer. For reversible conversion use the
    ToArray and StandardScaler pair from omnimo.pipeline.preprocessing.

    Example
    -------
    >>> pipeline = Pipeline([
    ...     ('select',    JointSelector('upper_body')),
    ...     ('coords',    CoordinateTransform('root_relative', root_joint='Neck')),
    ...     ('bone_norm', BoneLengthNormalizer()),
    ...     ('fps',       FpsResampler(target_fps=30)),
    ...     ('window',    Windower(window_size=120, stride=60)),
    ...     ('repr',      RepresentationConverter('sixd')),
    ... ])
    >>> arrays = pipeline.fit_transform(clips)      # list of (120, 14*9) float32
    """

    def __init__(self, steps: list[tuple[str, Transform]]) -> None:
        self.steps = steps

    def fit(self, clips: list[MotionClip], y=None) -> Pipeline:
        self.fit_transform(clips, y)
        return self

    def transform(self, clips):
        return self._run(clips, fit=False)

    def fit_transform(self, clips: list[MotionClip], y=None):
        return self._run(clips, fit=True)

    def _run(self, clips, *, fit: bool):
        for name, transform in self.steps:
            if clips and isinstance(clips[0], np.ndarray) and isinstance(
                transform, (JointSelector, CoordinateTransform, BoneLengthNormalizer,
                            FpsResampler, Windower, RepresentationConverter)
            ):
                raise TypeError(
                    f"Pipeline step '{name}' expects MotionClip inputs. Move it before "
                    "the last step that converted clips to arrays."
                )
            if fit:
                transform.fit(clips)
            clips = transform.transform(clips)
        return clips

    def inverse_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        for _, transform in reversed(self.steps):
            clips = transform.inverse_transform(clips)
        return clips

    def __repr__(self) -> str:
        step_names = ' → '.join(name for name, _ in self.steps)
        return f'Pipeline([{step_names}])'


# ---------------------------------------------------------------------------
# 1 · JointSelector
# ---------------------------------------------------------------------------

# Presets live in sjs/unity_humanoid.yaml, next to the skeleton they subset.
# This dict used to be a hand-maintained mirror of that file, and it drifted:
# full_body existed only in the YAML. The file is the single source of truth
# now, for the same reason the version string moved into omnimo/__init__.py.
with open(SJS_YAML, encoding='utf-8') as _f:
    PRESETS: dict[str, list[str]] = {
        name: list(joints)
        for name, joints in yaml.safe_load(_f)['presets'].items()
    }


class JointSelector:
    """Select a subset of joints from each clip.

    Prunes the Skeleton to the subset and slices pose/position arrays.
    The parent-child hierarchy is preserved within the subset: a joint whose
    parent is dropped is re-parented to its nearest kept ancestor. Its offset
    and local rotation are *not* re-expressed against that ancestor, so a
    subset with such gaps is fine as features but wrong under forward
    kinematics — `RepresentationConverter.decode` without positions, or
    `to_bvh` — when intermediate joints are missing.

    Parameters
    ----------
    joints : list[str] | str
        Joint names to keep, or a preset name:
        'upper_body', 'spine', 'lower_body', 'hands', 'full_body'

    Example
    -------
    >>> sel = JointSelector('upper_body')
    >>> upper = sel.transform([clip])[0]
    >>> upper.num_joints
    14
    """

    def __init__(self, joints: list[str] | str) -> None:
        # The preset name when built from one, None when given an explicit
        # list. Declared here because both branches below assign it.
        self.preset: str | None
        if isinstance(joints, str):
            if joints not in PRESETS:
                raise ValueError(
                    f'Unknown preset {joints!r}. '
                    f'Available: {list(PRESETS.keys())}'
                )
            self.joint_names = PRESETS[joints]
            self.preset      = joints
        else:
            self.joint_names = joints
            self.preset      = None

    def fit(self, clips: list[MotionClip]) -> JointSelector:
        return self

    def transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        return [self._apply(c) for c in clips]

    def fit_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        return self.transform(clips)

    def inverse_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        raise NotImplementedError(
            'JointSelector is not invertible — discarded joints cannot be recovered.'
        )

    def _apply(self, clip: MotionClip) -> MotionClip:
        new_skel = clip.skeleton.subset(self.joint_names)
        old_indices = [
            clip.skeleton.joint(name).index
            for name in [j.name for j in new_skel.joint_list]
        ]
        new_poses     = clip.poses[:, old_indices, :, :]   # (T, J', 3, 3)
        new_positions = clip.positions[:, old_indices, :]  # (T, J', 3)

        meta = copy(clip.metadata)
        meta.joints_selected = [j.name for j in new_skel.joint_list]

        return MotionClip(
            skeleton=new_skel,
            poses=new_poses,
            positions=new_positions,
            fps=clip.fps,
            metadata=meta,
        )


# ---------------------------------------------------------------------------
# 2 · CoordinateTransform
# ---------------------------------------------------------------------------

class CoordinateTransform:
    """Transform joint positions into a chosen coordinate space.

    Modes
    -----
    'world'         — positions as computed by FK. No change if already world.
    'local'         — each joint relative to its parent. Useful for rotation analysis.
    'root_relative' — all joints relative to a chosen root joint (e.g. 'Neck').
                      This is the mode used for gesture research normalization.

    Parameters
    ----------
    space      : coordinate space to transform into
    root_joint : required when space='root_relative'

    Example
    -------
    >>> ct = CoordinateTransform('root_relative', root_joint='Neck')
    >>> local_clip = ct.transform([clip])[0]
    # Now positions[:, j, :] is the position of joint j relative to Neck
    """

    def __init__(
        self,
        space:      Literal['world', 'local', 'root_relative'],
        root_joint: str | None = None,
    ) -> None:
        if space == 'root_relative' and root_joint is None:
            raise ValueError("root_joint must be specified when space='root_relative'")
        self.space      = space
        self.root_joint = root_joint

    def fit(self, clips: list[MotionClip]) -> CoordinateTransform:
        return self

    def transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        return [self._apply(c) for c in clips]

    def fit_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        return self.transform(clips)

    def inverse_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        """Reconstruct world positions from the corresponding forward step."""
        return [self._invert(c) for c in clips]

    def _apply(self, clip: MotionClip) -> MotionClip:
        if clip.metadata.coordinate_space != 'world':
            raise ValueError('CoordinateTransform requires world positions. Invert the previous step first.')
        if self.space not in ('world', 'local', 'root_relative'):
            raise ValueError('Choose world, local or root_relative')
        pos = clip.positions.copy()   # (T, J, 3)

        if self.space == 'world':
            new_pos = pos

        elif self.space == 'local':
            new_pos = np.zeros_like(pos)
            for joint in clip.skeleton.joint_list:
                j = joint.index
                # is_root() is exactly `parent is None`; testing the parent
                # directly is what lets the else-branch use it.
                if joint.parent is None:
                    new_pos[:, j, :] = pos[:, j, :]
                else:
                    p = joint.parent.index
                    new_pos[:, j, :] = pos[:, j, :] - pos[:, p, :]

        elif self.space == 'root_relative':
            assert self.root_joint is not None   # __init__ rejects the pair
            ref_joint = clip.skeleton.joint(self.root_joint)
            ref_pos   = pos[:, ref_joint.index, :]   # (T, 3)
            new_pos   = pos - ref_pos[:, np.newaxis, :]  # broadcast over J

        meta = copy(clip.metadata)
        meta.coordinate_space = self.space
        meta.root_joint       = self.root_joint
        meta.tags = clip.metadata.tags.copy()
        if self.space == 'root_relative':
            meta.tags['_ref_trajectory'] = ref_pos.copy()

        return MotionClip(
            skeleton=clip.skeleton,
            poses=clip.poses,
            positions=new_pos,
            fps=clip.fps,
            metadata=meta,
        )

    def _invert(self, clip: MotionClip) -> MotionClip:
        if clip.metadata.coordinate_space != self.space or (
            self.space == 'root_relative' and clip.metadata.root_joint != self.root_joint
        ):
            raise ValueError('Use the coordinate transform that produced this clip.')
        new_pos = clip.positions.copy()
        meta = copy(clip.metadata)
        meta.tags = clip.metadata.tags.copy()
        if self.space == 'local':
            # The root already holds world XYZ. Parents precede children.
            for joint in clip.skeleton.joint_list:
                if joint.parent is not None:
                    new_pos[:, joint.index] += new_pos[:, joint.parent.index]
        elif self.space == 'root_relative':
            ref = meta.tags.pop('_ref_trajectory', None)
            if ref is None or np.shape(ref) != (len(clip), 3):
                raise ValueError('Missing or mismatched reference trajectory. Keep the original clip timing.')
            new_pos += np.asarray(ref)[:, None, :]
        meta.coordinate_space = 'world'
        meta.root_joint = None
        return MotionClip(
            skeleton=clip.skeleton,
            poses=clip.poses,
            positions=new_pos,
            fps=clip.fps,
            metadata=meta,
        )


# ---------------------------------------------------------------------------
# 3 · BoneLengthNormalizer
# ---------------------------------------------------------------------------

class BoneLengthNormalizer:
    """Normalize bone lengths to a reference skeleton.

    All bone segment lengths are scaled to match the reference.
    Rotations are unchanged — only positions are affected.

    Normalization reduces variation in body proportions. It does not
    anonymize motion or metadata.

    Parameters
    ----------
    reference : 'unity_mannequin' | str | Path
        'unity_mannequin' → the bundled Unity mannequin proportions, which are
                            the rest offsets already declared in
                            sjs/unity_humanoid.yaml. There is deliberately no
                            separate unity_mannequin.yaml: it would have to
                            repeat all 52 joints and their published indices,
                            and any drift between the two files would silently
                            produce a reference skeleton that no longer lines
                            up with the clips being normalised.
        str/Path          → path to a custom reference YAML. Copy
                            sjs/unity_humanoid.yaml, change the offsets, and
                            leave the names, parents and indices alone.

    Example
    -------
    >>> bn = BoneLengthNormalizer()                     # Unity default
    >>> bn = BoneLengthNormalizer('my_reference.yaml')  # custom

    >>> # Same .omni, two different bone length spaces:
    >>> clips_unity    = Pipeline([('bn', BoneLengthNormalizer())]).transform(clips)
    >>> clips_custom   = Pipeline([('bn', BoneLengthNormalizer('custom.yaml'))]).transform(clips)
    """

    def __init__(self, reference: str | Path = 'unity_mannequin') -> None:
        self.reference      = reference
        self._ref_lengths: dict[str, float] | None = None

    def fit(self, clips: list[MotionClip]) -> BoneLengthNormalizer:
        self._ref_lengths = self._load_reference_lengths(clips[0].skeleton)
        return self

    def transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        if self._ref_lengths is None:
            raise RuntimeError('Call fit() before transform().')
        return [self._apply(c) for c in clips]

    def fit_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        return self.fit(clips).transform(clips)

    def inverse_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        """Restore the mean bone lengths stored in metadata."""
        return [self._invert(c) for c in clips]

    def _load_reference_lengths(self, skeleton: Skeleton) -> dict[str, float]:
        """Return {joint_name: bone_length} from the reference skeleton.

        Bone length is the norm of a joint's rest offset from its parent, so
        the reference only has to be a skeleton YAML — no motion needed.
        """
        ref_path = NAMED_REFERENCE_SKELETONS.get(str(self.reference))
        if ref_path is None:
            ref_path = Path(self.reference)
            if not ref_path.exists():
                raise FileNotFoundError(
                    f'Reference skeleton {self.reference!r} not found. Pass a path to a '
                    f'skeleton YAML, or one of the built-in names: '
                    f'{sorted(NAMED_REFERENCE_SKELETONS)}.'
                )
        ref_skel = Skeleton.from_yaml(ref_path)
        return {
            child.name: float(np.linalg.norm(child.offset))
            for _, child in ref_skel.bones()
        }

    def _apply(self, clip: MotionClip) -> MotionClip:
        # transform() refuses to run before fit(), so the reference table is
        # populated by the time this is reached.
        assert self._ref_lengths is not None
        new_pos = clip.positions.copy()   # (T, J, 3)

        # Store original lengths for inversion
        original_lengths = {}

        for parent_j, child_j in clip.skeleton.bones():
            if child_j.name not in self._ref_lengths:
                continue

            ref_len = self._ref_lengths[child_j.name]
            pi, ci  = parent_j.index, child_j.index

            bone_vec = new_pos[:, ci, :] - new_pos[:, pi, :]   # (T, 3)
            cur_len  = np.linalg.norm(bone_vec, axis=-1, keepdims=True)  # (T,1)

            # Avoid division by zero for degenerate bones
            safe_len = np.where(cur_len > 1e-6, cur_len, 1.0)
            original_lengths[child_j.name] = float(cur_len.mean())

            scale = ref_len / safe_len  # (T, 1)
            new_pos[:, ci, :] = new_pos[:, pi, :] + bone_vec * scale

        meta = copy(clip.metadata)
        meta.bone_length_normalized       = True
        meta.reference_skeleton           = str(self.reference)
        meta.tags['_original_bone_lengths'] = original_lengths

        return MotionClip(
            skeleton=clip.skeleton,
            poses=clip.poses,
            positions=new_pos,
            fps=clip.fps,
            metadata=meta,
        )

    def _invert(self, clip: MotionClip) -> MotionClip:
        orig = clip.metadata.tags.get('_original_bone_lengths', {})
        if not orig:
            raise ValueError('Cannot invert: original bone lengths not found in metadata.')

        new_pos = clip.positions.copy()
        for parent_j, child_j in clip.skeleton.bones():
            if child_j.name not in orig:
                continue
            pi, ci   = parent_j.index, child_j.index
            orig_len = orig[child_j.name]
            bone_vec = new_pos[:, ci, :] - new_pos[:, pi, :]
            cur_len  = np.linalg.norm(bone_vec, axis=-1, keepdims=True)
            safe_len = np.where(cur_len > 1e-6, cur_len, 1.0)
            new_pos[:, ci, :] = new_pos[:, pi, :] + bone_vec * (orig_len / safe_len)

        meta = copy(clip.metadata)
        meta.bone_length_normalized = False
        return MotionClip(clip.skeleton, clip.poses, new_pos, clip.fps, meta)

    # Called by BaseParser when bone_length_normalize=True
    def _normalize_arrays(
        self,
        poses:     np.ndarray,
        positions: np.ndarray,
        skeleton:  Skeleton,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Low-level entry point for BaseParser internal use."""
        tmp = MotionClip(
            skeleton=skeleton,
            poses=poses,
            positions=positions,
            fps=1.0,
            metadata=MotionMetadata(source_format='_internal'),
        )
        self._ref_lengths = self._load_reference_lengths(skeleton)
        result = self._apply(tmp)
        return result.poses, result.positions


# ---------------------------------------------------------------------------
# 4 · RepresentationConverter
# ---------------------------------------------------------------------------

# Features per joint that each rotation format occupies in the emitted array.
# 'rotmat' is 9 because the (3, 3) block is flattened onto the feature axis;
# None means the array carries no rotations at all.
ROTATION_WIDTH: dict[str | None, int] = {
    'rotmat': 9, 'quat': 4, 'sixd': 6, 'axis_angle': 3, 'euler': 3, None: 0,
}


class RepresentationConverter:
    """Convert rotation representation and choose which channels to output.

    This is the last transform before the data leaves as arrays.
    It does not return MotionClips — it returns numpy arrays. `decode` is the
    way back: one array plus a clip from the same pipeline stage gives a
    MotionClip again, which is how a model's output reaches `to_bvh`.

    Parameters
    ----------
    rotation : output rotation format
        'rotmat'     → (T, J, 9)      rotation matrices, flattened (lossless)
        'quat'       → (T, J, 4)      quaternion [x,y,z,w]
        'sixd'       → (T, J, 6)      first 2 columns of rotmat (continuous, recommended for DL)
        'axis_angle' → (T, J, 3)      rotation vector
        'euler'      → (T, J, 3)      Euler angles ZXY order (for BVH export only)
        None         → skip rotations

    include_positions : include joint positions in output (+3 per joint)
    include_velocity  : include per-joint velocity (+3 per joint; finite
                        difference on positions)
    layout : 'TJD' → (T, J, d) | 'T_flat' → (T, J*d)

    Per joint the features are laid out in that order — rotation, then
    positions, then velocity — so with the defaults ('sixd', positions, no
    velocity, 'T_flat') a 14-joint clip becomes (T, 14*9).
    """

    def __init__(
        self,
        rotation:          Literal['rotmat','quat','sixd','axis_angle','euler'] | None = 'sixd',
        include_positions: bool = True,
        include_velocity:  bool = False,
        layout:            Literal['TJD', 'T_flat'] = 'T_flat',
    ) -> None:
        self.rotation          = rotation
        self.include_positions = include_positions
        self.include_velocity  = include_velocity
        self.layout            = layout

    def fit(self, clips: list[MotionClip]) -> RepresentationConverter:
        return self

    def transform(self, clips: list[MotionClip]) -> list[np.ndarray]:
        return [self._apply(c) for c in clips]

    def fit_transform(self, clips: list[MotionClip]) -> list[np.ndarray]:
        return self.transform(clips)

    def inverse_transform(self, data: list[np.ndarray]) -> list[MotionClip]:
        raise NotImplementedError(
            'RepresentationConverter.inverse_transform is not available: the '
            'arrays it emits carry no skeleton, fps or metadata to rebuild a '
            'MotionClip from. Decode one array at a time with '
            'converter.decode(array, clip), passing any MotionClip from the '
            'same pipeline stage.'
        )

    def decode(
        self,
        array: np.ndarray,
        clip:  MotionClip,
        root:  np.ndarray | None = None,
    ) -> MotionClip:
        """Turn one array this converter emitted back into a MotionClip.

        The inverse of `transform` for a single array, and the path a model's
        output takes back to `.omni`, the `Visualizer` and `MotionClip.to_bvh`.

        `clip` supplies what the array does not carry: skeleton, fps and
        metadata. Any clip from the same pipeline stage will do — the one that
        was encoded, or a template for generated output — and its frame count
        need not match the array's.

        Rotation reconstruction uses the selected representation. Check for
        nonfinite and degenerate model outputs before decoding.

        Positions come from the array when it carries them, in whatever
        coordinate space they were encoded in. Otherwise they are rebuilt by
        forward kinematics over the skeleton's rest offsets, with the root
        joint following `root` — a (T, 3) world trajectory — or standing at
        the origin when none is given, because the array holds no trajectory
        to recover. Velocity channels are skipped: they are a derivative of
        the positions and hold nothing the positions do not.

        Parameters
        ----------
        array : (T, J*D) for layout 'T_flat', (T, J, D) for 'TJD', where D is
                the per-joint width this converter emits
        clip  : a MotionClip from the same pipeline stage
        root  : (T, 3) root trajectory; only meaningful when the array carries
                no positions
        """
        if self.rotation is None:
            raise ValueError(
                'RepresentationConverter(rotation=None) encodes no rotations, '
                'so there is nothing to decode into poses.'
            )
        if root is not None and self.include_positions:
            raise ValueError(
                'root places the skeleton when the array carries no positions; '
                'this converter includes them, so the root is already there.'
            )

        J      = clip.num_joints
        d_rot  = ROTATION_WIDTH[self.rotation]
        width  = d_rot + 3 * self.include_positions + 3 * self.include_velocity
        values = np.asarray(array, dtype=np.float32)

        # Both layouts are brought to (T, J, width), so the column arithmetic
        # below is written once. The check is against the trailing shape only:
        # T is whatever the array says.
        expected = (J * width,) if self.layout == 'T_flat' else (J, width)
        if values.shape[1:] != expected:
            trailing = ', '.join(str(n) for n in expected)
            raise ValueError(
                f'decode expected an array of shape (T, {trailing}) for {self!r} '
                f'over {J} joints, got {values.shape}. '
                f'Is `clip` from the same pipeline stage as the array?'
            )
        T      = values.shape[0]
        values = values.reshape(T, J, width)

        rot = values[..., :d_rot]                                  # (T, J, d_rot)
        if self.rotation == 'rotmat':
            rot = rot.reshape(T, J, 3, 3)                          # undo _apply's flatten
        poses = rotmat_from(rot, self.rotation)                    # (T, J, 3, 3)

        meta = copy(clip.metadata)
        if self.include_positions:
            positions = np.ascontiguousarray(values[..., d_rot:d_rot + 3])
        else:
            skel = clip.skeleton
            translations = static_offsets_to_translations(skel.offsets(), T)
            if root is not None:
                translations[:, skel.root.index] = np.asarray(root, dtype=np.float32)
            positions, _ = forward_kinematics(poses, translations, skel.parent_indices())
            meta.coordinate_space = 'world'
            meta.root_joint       = None

        return MotionClip(
            skeleton=clip.skeleton,
            poses=poses,
            positions=positions,
            fps=clip.fps,
            metadata=meta,
        )

    def __repr__(self) -> str:
        return (f'RepresentationConverter(rotation={self.rotation!r}, '
                f'include_positions={self.include_positions}, '
                f'include_velocity={self.include_velocity}, '
                f'layout={self.layout!r})')

    def _apply(self, clip: MotionClip) -> np.ndarray:
        T, J = clip.num_frames, clip.num_joints
        parts: list[np.ndarray] = []

        if self.rotation is not None:
            rot = rotmat_to(clip.poses, self.rotation)         # (T, J, d_r)
            if rot.ndim == 4:                                  # rotmat special case
                rot = rot.reshape(T, J, -1)
            parts.append(rot)

        if self.include_positions:
            parts.append(clip.positions)                       # (T, J, 3)

        if self.include_velocity:
            vel = np.diff(clip.positions, axis=0, prepend=clip.positions[:1])
            parts.append(vel)                                  # (T, J, 3)

        # Stack along feature axis → (T, J, total_d)
        out = np.concatenate(parts, axis=-1)

        if self.layout == 'T_flat':
            out = out.reshape(T, -1)

        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 5 · FpsResampler
# ---------------------------------------------------------------------------

def resampled_length(num_frames: int, source_fps: float, target_fps: float) -> int:
    """How many frames `FpsResampler` will produce, without resampling.

    The single source of truth for the output length, so that a caller which
    must preallocate — a dataset build concatenating thousands of takes into
    one array — cannot disagree with the resampler by a frame.

    Equal rates preserve every source frame, matching the resampler's identity
    path. Otherwise the samples are the times `k / target_fps` strictly inside
    the clip's span `[0, (T-1)/source_fps]`, so the count is
    `ceil((T-1) * target / source)`. Integer arithmetic is used whenever the
    ratio is a whole number, because in floating point a clip whose length is
    an exact multiple of the ratio lands a few ulps either side of the
    boundary and rounds inconsistently.
    """
    if num_frames <= 1 or source_fps == target_fps:
        return num_frames
    ratio = source_fps / target_fps
    if ratio > 1 and float(ratio).is_integer():
        step = int(ratio)
        return -(-(num_frames - 1) // step)              # ceil division
    return math.ceil((num_frames - 1) * target_fps / source_fps)


def _slerp_all_joints(
    poses: np.ndarray,
    t_old: np.ndarray,
    t_new: np.ndarray,
) -> np.ndarray:
    """SLERP every joint's rotations in one batched pass, for the
    non-integer-ratio path (`FpsResampler._apply`'s fast path handles the
    integer case separately and never reaches here).

    Gather the two bracketing source frames for each sample and interpolate
    on the shortest rotation path with SciPy rotation vectors. This avoids
    converting unused source frames during downsampling.

    poses : (T_old, J, 3, 3) rotation matrices
    t_old : (T_old,)  strictly increasing sample times, seconds
    t_new : (T_new,)  query times, within [t_old[0], t_old[-1]]
    returns (T_new, J, 3, 3) float32
    """
    from scipy.spatial.transform import Rotation

    T_old, J = poses.shape[:2]
    if T_old < 2:
        # Stated separately from the domain check below because that one
        # cannot describe this case honestly: with a single source frame
        # t_old is one point, so *every* query time is simultaneously inside
        # and outside [t_old[0], t_old[-1]] and the message would blame the
        # query for a clip that has no interval to query. FpsResampler
        # returns such a clip unresampled and never reaches here.
        raise ValueError(
            f'_slerp_all_joints needs at least two source frames to '
            f'interpolate between; got {T_old}.'
        )

    # Which source interval [t_old[k], t_old[k+1]] each query time falls in,
    # and how far across it -- the same for every joint, since every joint
    # queries the same t_old/t_new, so this is computed once rather than J
    # times. Mirrors Slerp.__call__'s own searchsorted: side='left' leaves
    # a query exactly at t_old[0] one short (-1), hence the explicit fixup.
    ind = np.searchsorted(t_old, t_new, side='left') - 1
    ind[t_new == t_old[0]] = 0
    if np.any((ind < 0) | (ind > T_old - 2)):
        raise ValueError(
            't_new falls outside the interpolation domain of t_old -- '
            'every query time must lie within [t_old[0], t_old[-1]].'
        )
    alpha = (t_new - t_old[ind]) / (t_old[ind + 1] - t_old[ind])   # (T_new,)

    start_mats = poses[ind]        # (T_new, J, 3, 3) -- plain gather, no maths yet
    end_mats   = poses[ind + 1]    # (T_new, J, 3, 3)

    # One matrix -> quaternion conversion for every gathered frame, start
    # and end together so this is a single scipy call rather than two.
    T_new = len(t_new)
    n     = T_new * J
    both  = np.concatenate([start_mats, end_mats], axis=0).reshape(2 * n, 3, 3)
    rot   = Rotation.from_matrix(both)
    start, end = rot[:n], rot[n:]

    step  = (start.inv() * end).as_rotvec()   # (n, 3) logmap of start -> end
    frac  = np.repeat(alpha, J)[:, None]      # (n, 1) each frame's alpha, per joint
    delta = Rotation.from_rotvec(step * frac)
    result = start * delta

    return result.as_matrix().reshape(T_new, J, 3, 3).astype(np.float32)


class FpsResampler:
    """Resample a clip to a target frame rate.

    Uses SLERP for rotations and linear interpolation for positions.
    Preserves the original fps in metadata.fps_original.

    Example
    -------
    >>> resampler = FpsResampler(target_fps=30)
    >>> clips_30  = resampler.transform(clips_60)
    """

    def __init__(self, target_fps: float) -> None:
        self.target_fps = target_fps

    def fit(self, clips: list[MotionClip]) -> FpsResampler:
        return self

    def transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        return [self._apply(c) for c in clips]

    def fit_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        return self.transform(clips)

    def inverse_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        raise NotImplementedError('FpsResampler inversion is lossy and not supported.')

    def _apply(self, clip: MotionClip) -> MotionClip:
        if clip.fps == self.target_fps:
            return clip

        T_old  = clip.num_frames

        # Fewer than two frames is not a short clip; it is no interval at all.
        # `t_old` is a single point (or empty), so there is nothing to
        # interpolate *across* and the only thing resampling can do is relabel
        # the rate. `resampled_length` already says exactly that — its own
        # `num_frames <= 1` guard returns `num_frames` — and the two must
        # agree, because a build preallocates from the formula and then
        # appends whatever the resampler returns.
        if T_old <= 1:
            meta = copy(clip.metadata)
            meta.fps_original = clip.fps
            return MotionClip(
                skeleton=clip.skeleton,
                poses=clip.poses,
                positions=clip.positions,
                fps=self.target_fps,
                metadata=meta,
            )

        t_old  = np.arange(T_old) / clip.fps
        T_new  = resampled_length(T_old, clip.fps, self.target_fps)
        # Sample times built from the count rather than np.arange's stop
        # condition. `arange(0, stop, step)` decides its own length in floating
        # point, so when the clip is an exact multiple of the ratio it may or
        # may not emit a final frame depending on rounding a few ulps either
        # way. That is a coin flip in the output length, and anything that
        # preallocates from a predicted length — a dataset build concatenating
        # thousands of takes — would misalign every annotation after the first
        # disagreement. Clamped because the last time must stay inside the
        # interpolation domain.
        t_new  = np.minimum(np.arange(T_new) / self.target_fps, t_old[-1])
        J      = clip.num_joints

        # Integer downsampling: every requested time already *is* a source
        # frame time, so SLERP would interpolate between a keyframe and itself
        # and return it unchanged. Selecting the frames directly is exact
        # rather than exact-to-rounding, and skips both `_slerp_all_joints`
        # and the 3J np.interp calls below entirely — the difference between
        # minutes and milliseconds when resampling a whole corpus 120 -> 30.
        step = clip.fps / self.target_fps
        if step > 1 and float(step).is_integer():
            indices = np.arange(T_new) * int(step)
            meta = copy(clip.metadata)
            meta.fps_original = clip.fps
            meta.tags = meta.tags.copy()
            for key in ('_source_root', '_ref_trajectory', '_native_values'):
                if key in meta.tags:
                    meta.tags[key] = np.asarray(meta.tags[key])[indices]
            return MotionClip(
                skeleton=clip.skeleton,
                poses=clip.poses[indices],
                positions=clip.positions[indices],
                fps=self.target_fps,
                metadata=meta,
            )

        new_poses = _slerp_all_joints(clip.poses, t_old, t_new)

        # Interpolate each coordinate separately to preserve float32 rounding.
        new_positions = np.zeros((T_new, J, 3), dtype=np.float32)
        for j in range(J):
            for k in range(3):
                new_positions[:, j, k] = np.interp(
                    t_new, t_old, clip.positions[:, j, k]
                )

        meta = copy(clip.metadata)
        meta.fps_original = clip.fps

        meta.tags = meta.tags.copy()
        # New samples have no source Euler winding to restore.
        meta.tags.pop('_native_values', None)
        for key in ('_source_root', '_ref_trajectory'):
            if key in meta.tags:
                track = np.asarray(meta.tags[key])
                meta.tags[key] = np.column_stack([
                    np.interp(t_new, t_old, track[:, k]) for k in range(3)
                ]).astype(np.float32)

        return MotionClip(
            skeleton=clip.skeleton,
            poses=new_poses,
            positions=new_positions,
            fps=self.target_fps,
            metadata=meta,
        )


# ---------------------------------------------------------------------------
# 6 · Windower
# ---------------------------------------------------------------------------

class Windower:
    """Slice each clip into fixed-length windows.

    Produces multiple short MotionClips from each input clip.
    Essential for training sequence models with variable-length data.

    Parameters
    ----------
    window_size : number of frames per window
    stride      : frames between consecutive window starts. Default=1.
    drop_last   : drop the final window if it doesn't fill window_size.

    Example
    -------
    >>> w = Windower(window_size=120, stride=60)  # 2s windows, 50% overlap at 60fps
    >>> windows = w.transform([clip])              # one 60s clip → ~119 windows
    """

    def __init__(
        self,
        window_size: int,
        stride:      int  = 1,
        drop_last:   bool = True,
    ) -> None:
        self.window_size = window_size
        self.stride      = stride
        self.drop_last   = drop_last

    def fit(self, clips: list[MotionClip]) -> Windower:
        return self

    def transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        out = []
        for clip in clips:
            out.extend(self._window(clip))
        return out

    def fit_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        return self.transform(clips)

    def inverse_transform(self, clips: list[MotionClip]) -> list[MotionClip]:
        raise NotImplementedError('Windower produces overlapping clips and cannot be inverted.')

    def _window(self, clip: MotionClip) -> list[MotionClip]:
        T       = clip.num_frames
        windows = []
        start   = 0
        while start + self.window_size <= T:
            windows.append(clip[start : start + self.window_size])
            start += self.stride
        if not self.drop_last and start < T:
            windows.append(clip[start:])
        return windows


# ---------------------------------------------------------------------------
# 7 · Standardizer
# ---------------------------------------------------------------------------

class Standardizer:
    """Per-channel mean and standard deviation, fitted over a corpus.

    **The only transform here that learns anything from data.** Every other one
    is a pure function of its parameters: `BoneLengthNormalizer.fit` reads a
    reference YAML, and the rest are `return self`. That is worth stating
    because it decides how a training loader should work — there is no corpus
    statistic to fit on a sample except this one.

    Which makes this the transform that can leak. Fit it on the split you train
    on and apply those statistics everywhere else; fitting on the whole corpus
    and evaluating on part of it lets the test set into the normalisation. The
    API is shaped so that is the effortful path: `fit` records what it saw in
    `fitted_on`, and nothing fits implicitly.

    Array space, not clip space
    ---------------------------
    This operates on the `(T, ...)` arrays `RepresentationConverter` emits, not
    on `MotionClip`s, so it goes **after** a `Pipeline` rather than inside one —
    `RepresentationConverter` must be a pipeline's last step, and this belongs
    downstream of it.

    Statistics have shape `array.shape[1:]`, i.e. one number per feature, and
    the time axis is what is averaged over. That is right for both layouts:
    `T_flat` gives `(D,)` and `TJD` gives `(J, d)`, without a layout argument to
    get wrong.

    Example
    -------
    >>> stats = Standardizer().fit(train_arrays)      # or ds.fit_standardizer(...)
    >>> x     = stats.transform(arrays)               # same stats on val and test
    >>> back  = stats.inverse_transform(x)            # for writing predictions out
    """

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_:  np.ndarray | None = None
        self.fitted_on: dict = {}

        # Accumulated in float64 regardless of the input dtype. Summing 6.1M
        # frames of float32 loses the low bits long before the end -- the
        # running sum outgrows the increments, and the mean comes out wrong in
        # a way that looks like a small bias rather than like an error.
        self._n:   int = 0
        self._sum: np.ndarray | None = None
        self._sq:  np.ndarray | None = None

    # -- fitting -------------------------------------------------------

    def partial_fit(self, array: np.ndarray) -> Standardizer:
        """Accumulate one array. Call repeatedly to stream a corpus."""
        values = np.asarray(array, dtype=np.float64)
        if values.ndim < 2:
            raise ValueError(
                f'Standardizer expects (T, ...) arrays; got shape {values.shape}.'
            )

        if self._sum is None:
            self._sum = np.zeros(values.shape[1:], dtype=np.float64)
            self._sq  = np.zeros(values.shape[1:], dtype=np.float64)
        elif values.shape[1:] != self._sum.shape:
            raise ValueError(
                f'Feature shape changed mid-fit: {values.shape[1:]} against '
                f'{self._sum.shape}. Every array must come from the same '
                f'pipeline — a JointSelector or a layout difference will do this.'
            )

        self._n   += values.shape[0]
        self._sum += values.sum(axis=0)
        self._sq  += np.square(values).sum(axis=0)
        return self._finalise()

    def fit(self, arrays) -> Standardizer:
        """Fit over any iterable of `(T, ...)` arrays, including a generator."""
        self._n, self._sum, self._sq = 0, None, None
        for array in arrays:
            self.partial_fit(array)
        if self._n == 0:
            raise ValueError('Standardizer.fit got no data.')
        return self

    def _finalise(self) -> Standardizer:
        # partial_fit allocates both accumulators before it calls here, so
        # neither can still be None by this point.
        assert self._sum is not None and self._sq is not None
        mean = self._sum / self._n
        # max(., 0) because the sum-of-squares form is not numerically safe
        # against a tiny negative variance on a constant channel.
        var  = np.maximum(self._sq / self._n - np.square(mean), 0.0)
        self.mean_ = mean.astype(np.float32)
        self.std_  = np.sqrt(var).astype(np.float32)
        self.fitted_on = {**self.fitted_on, 'frames': self._n,
                          'constant_channels': int(self.n_constant)}
        return self

    @property
    def n_constant(self) -> int:
        """Channels whose standard deviation is below `eps`.

        For example, channels for uncaptured joints can remain constant
        when the adapter supplies a fixed rest pose.
        """
        if self.std_ is None:
            return 0
        return int((self.std_ < self.eps).sum())

    # -- applying ------------------------------------------------------

    def transform(self, arrays: list[np.ndarray]) -> list[np.ndarray]:
        mean, std = self._require_fit()
        scale = np.maximum(std, self.eps)
        return [((np.asarray(a, dtype=np.float32) - mean) / scale)
                for a in arrays]

    def fit_transform(self, arrays: list[np.ndarray]) -> list[np.ndarray]:
        return self.fit(arrays).transform(arrays)

    def inverse_transform(self, arrays: list[np.ndarray]) -> list[np.ndarray]:
        """Undo standardisation — what a model's output needs before export.

        Apply the fitted scale and mean up to floating-point precision.
        """
        mean, std = self._require_fit()
        scale = np.maximum(std, self.eps)
        return [(np.asarray(a, dtype=np.float32) * scale + mean)
                for a in arrays]

    def _require_fit(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(mean, std)`, or raise if this was never fitted.

        Handing the statistics back rather than only checking them is what
        lets the callers use them without re-testing for None on every use.
        """
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError(
                'Standardizer is not fitted. Call fit(arrays), or build one '
                'with Dataset.fit_standardizer(...) which records what it saw.'
            )
        return self.mean_, self.std_

    def __repr__(self) -> str:
        if self.mean_ is None:
            return 'Standardizer(unfitted)'
        source = self.fitted_on.get('dataset', '?')
        split  = self.fitted_on.get('split')
        return (f'Standardizer(features={self.mean_.shape}, '
                f'frames={self.fitted_on.get("frames", 0):,}, '
                f'constant={self.n_constant}, '
                f'fitted_on={source}{f"/{split}" if split else ""})')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sjs_yaml_path() -> Path:
    return Path(__file__).parent.parent / 'sjs' / 'unity_humanoid.yaml'


# Built-in names accepted by BoneLengthNormalizer(reference=...).
# 'unity_mannequin' resolves to the SJS definition because the SJS rest
# offsets already *are* the Unity mannequin proportions; see the class
# docstring for why there is no second YAML.
NAMED_REFERENCE_SKELETONS: dict[str, Path] = {
    'unity_mannequin': _sjs_yaml_path(),
    'unity_humanoid':  _sjs_yaml_path(),
}
