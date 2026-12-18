"""Parse Acclaim ASF skeletons and AMC motion using fixed-axis joint rotations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from scipy.spatial.transform import Rotation

from omnimo.core.clip import MotionClip
from omnimo.core.skeleton import Skeleton
from omnimo.parsers.base import BaseParser, RawMotion

# A bone with no `dof` line (a rigid connector like CMU's `lhipjoint`) never
# appears in an AMC frame block at all, and its local rotation is the
# identity on every frame -- there is nothing to sandwich, since `M = I`
# regardless of what `axis` says.
_IDENTITY_DOF: tuple[str, ...] = ()

# Inches to metres. `:units length` divides into a bone's raw `length` first
# -- see the module docstring's units section for how this was confirmed.
_INCHES_TO_METRES = 0.0254


# ---------------------------------------------------------------------------
# ASF: the skeleton file
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Bone:
    """One `:bonedata` entry, scaled to metres already.

    `direction * length` is the bone's outgoing rest vector, in the shared
    frame every bone accumulates in at zero rotation. `_to_source_clip` shifts
    it onto the child pivots for BVH-style source FK. `axis_deg`/`axis_order`
    are what BVH has no equivalent of -- the bone's own rest orientation,
    needed to un-rotate and re-rotate an AMC frame's channels into the
    parent's frame (see the module docstring).
    """
    name:        str
    direction:   np.ndarray          # (3,) unit vector, shared rest frame
    length_m:    float               # already scaled to metres
    axis_deg:    np.ndarray          # (3,) degrees, zero-padded per axis_order
    axis_order:  str                 # e.g. 'XYZ' -- composition order for axis_deg AND dof
    dof:         tuple[str, ...]     # e.g. ('rx', 'rz'); AMC column order for this bone


@dataclass(frozen=True)
class AsfSkeleton:
    """A parsed `.asf` file: one rig, shared by every `.amc` beside it.

    `skeleton` already carries rest offsets in metres (see `read_asf`), so
    nothing downstream needs `units_length` again -- kept only for provenance.
    """
    skeleton:          Skeleton
    bones:             dict[str, _Bone]        # keyed by name, root excluded
    root_order:        tuple[str, ...]         # e.g. ('TX','TY','TZ','RX','RY','RZ')
    root_axis:         str                     # composition order for root rotation
    root_orientation:  np.ndarray               # (3,) degrees, static rest rotation
    root_position_m:   np.ndarray               # (3,) metres, static rest translation
    units_length:      float


def _euler_matrix(angles_xyz_deg: np.ndarray, order: str) -> np.ndarray:
    """ASF fixed-axis composition in declared order, unlike BVH.

    Input angles always occupy XYZ columns; a declared ZXY sequence selects
    z,x,y before composing. For XYZ this is Rz @ Ry @ Rx. One/two-axis DOF
    sequences use the same rule without inventing absent channels.
    """
    sequence = order.lower()
    if (not sequence or any(axis not in 'xyz' for axis in sequence)
            or len(set(sequence)) != len(sequence)):
        raise ValueError(f'Invalid ASF rotation sequence: {order!r}')
    columns = ['xyz'.index(axis) for axis in sequence]
    values = np.asarray(angles_xyz_deg)[..., columns]
    return Rotation.from_euler(sequence, values, degrees=True).as_matrix()


def _channels_to_xyz(dof: tuple[str, ...], values: np.ndarray) -> np.ndarray:
    """Place declared channel values at their axis letter; 0 elsewhere.

    `values` is `(..., len(dof))`; returns `(..., 3)`, vectorised over
    however many leading (e.g. frame) dimensions `values` carries. With
    `dof=('rx','rz')`, column 0 lands at x and column 1 at z, leaving y at 0
    on every row -- not a placeholder for missing data, a bone with no `ry`
    freedom genuinely never rotates about that axis, by construction.
    """
    xyz = np.zeros((*values.shape[:-1], 3))
    for column, letter in enumerate(dof):
        xyz[..., 'xyz'.index(letter[-1])] = values[..., column]
    return xyz


def read_asf(path: str | Path) -> AsfSkeleton:
    """Parse one `.asf` file into a rest skeleton (metres) plus per-bone axes.

    Section-driven line parser, matching `_bvh.py`'s approach to BVH's own
    blocks: `:units`/`:root`/`:bonedata`/`:hierarchy` are the sections this
    reads, and anything else (`:documentation`, `:version`, a `limits`
    continuation line) is skipped rather than rejected, since none of it
    changes a bone's rest offset or its axis.
    """
    path = Path(path)
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()

    units_length = 1.0
    root: dict[str, Any] = {}
    bones: dict[str, _Bone] = {}
    bone_order: list[str] = []
    # parent name -> child names, in the order :hierarchy declares them.
    children_of: dict[str, list[str]] = {}

    section: str | None = None
    # Accumulates one :bonedata entry between 'begin' and 'end'. Untyped
    # (Any-valued) because it is filled in across several lines before a
    # _Bone can be built at all -- see _bvh.py's JointChannels for the same
    # trade-off made the other way, where BVH's flat CHANNELS line lets each
    # field be computed in one place instead.
    cur: dict[str, Any] | None = None

    for raw_line in lines:
        tokens = raw_line.split()
        if not tokens:
            continue
        head = tokens[0]

        if head.startswith(':'):
            section = head[1:].lower()
            continue

        if section == 'units':
            if head == 'length':
                units_length = float(tokens[1])

        elif section == 'root':
            if head == 'order':
                root['order'] = tuple(token.upper() for token in tokens[1:])
            elif head == 'axis':
                root['axis'] = tokens[1]
            elif head == 'position':
                root['position'] = np.array([float(x) for x in tokens[1:4]])
            elif head == 'orientation':
                root['orientation'] = np.array([float(x) for x in tokens[1:4]])

        elif section == 'bonedata':
            if head == 'begin':
                cur = {'dof': ()}
            elif cur is None:
                continue                        # stray line before the first 'begin'
            elif head == 'name':
                cur['name'] = tokens[1]
            elif head == 'direction':
                cur['direction'] = np.array([float(x) for x in tokens[1:4]])
            elif head == 'length':
                cur['length'] = float(tokens[1])
            elif head == 'axis':
                cur['axis_deg'] = np.array([float(x) for x in tokens[1:4]])
                cur['axis_order'] = tokens[4]
            elif head == 'dof':
                dof = tuple(token.lower() for token in tokens[1:])
                if not all(letter in ('rx', 'ry', 'rz') for letter in dof):
                    raise ValueError(
                        f'{path}: bone {cur.get("name", "?")!r} declares dof {dof}; '
                        f'only rx/ry/rz are supported (a translational per-bone dof '
                        f'would need this reader extended, not silently misread as '
                        f'a rotation).'
                    )
                cur['dof'] = dof
            # 'id' and the multi-line 'limits (...)' block are read by neither
            # branch above and fall through here unrecognised -- neither
            # changes a bone's rest offset or its axis, so both are skipped
            # rather than rejected, same as :documentation/:version below.
            elif head == 'end':
                name = cur['name']
                bones[name] = _Bone(
                    name=name,
                    direction=cur['direction'],
                    length_m=cur['length'] * _INCHES_TO_METRES / units_length,
                    axis_deg=cur.get('axis_deg', np.zeros(3)),
                    axis_order=cur.get('axis_order', 'XYZ'),
                    dof=cur['dof'],
                )
                bone_order.append(name)
                cur = None

        elif section == 'hierarchy':
            if head not in ('begin', 'end'):
                children_of[head] = tokens[1:]

    missing_root_fields = {'order', 'axis'} - root.keys()
    if missing_root_fields:
        raise ValueError(f'{path}: :root section is missing {sorted(missing_root_fields)}')
    if sorted(root['order']) != sorted(('TX', 'TY', 'TZ', 'RX', 'RY', 'RZ')):
        raise ValueError(
            f'{path}: :root order is {root["order"]}, expected some ordering of '
            f'TX TY TZ RX RY RZ. A root with a different channel set needs this '
            f'reader extended, not silently misread.'
        )
    if 'root' not in children_of:
        raise ValueError(f'{path}: :hierarchy has no "root ..." line')
    for field in ('orientation', 'position'):
        preset = np.asarray(root.get(field, np.zeros(3)))
        if np.any(np.abs(preset) > 1e-12):
            raise ValueError(f'{path}: nonzero root {field} preset {preset.tolist()} '
                             'is not supported; validated ASF corpora use zero presets')

    # Build the Skeleton in topological order via DFS from the ASF root,
    # using :hierarchy's own child order -- Skeleton.from_hierarchy requires
    # parents before children, which :hierarchy's declaration order is not
    # guaranteed to already be (unlike a BVH file, where nesting *is* order).
    # The stack carries (name, parent) pairs rather than names alone so the
    # parent is simply threaded through the walk, not re-derived by scanning
    # every :hierarchy line for whichever one lists `name` as a child.
    specs: list[tuple[str, str | None, np.ndarray]] = [
        ('root', None, np.zeros(3, dtype=np.float32))
    ]
    stack = [(child, 'root') for child in reversed(children_of.get('root', []))]
    seen = {'root'}
    while stack:
        name, parent = stack.pop()
        if name in seen:
            raise ValueError(f'{path}: {name!r} appears twice in :hierarchy')
        seen.add(name)
        bone = bones.get(name)
        if bone is None:
            raise ValueError(f'{path}: :hierarchy names {name!r}, absent from :bonedata')
        offset = (bone.direction * bone.length_m).astype(np.float32)
        specs.append((name, parent, offset))
        stack.extend((child, name) for child in reversed(children_of.get(name, [])))

    unreachable = set(bone_order) - seen
    if unreachable:
        raise ValueError(
            f'{path}: :bonedata declares {sorted(unreachable)}, never reached from '
            f'root in :hierarchy'
        )

    return AsfSkeleton(
        skeleton=Skeleton.from_hierarchy(specs, source_file=path),
        bones=bones,
        root_order=root['order'],
        root_axis=root['axis'],
        root_orientation=root.get('orientation', np.zeros(3)),
        root_position_m=root.get('position', np.zeros(3)) * _INCHES_TO_METRES / units_length,
        units_length=units_length,
    )


# ---------------------------------------------------------------------------
# AMC: the motion file
# ---------------------------------------------------------------------------

def read_amc(path: str | Path, asf: AsfSkeleton) -> tuple[np.ndarray, np.ndarray]:
    """Parse one `.amc` file into local rotations/translations for `asf`'s rig.

    Returns
    -------
    local_rotations    : (T, J, 3, 3) float32, indexed by `asf.skeleton`
    local_translations : (T, J, 3)    float32, root animated, everything
                          else the static rest offset repeated

    No forward kinematics happens here, and none is needed: `L = C @ M @ C^T`
    (see the module docstring) is a per-bone, per-frame quantity that never
    refers to another joint's transform, unlike BVH's channels which are
    already parent-relative by construction. `BaseParser` runs the actual FK
    once this RawMotion reaches it.
    """
    path = Path(path)
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()

    # One list of raw channel values per bone name (root included), one entry
    # per frame it appears in. AMC's `:FULLY-SPECIFIED` (true of every file
    # this module has seen) means a bone with N declared dof appears in every
    # frame with exactly N values, so these lists all end up the same length.
    per_bone: dict[str, list[np.ndarray]] = {}
    num_frames = 0

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or stripped[0] in '#:':
            continue
        tokens = stripped.split()
        if len(tokens) == 1 and tokens[0].isdigit():
            num_frames += 1
            continue
        name = tokens[0]
        per_bone.setdefault(name, []).append(
            np.array([float(x) for x in tokens[1:]])
        )

    if num_frames == 0:
        raise ValueError(f'{path}: no frame markers found -- is this an AMC file?')

    skeleton = asf.skeleton
    J = len(skeleton)
    local_rotations = np.empty((num_frames, J, 3, 3), dtype=np.float64)
    local_translations = np.empty((num_frames, J, 3), dtype=np.float64)

    # Root presets are deliberately unsupported until independently validated.
    # Root MOTION order comes from its channel declaration, not the axis line.
    if (np.any(np.abs(asf.root_orientation) > 1e-12)
            or np.any(np.abs(asf.root_position_m) > 1e-12)):
        raise ValueError(f'{path}: nonzero ASF root presets are not supported')
    root_rows = per_bone.get('root')
    if root_rows is None or len(root_rows) != num_frames:
        raise ValueError(
            f'{path}: expected {num_frames} "root" frame lines, found '
            f'{0 if root_rows is None else len(root_rows)}'
        )
    root_values = np.stack(root_rows)                              # (T, 6)
    trans_xyz = np.zeros((num_frames, 3))
    rot_xyz = np.zeros((num_frames, 3))
    for column, token in enumerate(asf.root_order):
        axis_index = 'XYZ'.index(token[1])
        target = trans_xyz if token[0] == 'T' else rot_xyz
        target[:, axis_index] = root_values[:, column]
    trans_xyz *= _INCHES_TO_METRES / asf.units_length

    root_sequence = ''.join(token[1] for token in asf.root_order if token[0] == 'R')
    local_rotations[:, skeleton.root.index] = _euler_matrix(rot_xyz, root_sequence)
    local_translations[:, skeleton.root.index] = asf.root_position_m + trans_xyz

    for joint in skeleton.joint_list:
        if joint.name == 'root':
            continue
        bone = asf.bones[joint.name]
        C = _euler_matrix(bone.axis_deg, bone.axis_order)

        if bone.dof == _IDENTITY_DOF:
            # A rigid connector (CMU's `lhipjoint`/`rhipjoint`): never in the
            # AMC, M is always I, and C @ I @ C^T = I regardless of C.
            local_rotations[:, joint.index] = np.eye(3)
        else:
            rows = per_bone.get(joint.name)
            if rows is None or len(rows) != num_frames:
                raise ValueError(
                    f'{path}: expected {num_frames} {joint.name!r} frame lines, '
                    f'found {0 if rows is None else len(rows)}'
                )
            values = np.stack(rows)                                 # (T, len(dof))
            if values.shape[1] != len(bone.dof):
                raise ValueError(
                    f'{path}: {joint.name!r} declares dof {bone.dof} '
                    f'({len(bone.dof)} values) but a frame carries {values.shape[1]}'
                )
            xyz = _channels_to_xyz(bone.dof, values)                # (T, 3)
            motion_sequence = ''.join(token[1] for token in bone.dof)
            M = _euler_matrix(xyz, motion_sequence)
            local_rotations[:, joint.index] = C @ M @ C.T

        local_translations[:, joint.index] = bone.direction * bone.length_m

    return local_rotations.astype(np.float32), local_translations.astype(np.float32)


# ---------------------------------------------------------------------------
# AsfAmcParser
# ---------------------------------------------------------------------------

class AsfAmcParser(BaseParser):
    """Base for corpora distributed as Acclaim ASF/AMC.

    Subclasses set `DATASET_NAME`, `SJS_MAPPING`, `HAS_HANDS` and `FPS` (ASF/
    AMC has no per-file rate field, unlike BVH's `Frame Time` -- it is a
    external fact the subclass must declare). Variable-rate corpora override
    source_fps(path), since a corpus-wide default can be wrong.
    Everything format-specific
    is here; see `omnimo/parsers/datasets/cmu.py` for a worked subclass.
    """

    # Right-handed, character's left at +X -- confirmed on CMU in the module
    # docstring, the same convention every BVH parser here declares.
    SOURCE_BASIS_MIRROR: ClassVar[tuple[float, float, float]] = (-1.0, 1.0, 1.0)

    # read_asf/read_amc already scale to metres from the file's own declared
    # :units length, so there is nothing left for BaseParser to convert --
    # the same reasoning SmplxParser gives for its own UNIT_SCALE_TO_METRES.
    UNIT_SCALE_TO_METRES: ClassVar[float] = 1.0

    HAS_HANDS: ClassVar[bool] = False

    FPS: ClassVar[float] = 0.0
    """Static capture rate, or0when a subclass resolves source_fps per trial."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._skeleton_cache: dict[tuple[Path, int, int], AsfSkeleton] = {}
        if not self.FPS and type(self).source_fps is AsfAmcParser.source_fps:
            raise ValueError(
                f'{type(self).__name__}.FPS must be set: ASF/AMC declares no '
                f'frame rate anywhere in the file, unlike BVH.'
            )

    def resolve_skeleton_path(self, motion_path: Path) -> Path:
        """The `.asf` file for `motion_path`'s `.amc`.

        Default: the one `.asf` beside it. Requiring exactly one match rather
        than guessing a stem-prefix naming convention is deliberate -- see the
        module docstring's "Skeleton and motion are two files" section.
        Override this for a corpus that organises ASF/AMC differently.
        """
        candidates = sorted(motion_path.parent.glob('*.asf'))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f'{motion_path}: expected exactly one .asf file in '
                f'{motion_path.parent}, found {len(candidates)}: '
                f'{[c.name for c in candidates]}. Override resolve_skeleton_path() '
                f'for a corpus that pairs ASF/AMC files differently.'
            )
        return candidates[0]

    def _asf_for(self, motion_path: Path) -> AsfSkeleton:
        asf_path = self.resolve_skeleton_path(motion_path)
        stat = asf_path.stat()
        key = (asf_path.resolve(), stat.st_size, stat.st_mtime_ns)
        cached = self._skeleton_cache.get(key)
        if cached is None:
            cached = read_asf(asf_path)
            self._skeleton_cache[key] = cached
        return cached

    def _cache_dependencies(self, source: Path) -> dict[str, Path]:
        return {**super()._cache_dependencies(source),
                'asf_skeleton': self.resolve_skeleton_path(source)}

    def source_fps(self, path: Path) -> float:
        """Declared rate for static-rate corpora; variable-rate subclasses resolve it."""
        return self.FPS

    def parse_raw(self, path: Path) -> RawMotion:
        asf = self._asf_for(path)
        local_rotations, local_translations = read_amc(path, asf)

        return RawMotion(
            fps=self.source_fps(path),
            source_skeleton=asf.skeleton,
            local_rotations=local_rotations,
            local_translations=local_translations,
            has_hands=self.HAS_HANDS,
            metadata={
                'sequence_id': path.stem,
                # Datasets that group by directory (CMU: subjects/<id>/) get a
                # correct default for free; override for a different layout.
                'subject_id': path.parent.name,
            },
        )

    def _direction_skeleton(self, source: Skeleton) -> Skeleton:
        """ASF outgoing segments become incoming offsets at physical pivots."""
        specs = []
        for joint in source.joint_list:
            parent = joint.parent
            offset = np.zeros(3, dtype=np.float32) if parent is None else parent.offset.copy()
            specs.append((joint.name, parent.name if parent else None, offset))
        names = set(source.joints)
        for joint in source.joint_list:
            if joint.children:
                continue
            name = f'{joint.name}_EndSite'
            while name in names:
                name += '_'
            names.add(name)
            specs.append((name, joint.name, joint.offset.copy()))
        return Skeleton.from_hierarchy(specs, source_file=source.source_file)

    def _to_source_clip(self, raw: RawMotion, source_path: Path) -> MotionClip:
        """Draw ASF bone names at their pivots, not one segment beyond them.

        The raw rotation transfer stays unchanged. Explicit body-direction
        calibration uses this same physical rest geometry.
        """
        source = raw.source_skeleton
        display = self._direction_skeleton(source)
        poses = np.tile(np.eye(3, dtype=np.float32), (raw.num_frames, len(display), 1, 1))
        translations = np.broadcast_to(display.offsets(), (raw.num_frames, len(display), 3)).copy()
        for joint in source.joint_list:
            index = display.joint(joint.name).index
            poses[:, index] = raw.local_rotations[:, joint.index]
        translations[:, display.root.index] = raw.local_translations[:, source.root.index]
        clip = super()._to_source_clip(replace(
            raw, source_skeleton=display, local_rotations=poses, local_translations=translations,
        ), source_path)
        clip.metadata.tags['source_joint_convention'] = 'ASF bone-start pivots with leaf EndSites'
        return clip
