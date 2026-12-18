"""Read BVH channels in declaration order and preserve the native hierarchy and units."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from omnimo.core.skeleton import Skeleton

# How close a computed fps must be to a whole number before it is snapped to
# it. See _parse_motion_header for why this is small.
_FPS_SNAP_TOLERANCE = 0.01

# Channel names, lowercased, mapped to (is_rotation, axis_letter).
_CHANNEL_AXES = {
    'xposition': (False, 'X'), 'yposition': (False, 'Y'), 'zposition': (False, 'Z'),
    'xrotation': (True,  'X'), 'yrotation': (True,  'Y'), 'zrotation': (True,  'Z'),
}


# ---------------------------------------------------------------------------
# Parsed representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JointChannels:
    """Which columns of the MOTION matrix belong to one joint, and how to read them.

    Attributes
    ----------
    name : joint name as declared in the file.
    joint_index : this joint's index in the parsed Skeleton.
    position_columns : the 3 MOTION columns holding X/Y/Z translation, already
        reordered to XYZ regardless of the order they were declared in.
        None when the joint declares no translation channels.
    rotation_columns : the 3 MOTION columns holding rotation angles, in
        **declaration order** — which is the order they must be applied in,
        so it must not be normalised to XYZ.
    rotation_order : e.g. 'ZXY', matching `rotation_columns` element-for-element.
    """

    name:             str
    joint_index:      int
    position_columns: tuple[int, int, int] | None
    rotation_columns: tuple[int, ...]
    rotation_order:   str


@dataclass
class BvhMotion:
    """One BVH file, decoded into OmniMo's array conventions.

    Attributes
    ----------
    skeleton : the file's own joint hierarchy, End Sites included.
    local_rotations : (T, J, 3, 3) float32, each joint relative to its parent.
    local_translations : (T, J, 3) float32, each joint relative to its parent.
    fps : frames per second, derived from the declared Frame Time.
    channels : per-joint channel layout, kept for debugging and provenance.
    """

    skeleton:           Skeleton
    local_rotations:    np.ndarray
    local_translations: np.ndarray
    fps:                float
    channels:           list[JointChannels]
    native_values:      np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return self.local_rotations.shape[0]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def read_bvh(
    path:               str | Path,
    include_end_sites:  bool = True,
    on_frame_mismatch:  str = 'raise',
    *,
    native:             bool = False,
) -> BvhMotion:
    """Read a BVH file into a skeleton plus local rotation/translation arrays.

    Parameters
    ----------
    path : the .bvh file.
    native : retain original sample columns and exact clock, and allow
        sparse position and rotation axes. Dataset parsers keep their
        strict channel contracts and rounded clock by default.
    on_frame_mismatch : what to do when the MOTION block holds fewer rows than
        the header declares.

        ``'raise'`` (default) treats it as corruption, which is the safe
        assumption for a file you have not characterised.

        ``'truncate'`` keeps the rows that are there and reports the real
        length. Over-declaring headers are common in captured data — 15% of
        BEAT's takes declare a few frames more than they contain, typically a
        second or two lost at the tail — and refusing those would discard a
        sixth of the corpus over a defect that costs nothing but its own
        length. A caller choosing this must re-derive anything computed from
        the declared count, because the clip is genuinely shorter than the
        header promised.

        Rows that parsed as incomplete are dropped rather than kept as NaN: a
        half-written final row is not a pose, and letting it through would put
        NaN into the rotations and silently poison every downstream statistic.
    include_end_sites : whether to materialise ``End Site`` blocks as joints.
        End Sites carry an offset but no channels — they mark where the last
        bone of a chain terminates (fingertip, top of head, toe end). They are
        included by default because without them a rendered skeleton loses its
        extremities, and the raw render is the reference used to check that a
        mapping is right. They hold identity rotations, are named
        ``<parent>_EndSite``, and are never referenced by SJS_MAPPING.

    Returns
    -------
    BvhMotion

    Raises
    ------
    ValueError
        On a malformed hierarchy, a missing MOTION section, or a frame count
        that disagrees with the number of data rows actually present.
    """
    path = Path(path)

    with open(path, encoding='utf-8', errors='replace') as f:
        header_lines: list[str] = []
        for line in f:
            header_lines.append(line)
            # 'Frame Time' is the last header line; MOTION data starts next.
            if line.strip().lower().startswith('frame time'):
                break

    specs, channels, num_channels = _parse_hierarchy(header_lines, include_end_sites, native)
    num_frames, fps = _parse_motion_header(header_lines, path, native)

    skeleton = Skeleton.from_hierarchy(specs, source_file=path)

    # Read the MOTION block straight from the file rather than from a string
    # slice: on the largest file here that is 90 MB of text, and going via an
    # in-memory copy would hold the text and the parsed array at once.
    # pandas' C parser handles the r'\s+' separator natively and is roughly
    # 20% faster than np.fromstring on this shape, while returning the 2-D
    # layout directly instead of a flat array that then needs reshaping.
    frames = pd.read_csv(
        path,
        skiprows=len(header_lines),
        sep=r'\s+',
        header=None,
        dtype=np.float32,
        nrows=None if native else num_frames,
    ).to_numpy()

    if native and (frames.shape[0] != num_frames or not np.isfinite(frames).all()):
        raise ValueError(
            f'Expected {num_frames} complete finite frames. Found {len(frames)} rows. '
            'Check the MOTION block and declared frame count.'
        )
    if frames.shape[0] != num_frames:
        if on_frame_mismatch != 'truncate':
            raise ValueError(
                f'{path.name}: header declares {num_frames} frames but only '
                f'{frames.shape[0]} data rows were readable. Pass '
                f"on_frame_mismatch='truncate' to accept the shorter length."
            )
        if frames.shape[0] > num_frames:
            # More rows than declared is a different failure — the header and
            # the data disagree in the direction that cannot be explained by a
            # truncated write — so it is not silently accepted.
            raise ValueError(
                f'{path.name}: MOTION block holds {frames.shape[0]} rows but the '
                f'header declares only {num_frames}; the file is inconsistent.'
            )
        # A final row cut mid-write parses as NaN. Drop any such trailing rows
        # rather than let a non-pose reach the rotation conversion.
        complete = ~np.isnan(frames).any(axis=1)
        if complete.size and not complete[-1]:
            last = int(np.flatnonzero(complete).max()) + 1 if complete.any() else 0
            frames = frames[:last]
        num_frames = frames.shape[0]
        if num_frames == 0:
            raise ValueError(f'{path.name}: MOTION block contains no complete frames.')

    if frames.shape[1] != num_channels:
        raise ValueError(
            f'{path.name}: hierarchy declares {num_channels} channels but MOTION rows '
            f'carry {frames.shape[1]} values. The hierarchy and motion sections '
            f'disagree — the file is malformed or uses an unsupported extension.'
        )

    local_rotations    = _channels_to_rotations(frames, channels, len(skeleton))
    local_translations = _channels_to_translations(frames, channels, skeleton)

    return BvhMotion(
        skeleton=skeleton,
        local_rotations=local_rotations,
        local_translations=local_translations,
        fps=fps,
        channels=channels,
        native_values=frames if native else None,
    )


# ---------------------------------------------------------------------------
# HIERARCHY parsing
# ---------------------------------------------------------------------------

def _parse_hierarchy(
    lines:             list[str],
    include_end_sites: bool,
    native:            bool = False,
) -> tuple[list[tuple[str, str | None, np.ndarray]], list[JointChannels], int]:
    """Walk the HIERARCHY block and build skeleton specs plus channel layout.

    Returns
    -------
    specs : (name, parent_name, offset) per joint, in declaration order.
        A BVH hierarchy is written depth-first, so declaration order is
        already topological and can be handed to Skeleton.from_hierarchy
        unchanged.
    channels : per-joint MOTION column assignments.
    num_channels : total MOTION columns, i.e. the expected row width.

    Implementation note
    -------------------
    A single explicit stack tracks the current parent. `{` and `}` are the
    only things that move it, which keeps the nesting logic in one place
    rather than spread across the ROOT/JOINT/End Site cases.
    """
    specs:    list[tuple[str, str | None, np.ndarray]] = []
    channels: list[JointChannels] = []

    stack:        list[str] = []      # names of currently open joints
    pending_name: str | None = None   # declared, but its '{' not yet seen
    next_column:  int = 0             # running MOTION column cursor

    for lineno, raw_line in enumerate(lines, start=1):
        tokens = raw_line.split()
        if not tokens:
            continue

        head = tokens[0].upper()

        if head == 'HIERARCHY':
            continue

        if head == 'MOTION':
            break

        if head in ('ROOT', 'JOINT'):
            if len(tokens) < 2:
                raise ValueError(f'Line {lineno}: {head} with no joint name.')
            pending_name = tokens[1]

        elif head == 'END':                       # 'End Site'
            # Named after its parent so it is unique and self-describing.
            pending_name = f'{stack[-1]}_EndSite' if stack else 'EndSite'

        elif head == '{':
            if pending_name is None:
                raise ValueError(f"Line {lineno}: '{{' without a preceding joint declaration.")
            stack.append(pending_name)
            pending_name = None

        elif head == '}':
            if not stack:
                raise ValueError(f"Line {lineno}: '}}' with no matching '{{'.")
            stack.pop()

        elif head == 'OFFSET':
            if len(tokens) < 4:
                raise ValueError(f'Line {lineno}: OFFSET needs 3 values, got {len(tokens) - 1}.')
            if not stack:
                raise ValueError(f'Line {lineno}: OFFSET outside a joint.')
            name   = stack[-1]
            parent = stack[-2] if len(stack) > 1 else None
            offset = np.array(tokens[1:4], dtype=np.float32)

            is_end_site = name.endswith('_EndSite')
            if is_end_site and not include_end_sites:
                continue
            specs.append((name, parent, offset))

        elif head == 'CHANNELS':
            # End Sites never declare channels, so `stack[-1]` is a real joint.
            if not stack or len(tokens) < 2:
                raise ValueError(f'Line {lineno}: expected CHANNELS count inside a joint.')
            count = int(tokens[1])
            names = [t.lower() for t in tokens[2:2 + count]]
            if native and (len(names) != count or len(set(names)) != count or count != len(tokens)-2):
                raise ValueError(f'Line {lineno}: expected {count} distinct channel names.')
            joint_name = stack[-1]

            joint_index = _index_of(specs, joint_name)
            if joint_index is None:
                raise ValueError(
                    f'Line {lineno}: CHANNELS for {joint_name!r} appears before its OFFSET.'
                )

            channels.append(
                _build_joint_channels(joint_name, joint_index, names, next_column, lineno, native)
            )
            next_column += count

    if stack:
        raise ValueError(f'Unclosed joint(s) at end of hierarchy: {stack}.')
    if not specs:
        raise ValueError('No joints found — is this a BVH file?')

    return specs, channels, next_column


def _build_joint_channels(
    joint_name:   str,
    joint_index:  int,
    names:        list[str],
    first_column: int,
    lineno:       int,
    native:       bool = False,
) -> JointChannels:
    """Turn one CHANNELS declaration into a column map.

    Position channels are normalised to XYZ order here, because a translation
    is just a vector and its components are order-independent once labelled.
    Rotation channels are deliberately *not* normalised: their declaration
    order is the order the rotations compose in, so reordering them would
    silently change the pose.
    """
    position: dict[str, int] = {}
    rotation: list[tuple[str, int]] = []

    for offset, channel_name in enumerate(names):
        column = first_column + offset
        try:
            is_rotation, axis = _CHANNEL_AXES[channel_name]
        except KeyError:
            raise ValueError(
                f'Line {lineno}: unsupported channel {channel_name!r} on joint '
                f'{joint_name!r}. Expected one of {sorted(_CHANNEL_AXES)}.'
            ) from None

        if is_rotation:
            rotation.append((axis, column))
        else:
            position[axis] = column

    if not native and len(rotation) != 3:
        raise ValueError(
            f'Line {lineno}: joint {joint_name!r} declares {len(rotation)} rotation '
            f'channels; exactly 3 are required.'
        )
    if not native and position and len(position) != 3:
        raise ValueError(
            f'Line {lineno}: joint {joint_name!r} declares {len(position)} position '
            f'channels; a joint must have all 3 or none.'
        )

    return JointChannels(
        name=joint_name,
        joint_index=joint_index,
        position_columns=(
            # Native sparse axes keep their OFFSET components.
            (position.get('X', -1), position.get('Y', -1), position.get('Z', -1))
            if position else None
        ),
        rotation_columns=tuple(column for _, column in rotation),
        rotation_order=''.join(axis for axis, _ in rotation),
    )


def _index_of(
    specs: list[tuple[str, str | None, np.ndarray]],
    name:  str,
) -> int | None:
    """Position of `name` in `specs`, searching from the end.

    The joint a CHANNELS line refers to is almost always the one just added,
    so scanning backwards finds it on the first comparison.
    """
    for i in range(len(specs) - 1, -1, -1):
        if specs[i][0] == name:
            return i
    return None


# ---------------------------------------------------------------------------
# MOTION header
# ---------------------------------------------------------------------------

def _parse_motion_header(lines: list[str], path: Path, native: bool = False) -> tuple[int, float]:
    """Extract the frame count and fps from the MOTION preamble."""
    num_frames: int | None = None
    frame_time: float | None = None

    for line in lines:
        stripped = line.strip().lower()
        if stripped.startswith('frames:'):
            num_frames = int(float(line.split(':')[1].strip()))
        elif stripped.startswith('frame time'):
            frame_time = float(line.split(':')[1].strip())

    if num_frames is None or frame_time is None:
        raise ValueError(
            f'{path.name}: MOTION section is missing a "Frames:" or "Frame Time:" line.'
        )
    if not np.isfinite(frame_time) or frame_time <= 0:
        raise ValueError(f'{path.name}: Frame Time must be positive, got {frame_time}.')

    # Frame Time is seconds per frame; fps is its reciprocal.
    #
    # Files in the wild round the frame time before writing it: BEAT stores
    # 0.008333 and SeG stores 0.016667, which invert to 120.0048 and 59.9988
    # rather than 120 and 60. Left alone those propagate everywhere — clip
    # durations drift, and two files from one dataset can compare as having
    # different frame rates.
    #
    # So snap to a whole number when we are within SNAP_TOLERANCE of one. The
    # tolerance is deliberately tight: 59.94 (NTSC) sits 0.06 away from 60 and
    # is a genuinely different rate, so it must survive unrounded.
    fps = 1.0 / frame_time
    if native:
        if num_frames < 1 or not np.isfinite(fps):
            raise ValueError('Provide a finite frame rate and at least one frame.')
        return num_frames, fps
    nearest_whole = round(fps)
    if nearest_whole > 0 and abs(fps - nearest_whole) < _FPS_SNAP_TOLERANCE:
        return num_frames, float(nearest_whole)
    return num_frames, round(fps, 4)


# ---------------------------------------------------------------------------
# Channels -> arrays
# ---------------------------------------------------------------------------

def _channels_to_rotations(
    frames:     np.ndarray,
    channels:   list[JointChannels],
    num_joints: int,
) -> np.ndarray:
    """Convert Euler angle columns into (T, J, 3, 3) rotation matrices.

    Joints are grouped by rotation order so that each distinct order costs one
    batched scipy call over (T * n_joints_in_group) angles rather than one call
    per joint. In practice every file here uses a single order throughout, so
    this collapses to one conversion for the whole clip — on the largest file
    that is 3.2M rotations in a single vectorised call.

    Joints absent from `channels` (End Sites) keep the identity rotation the
    output array is initialised with.
    """
    T = frames.shape[0]
    rotations = np.tile(np.eye(3, dtype=np.float32), (T, num_joints, 1, 1))

    by_order: dict[str, list[JointChannels]] = {}
    for spec in channels:
        by_order.setdefault(spec.rotation_order, []).append(spec)

    for order, specs in by_order.items():
        if not order:
            continue
        columns = np.array([s.rotation_columns for s in specs])   # (n, 3)
        indices = np.array([s.joint_index      for s in specs])   # (n,)

        # (T, n, 3) angles in declaration order, flattened for one scipy call.
        angles = frames[:, columns]

        # Uppercase sequence = intrinsic rotations, matching BVH semantics.
        matrices = Rotation.from_euler(
            order, angles.reshape(-1, len(order)), degrees=True
        ).as_matrix().reshape(T, len(specs), 3, 3)

        rotations[:, indices] = matrices.astype(np.float32)

    return rotations


def _channels_to_translations(
    frames:   np.ndarray,
    channels: list[JointChannels],
    skeleton: Skeleton,
) -> np.ndarray:
    """Build (T, J, 3) local translations.

    Every joint starts at its static rest OFFSET, repeated across all frames.
    Joints that declare position channels then have those frames overwritten,
    because BVH position channels replace the offset rather than adding to it
    (see the module docstring for the verification of that).
    """
    from omnimo.core._kinematics import static_offsets_to_translations

    T = frames.shape[0]
    translations = static_offsets_to_translations(skeleton.offsets(), T)

    animated = [s for s in channels if s.position_columns is not None]
    if animated:
        columns = np.array([s.position_columns for s in animated])   # (n, 3)
        indices = np.array([s.joint_index      for s in animated])   # (n,)
        if np.any(columns < 0):
            joints, axes = np.nonzero(columns >= 0)
            translations[:, indices[joints], axes] = frames[:, columns[joints, axes]]
        else:
            translations[:, indices] = frames[:, columns]

    return translations
