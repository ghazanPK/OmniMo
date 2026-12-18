"""
omnimo/core/_bvh_io.py

BVH writing — turning a MotionClip back into a file other tools can open.

This is the export counterpart to `_omni_io`, not to `parsers/_bvh.py`.
Reading BVH decodes the file conventions. Native clips can retain these
conventions on export. The defaults described below apply to SJS clips.

Why this exists
---------------
`.omni` is for round-tripping inside OmniMo. BVH is for getting out: Blender,
MotionBuilder, Maya and Unity all import it, which makes it the practical
bridge to an actual render. The usual route is

    MotionClip -> .bvh -> (Blender) -> .fbx -> Unity

Two conversions have to happen on the way out, and getting either wrong
produces a file that looks structurally perfect and animates wrongly.

1. Handedness
-------------
The SJS rig is modelled on Unity's Humanoid and is **left-handed**: facing
+Z, the character's left is at -X, which is why `unity_humanoid.yaml` puts
`LeftUpperArm` at -0.12. BVH is **right-handed**, so every importer will read
-X as the character's *right*.

Written unmirrored, the file is a perfect mirror image: the left arm gestures
on the right, and — because a mirror preserves every bone length, every joint
angle and every velocity — nothing downstream can detect it. Only a human
watching the render can.

So positions are written as `M p` and rotations as `M R M` with
`M = diag(-1, 1, 1)`, exactly undoing `BaseParser.SOURCE_BASIS_MIRROR`.
`det(M R M) = det(R)`, so no reflection leaks into the rotation data.

2. Units
--------
SJS is metres — a 0.1 m lower-spine bone, a root about 1 m up. Most BVH in
the wild is centimetres. Blender and Unity are both metre-native, so writing
metres and importing at scale 1.0 gives a correctly proportioned 1.7 m
character with no scaling step anywhere, which is why `unit_scale` defaults
to 1.0. Pass 100.0 for a consumer that assumes the centimetre convention.

What is reconstructed rather than stored
----------------------------------------
A `MotionClip` holds local *rotations* and world *positions*; BVH wants local
rotations and local translations. For every non-root joint the local
translation is the skeleton's static rest offset, which is exactly how
`BaseParser` builds an SJS clip, so the reconstruction is lossless there. A
source-skeleton clip from a rig that animates translation on every joint
(Talking-With-Hands does) needs `translation_channels='all'`, which recovers
the per-frame values from the world positions instead.

End Sites are synthesised. BVH requires every leaf to declare one, and a
`MotionClip` has no concept of a bone terminator, so each leaf gets an End
Site continuing along its own offset. That is a rendering convenience, not
data from the source file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from omnimo.core.clip import MotionClip
    from omnimo.core.skeleton import Joint, Skeleton

# Undoes BaseParser.SOURCE_BASIS_MIRROR. M is its own inverse.
_BVH_BASIS_MIRROR = (-1.0, 1.0, 1.0)

# Use a consistent Euler order for CHANNELS and the exported angles.
_DEFAULT_ROTATION_ORDER = 'ZXY'

_INDENT = '\t'


def write_bvh(
    clip:                MotionClip,
    path:                str | Path,
    rotation_order:      str = _DEFAULT_ROTATION_ORDER,
    unit_scale:          float = 1.0,
    mirror_to_bvh_basis: bool = True,
    translation_channels: Literal['root', 'all'] = 'root',
    precision:           int = 6,
    *,
    native:              bool | None = None,
) -> Path:
    """Write a MotionClip as a BVH file.

    Parameters
    ----------
    clip : the clip to export. Any skeleton — SJS or a source rig.
    path : destination; a `.bvh` suffix is added if missing.
    rotation_order : channel order to declare and write, e.g. 'ZXY'. Any
        permutation of XYZ is valid; the Euler angles are generated to match
        whatever is declared, so a reader following the format gets the same
        rotations back.
    unit_scale : multiplies every translation. 1.0 writes the clip's own
        units, which for SJS is metres — correct for Blender and Unity at
        import scale 1.0. Use 100.0 for tools that assume centimetres.
    mirror_to_bvh_basis : convert the left-handed SJS basis to right-handed
        BVH. Leave enabled for any clip produced by a parser in this library.
        Disable only for a clip already in a right-handed basis, or the export
        comes out mirrored.
    translation_channels : 'root' writes position channels on the root alone
        and relies on static OFFSETs elsewhere, which is standard BVH and
        exact for SJS clips. 'all' writes them on every joint, recovering
        per-frame translation for rigs that animate it.
    precision : decimal places for the MOTION block.
    native : preserve the input layout on clips read by omnimo.load.
        Inferred from metadata unless explicitly disabled. Native mode
        leaves the basis unchanged and supports explicit unit scaling.

    Returns
    -------
    The path written.

    Example
    -------
    >>> write_bvh(clip, 'out/example.bvh')
    """
    path = Path(path)
    if path.suffix.lower() != '.bvh':
        path = path.with_suffix('.bvh')

    order = rotation_order.upper()
    if sorted(order) != ['X', 'Y', 'Z']:
        raise ValueError(
            f'rotation_order must be a permutation of X, Y and Z, got {rotation_order!r}.'
        )
    if translation_channels not in ('root', 'all'):
        raise ValueError(
            f"translation_channels must be 'root' or 'all', got {translation_channels!r}."
        )

    skeleton = clip.skeleton
    layout = clip.metadata.tags.get('native_bvh') if native is not False else None
    if native and layout is None:
        raise ValueError('Native BVH export requires channel metadata from omnimo.load.')
    if not len(clip) or not np.isfinite(clip.fps) or clip.fps <= 0:
        raise ValueError('BVH requires at least one frame and a positive finite FPS.')
    if not np.isfinite(unit_scale) or unit_scale <= 0:
        raise ValueError('Choose a positive finite unit_scale.')
    if clip.metadata.coordinate_space != 'world':
        raise ValueError('Invert coordinate changes to world positions before BVH export.')
    mirror = (
        np.diag(np.asarray(_BVH_BASIS_MIRROR, dtype=np.float64))
        if mirror_to_bvh_basis and layout is None
        else np.eye(3)
    )

    offsets      = _rest_offsets(skeleton, mirror, unit_scale)
    if layout is None:
        translations = _local_translations(clip, mirror, unit_scale, translation_channels)
        angles = _euler_angles(clip, mirror, order)
        animated = (
            {skeleton.root.index}
            if translation_channels == 'root'
            else {j.index for j in skeleton.joint_list}
        )
        text = _hierarchy_block(skeleton, offsets, order, animated)
        text += _motion_block(clip, translations, angles, animated, skeleton, precision)
    else:
        if order != _DEFAULT_ROTATION_ORDER or translation_channels != 'root':
            raise ValueError('Set native=False to reformat channel declarations.')
        matrix = _native_matrix(clip, layout, unit_scale)
        text = _hierarchy_block(skeleton, offsets, order, set(), layout)
        text += _format_motion(clip, matrix, precision)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    return path


# ---------------------------------------------------------------------------
# Geometry preparation
# ---------------------------------------------------------------------------

def _rest_offsets(skeleton: Skeleton, mirror: np.ndarray, unit_scale: float) -> np.ndarray:
    """(J, 3) rest offsets in the BVH basis and units."""
    return (skeleton.offsets().astype(np.float64) @ mirror) * unit_scale


def _euler_angles(clip: MotionClip, mirror: np.ndarray, order: str) -> np.ndarray:
    """(T, J, 3) Euler angles in degrees, ordered to match the declared channels.

    `R' = M R M` re-expresses each local rotation in the right-handed basis.
    Local rotations transform exactly like world ones here because both the
    joint and its parent are mirrored by the same M, so the M's between them
    cancel.

    scipy's uppercase sequence means *intrinsic* rotations, which is BVH's
    semantics and the same convention `parsers/_bvh.py` reads with — so
    `from_euler(order, as_euler(order, R))` returns R and the round trip is
    exact.
    """
    poses = clip.poses.astype(np.float64)
    if not np.allclose(mirror, np.eye(3)):
        poses = mirror @ poses @ mirror

    T, J = poses.shape[0], poses.shape[1]
    return (
        Rotation.from_matrix(poses.reshape(-1, 3, 3))
        .as_euler(order, degrees=True)
        .reshape(T, J, 3)
    )


def _local_translations(
    clip:       MotionClip,
    mirror:     np.ndarray,
    unit_scale: float,
    mode:       str,
) -> np.ndarray:
    """(T, J, 3) per-frame local translations in the BVH basis and units.

    The root's local translation is its world position, since it has no
    parent. For 'all', every other joint's is recovered from world space as

        t[j] = R_world[parent]^T (p[j] - p[parent])

    which needs the world rotations, so FK is run over the clip's own local
    rotations to get them.
    """
    skeleton = clip.skeleton
    positions = clip.positions.astype(np.float64)
    T, J = positions.shape[0], positions.shape[1]

    translations = np.zeros((T, J, 3), dtype=np.float64)
    translations[:, skeleton.root.index] = positions[:, skeleton.root.index]

    if mode == 'all':
        from omnimo.core._kinematics import forward_kinematics

        _, world_rotations = forward_kinematics(
            clip.poses,
            np.broadcast_to(
                skeleton.offsets().astype(np.float32), (T, J, 3)
            ).copy(),
            skeleton.parent_indices(),
        )
        for joint in skeleton.joint_list:
            if joint.parent is None:
                continue
            delta = positions[:, joint.index] - positions[:, joint.parent.index]
            parent_world = world_rotations[:, joint.parent.index].astype(np.float64)
            translations[:, joint.index] = np.einsum(
                'tji,tj->ti', parent_world, delta
            )

    return (translations @ mirror) * unit_scale


# ---------------------------------------------------------------------------
# HIERARCHY block
# ---------------------------------------------------------------------------

def _channel_names(order: str, with_position: bool) -> str:
    """The CHANNELS declaration for one joint.

    Position channels are written XYZ — a translation's components are
    order-independent once labelled. Rotation channels follow `order`, because
    for those the declared order *is* the composition order.
    """
    rotation = ' '.join(f'{axis}rotation' for axis in order)
    if with_position:
        return f'CHANNELS 6 Xposition Yposition Zposition {rotation}'
    return f'CHANNELS 3 {rotation}'


def _end_site_offset(joint: Joint, offsets: np.ndarray) -> np.ndarray:
    """Where to terminate a leaf chain.

    BVH requires every leaf to declare an End Site, and a MotionClip carries
    no bone terminators, so one is synthesised by continuing along the leaf's
    own offset. A leaf sitting exactly on its parent would give a zero-length
    terminator that some importers reject, so that case falls back to a small
    offset along +Y.
    """
    own = offsets[joint.index]
    if float(np.linalg.norm(own)) > 1e-9:
        return own
    scale = float(np.abs(offsets).max()) or 1.0
    return np.array([0.0, 0.05 * scale, 0.0])


def _hierarchy_block(
    skeleton: Skeleton,
    offsets:  np.ndarray,
    order:    str,
    animated: set[int],
    layout:   dict | None = None,
) -> str:
    """Render the HIERARCHY section by walking the tree depth-first.

    BVH nesting *is* the parent relation, so the tree has to be emitted
    depth-first rather than in index order — which also makes the result
    readable back by `parsers/_bvh.py`, whose parser assumes exactly this.
    """
    lines = ['HIERARCHY']

    def emit(joint: Joint, depth: int) -> None:
        pad  = _INDENT * depth
        head = 'ROOT' if joint.parent is None else 'JOINT'
        end_site = layout is not None and joint.name in layout['end_sites']
        lines.append(f'{pad}End Site' if end_site else f'{pad}{head} {joint.name}')
        lines.append(f'{pad}{{')

        inner = _INDENT * (depth + 1)
        x, y, z = offsets[joint.index]
        lines.append(f'{inner}OFFSET {x:.9g} {y:.9g} {z:.9g}')
        if layout is None:
            lines.append(f'{inner}{_channel_names(order, joint.index in animated)}')
        elif not end_site:
            names = layout['channels'][joint.name]
            lines.append(f'{inner}CHANNELS {len(names)} ' + ' '.join(names))

        if joint.children:
            for child in joint.children:
                emit(child, depth + 1)
        elif layout is None:
            ex, ey, ez = _end_site_offset(joint, offsets)
            lines.append(f'{inner}End Site')
            lines.append(f'{inner}{{')
            lines.append(f'{inner}{_INDENT}OFFSET {ex:.6f} {ey:.6f} {ez:.6f}')
            lines.append(f'{inner}}}')

        lines.append(f'{pad}}}')

    emit(skeleton.root, 0)
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# MOTION block
# ---------------------------------------------------------------------------

def _motion_block(
    clip:         MotionClip,
    translations: np.ndarray,
    angles:       np.ndarray,
    animated:     set[int],
    skeleton:     Skeleton,
    precision:    int,
) -> str:
    """Render the MOTION section.

    Column order must match the CHANNELS declarations exactly, and those were
    emitted depth-first, so the same traversal order is rebuilt here rather
    than assuming it equals the skeleton's index order. For a skeleton parsed
    from BVH the two coincide; for one built any other way they need not.
    """
    dfs = _depth_first_indices(skeleton)

    blocks = []
    for index in dfs:
        if index in animated:
            blocks.append(translations[:, index])
        blocks.append(angles[:, index])

    matrix = np.concatenate(blocks, axis=1)            # (T, total_channels)
    return _format_motion(clip, matrix, precision)


def _format_motion(clip: MotionClip, matrix: np.ndarray, precision: int) -> str:
    if not np.isfinite(matrix).all():
        raise ValueError('BVH motion must contain only finite values.')

    header = (
        'MOTION\n'
        f'Frames: {clip.num_frames}\n'
        f'Frame Time: {1.0 / clip.fps:.17g}\n'
    )

    # Apply a single format string per row to limit Python call overhead.
    row_format = ' '.join([f'%.{precision}f'] * matrix.shape[1])
    rows = '\n'.join(map(row_format.__mod__, map(tuple, matrix)))
    return header + rows + '\n'


def _native_matrix(clip: MotionClip, layout: dict, unit_scale: float) -> np.ndarray:
    """Restore the source column order, including interleaved position axes."""
    channels = layout['channels']
    ends = set(layout['end_sites'])
    if set(channels) | ends != set(clip.skeleton.joints) or ends.intersection(channels):
        raise ValueError('Native hierarchy changed. Export the complete original rig.')
    original = clip.metadata.tags.get('_native_values')
    width = sum(len(names) for names in channels.values())
    if original is not None and original.shape != (len(clip), width):
        raise ValueError('Native channel timing changed. Use the original clip or resample it.')
    legal = {axis + kind for axis in 'XYZ' for kind in ('rotation', 'position')}
    translations = _local_translations(clip, np.eye(3), 1.0, 'all')
    columns: list[np.ndarray] = []
    for index in _depth_first_indices(clip.skeleton):
        joint = clip.skeleton.joint_list[index]
        if joint.name in ends:
            if joint.children or joint.parent is None:
                raise ValueError('End Sites must be terminal joints.')
            continue
        names = channels[joint.name]
        if not legal.issuperset(names) or len(set(names)) != len(names):
            raise ValueError('Invalid native BVH channel declarations.')
        rotation = [i for i, name in enumerate(names) if name.endswith('rotation')]
        order = ''.join(names[i][0] for i in rotation)
        angles = _native_angles(
            clip.poses[:, index], order,
            original[:, [len(columns) + i for i in rotation]] if original is not None else None,
        )
        for i, name in enumerate(names):
            if i in rotation:
                columns.append(angles[:, rotation.index(i)])
            else:
                values = translations[:, index, 'XYZ'.index(name[0])]
                if original is not None and joint.parent is not None:
                    # Undo FK roundoff for unchanged local translations.
                    previous = original[:, len(columns)]
                    values = np.where(np.isclose(values, previous, atol=1e-6, rtol=1e-6),
                                      previous, values)
                columns.append(values * unit_scale)
    return np.column_stack(columns)


def _native_angles(poses: np.ndarray, order: str, original: np.ndarray | None) -> np.ndarray:
    """Keep unedited winding, including multi-turn rotations and singular poses."""
    if not order:
        if not np.allclose(poses, np.eye(3), atol=1e-6):
            raise ValueError('This joint lacks rotation channels.')
        return np.empty((len(poses), 0))
    angles = np.empty((len(poses), len(order)))
    changed = np.ones(len(poses), dtype=bool)
    if original is not None:
        saved = Rotation.from_euler(order, original, degrees=True).as_matrix().astype(np.float32)
        changed = np.any(saved != poses, axis=(1, 2))
        angles[:] = original
    if not changed.any():
        return angles
    matrices = poses[changed].astype(float)
    if len(order) == 3:
        angles[changed] = Rotation.from_matrix(matrices).as_euler(order, degrees=True)
    else:
        # In A(a) B(b), the second axis is invariant under B. Project its
        # rotated direction into the plane normal to A to recover a. Apply
        # the symmetric argument to the inverse for b.
        axes = np.eye(3)
        a = axes['XYZ'.index(order[0])]
        b = axes['XYZ'.index(order[1])] if len(order) == 2 else np.roll(a, 1)
        cross = np.cross(a, b)
        v = matrices @ b
        angles[changed, 0] = np.degrees(np.arctan2(v @ cross, v @ b))
        if len(order) == 2:
            v = matrices.transpose(0, 2, 1) @ a
            angles[changed, 1] = np.degrees(np.arctan2(v @ cross, v @ a))
        result = Rotation.from_euler(order, angles[changed], degrees=True).as_matrix()
        if not np.allclose(result, matrices, atol=1e-6):
            raise ValueError('Edited pose exceeds the native rotation channels.')
    return angles


def _depth_first_indices(skeleton: Skeleton) -> list[int]:
    """Joint indices in the order `_hierarchy_block` emits them."""
    order: list[int] = []

    def walk(joint: Joint) -> None:
        order.append(joint.index)
        for child in joint.children:
            walk(child)

    walk(skeleton.root)
    return order
