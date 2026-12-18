"""
omnimo/core/_bvh_io.py

BVH writing — turning a MotionClip back into a file other tools can open.

This is the export counterpart to `_omni_io`, not to `parsers/_bvh.py`.
Reading BVH is a *parsing* concern: it decodes whatever conventions a dataset
happened to use. Writing is a *clip* concern, and there is exactly one set of
conventions to write, chosen here.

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
    mirror = (
        np.diag(np.asarray(_BVH_BASIS_MIRROR, dtype=np.float64))
        if mirror_to_bvh_basis
        else np.eye(3)
    )

    offsets      = _rest_offsets(skeleton, mirror, unit_scale)
    translations = _local_translations(clip, mirror, unit_scale, translation_channels)
    angles       = _euler_angles(clip, mirror, order)

    animated = (
        {skeleton.root.index}
        if translation_channels == 'root'
        else {j.index for j in skeleton.joint_list}
    )

    text = _hierarchy_block(skeleton, offsets, order, animated)
    text += _motion_block(clip, translations, angles, animated, skeleton, precision)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')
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
        lines.append(f'{pad}{head} {joint.name}')
        lines.append(f'{pad}{{')

        inner = _INDENT * (depth + 1)
        x, y, z = offsets[joint.index]
        lines.append(f'{inner}OFFSET {x:.6f} {y:.6f} {z:.6f}')
        lines.append(f'{inner}{_channel_names(order, joint.index in animated)}')

        if joint.children:
            for child in joint.children:
                emit(child, depth + 1)
        else:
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

    header = (
        'MOTION\n'
        f'Frames: {clip.num_frames}\n'
        f'Frame Time: {1.0 / clip.fps:.10f}\n'
    )

    # Apply a single format string per row to limit Python call overhead.
    row_format = ' '.join([f'%.{precision}f'] * matrix.shape[1])
    rows = '\n'.join(map(row_format.__mod__, map(tuple, matrix)))
    return header + rows + '\n'


def _depth_first_indices(skeleton: Skeleton) -> list[int]:
    """Joint indices in the order `_hierarchy_block` emits them."""
    order: list[int] = []

    def walk(joint: Joint) -> None:
        order.append(joint.index)
        for child in joint.children:
            walk(child)

    walk(skeleton.root)
    return order
