"""Correct rig-level rest orientation before fitting individual joints."""

from __future__ import annotations

import numpy as np

from omnimo.core.skeleton import Skeleton

# Joints the body frame is built from, by SJS name. Hips-to-head gives the
# vertical; the two upper arms give the lateral. Upper *arms*, not shoulders:
# BEAT places both collarbones at the same offset, so the shoulders carry no
# lateral information at all -- which is the same degeneracy that breaks the
# per-joint fit.
FRAME_JOINTS = ('Hips', 'Head', 'LeftUpperArm', 'RightUpperArm')

# Below this, a difference is a rest-pose detail and belongs to the per-joint
# fit. Above it, the rig as a whole is turned. The gap is wide: the turns seen
# in practice are 90 or 180 degrees, and per-joint rest differences across the
# six supported rigs are single digits once the basis mirror is applied.
GROSS_TURN_DEGREES = 30.0

# How far the turn's axis may sit from the rig's own vertical. Only a turn about
# the vertical is corrected here; anything else is visible to the per-joint fit
# and is left to it. See the module docstring for what happened when it wasn't.
VERTICAL_AXIS_TOLERANCE_DEGREES = 15.0


def rest_positions(skeleton: Skeleton) -> np.ndarray:
    """(J, 3) joint positions of the rest pose, root at the origin.

    Forward kinematics with identity rotations everywhere, which reduces to
    accumulating offsets down each chain. `joint_list` is topologically
    ordered, so one pass is enough.
    """
    positions = np.zeros((len(skeleton), 3), dtype=np.float64)
    for joint in skeleton.joint_list:
        if joint.parent is not None:
            positions[joint.index] = positions[joint.parent.index] + joint.offset
    return positions


def body_frame(
    positions: np.ndarray,
    hips: int,
    head: int,
    left_arm: int,
    right_arm: int,
) -> np.ndarray | None:
    """(3, 3) orthonormal frame of a body, or None if the joints are degenerate.

    Columns are lateral, vertical and their cross product. Built from positions
    rather than from any bone's own axes: a joint's axes are whatever the rig
    author chose, while the line between the two upper arms means the same thing
    on every skeleton.
    """
    up = positions[head] - positions[hips]
    lateral = positions[left_arm] - positions[right_arm]

    if np.linalg.norm(up) < 1e-6 or np.linalg.norm(lateral) < 1e-6:
        return None

    up = up / np.linalg.norm(up)
    lateral = lateral - (lateral @ up) * up
    if np.linalg.norm(lateral) < 1e-6:          # arms straight above the head
        return None
    lateral = lateral / np.linalg.norm(lateral)

    return np.column_stack([lateral, up, np.cross(lateral, up)])


def rotation_axis(rotation: np.ndarray) -> np.ndarray:
    """Unit axis of a rotation matrix, valid at every angle including 180.

    The usual trick — reading the axis off the antisymmetric part — silently
    returns nothing at exactly 180 degrees, where that part vanishes. Which is
    the angle this module exists to handle, and the reason the first
    measurement of the BEAT defect reported a meaningless axis. At 180 degrees
    `R = 2nnᵀ - I`, so `R + I` is `2nnᵀ` and every non-zero column is the axis.
    """
    antisymmetric = np.array([
        rotation[2, 1] - rotation[1, 2],
        rotation[0, 2] - rotation[2, 0],
        rotation[1, 0] - rotation[0, 1],
    ])
    norm = np.linalg.norm(antisymmetric)
    if norm > 1e-6:
        return antisymmetric / norm

    outer = rotation + np.eye(3)
    column = outer[:, int(np.argmax(np.linalg.norm(outer, axis=0)))]
    return column / (np.linalg.norm(column) + 1e-12)


def rig_turn(
    sjs_skeleton:    Skeleton,
    source_skeleton: Skeleton,
    sjs_to_source:   dict[str, str],
    basis_mirror:    tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray | None:
    """The gross rotation this file's rig needs, in the source's own basis.

    Returns (3, 3) float64, or None when the rig is already upright-and-forward
    within `GROSS_TURN_DEGREES` or the frame joints are missing. None means
    "change nothing", which is the answer for every well-behaved file.

    `basis_mirror` matches `BaseParser.SOURCE_BASIS_MIRROR` and is applied to
    the source the same way `rest_alignment_rotations` applies it, so both
    frames are compared in one basis.
    """
    try:
        sjs_index = [sjs_skeleton.joint(n).index for n in FRAME_JOINTS]
    except KeyError:
        return None

    if any(n not in sjs_to_source for n in FRAME_JOINTS):
        return None
    try:
        source_index = [
            source_skeleton.joint(sjs_to_source[n]).index for n in FRAME_JOINTS
        ]
    except KeyError:
        return None

    mirror = np.asarray(basis_mirror, dtype=np.float64)

    target = body_frame(rest_positions(sjs_skeleton), *sjs_index)
    actual = body_frame(rest_positions(source_skeleton) * mirror, *source_index)
    if target is None or actual is None:
        return None

    # Rotation carrying the file's frame onto the reference one, in the mirrored
    # basis both were measured in.
    mirrored_turn = target @ actual.T

    degrees = np.degrees(
        np.arccos(np.clip((np.trace(mirrored_turn) - 1.0) / 2.0, -1.0, 1.0))
    )
    if degrees < GROSS_TURN_DEGREES:
        return None

    # Only a turn about the rig's own vertical, which is the one the per-joint
    # fit is blind to. `target` column 1 is the reference vertical, so this does
    # not assume which axis is up.
    alignment = abs(rotation_axis(mirrored_turn) @ target[:, 1])
    if alignment < np.cos(np.radians(VERTICAL_AXIS_TOLERANCE_DEGREES)):
        return None

    # Back into the source's own basis. The mirror is diagonal and its own
    # inverse, so conjugating by it moves the rotation across; the result is
    # still a proper rotation because the two sign flips cancel in the
    # determinant.
    signs = np.diag(mirror)
    return signs @ mirrored_turn @ signs


def turn_skeleton(skeleton: Skeleton, turn: np.ndarray) -> Skeleton:
    """A copy of `skeleton` with every rest offset rotated by `turn`.

    A new Skeleton rather than a mutation: the caller still hands the original
    out through `parse_with_source`, and a source rig that silently changed
    shape under it would be a nasty surprise.
    """
    specs = [
        (
            joint.name,
            joint.parent.name if joint.parent is not None else None,
            (turn @ joint.offset).astype(np.float32),
        )
        for joint in skeleton.joint_list
    ]
    return Skeleton.from_hierarchy(specs, source_file=skeleton.source_file)


def turn_world_rotations(world_rotations: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """(T, J, 3, 3) world rotations re-expressed for a turned rest skeleton.

    Right-multiplying by the transpose is what keeps the world pose fixed. With
    `offset' = M @ offset` and `R_world' = R_world @ M.T`, every joint position
    is unchanged:

        R_world'[parent] @ offset'[child]
            = R_world[parent] @ M.T @ M @ offset[child]
            = R_world[parent] @ offset[child]

    So the character does not move; only the parameterisation changes. This is
    applied to *world* rotations, which is why there is no special case for the
    root -- in local form the root would need `R @ M.T` while every other joint
    needs `M @ R @ M.T`, and getting that asymmetry wrong is exactly the sort of
    bug this module exists to prevent.
    """
    return world_rotations @ turn.T.astype(world_rotations.dtype)
