"""
omnimo/core/_kinematics.py

Forward kinematics — turning a joint hierarchy plus local rotations into
world-space joint positions.

This module is deliberately free of any OmniMo types.  It takes plain numpy
arrays and a parent-index array, which makes it trivial to unit-test against
hand-computed answers and keeps the maths in one readable place.

Rotation convention
-------------------
OmniMo uses the **column-vector** convention throughout:

    v_rotated = R @ v            (v is a column vector, shape (3,))

Everything below follows from that single choice.  Getting this wrong is
silent — the arrays keep their shapes and the skeleton merely bends into an
implausible pose — so it is stated once here and never re-derived elsewhere.

The two FK equations
--------------------
For a child joint ``c`` with parent ``p``:

    R_world[c] = R_world[p] @ R_local[c]                        ... (1)
    t_world[c] = t_world[p] + R_world[p] @ t_local[c]           ... (2)

Reading (1): to express the child's orientation in world space, first apply
the child's rotation *within the parent's frame*, then carry the result out
to world space through the parent.  Under the column-vector convention the
transform applied **last** sits on the **left**, hence ``R_world[p]`` leads.

Reading (2): the child hangs off the parent by a fixed local translation
``t_local[c]`` (its rest offset, plus any per-frame translation channel).
That translation is expressed in the *parent's* frame, so it must be rotated
into world space by the parent's world rotation before being added to the
parent's world position.

Note that (2) uses ``R_world[p]``, not ``R_world[c]``: a joint's own rotation
spins its children about it, but does not move the joint itself.

For the root, both equations degenerate to ``R_world = R_local`` and
``t_world = t_local`` — there is no parent to inherit from.

Why a Python loop over joints is fine
-------------------------------------
The loop below runs once per *joint* (52 for SJS, 83 for the largest source
skeleton), not once per frame.  Each iteration is a single batched matmul
over all T frames at once, so a 38,000-frame clip costs 83 numpy calls, not
38,000.  The joint count is small and fixed; the frame count is large and
vectorised.  That is the right split.

The loop cannot be removed entirely: joint ``c`` genuinely depends on the
already-computed world transform of joint ``p``, so the joint axis is
sequential by nature.  It is cheap because ``joint_list`` is in topological
order, which guarantees every parent is finished before its children start.
"""

from __future__ import annotations

import numpy as np


def forward_kinematics(
    local_rotations:    np.ndarray,
    local_translations: np.ndarray,
    parent_indices:     np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space joint transforms from local ones.

    Parameters
    ----------
    local_rotations : (T, J, 3, 3) float
        Each joint's rotation *relative to its parent*, as a rotation matrix.
    local_translations : (T, J, 3) float
        Each joint's translation relative to its parent, expressed in the
        parent's frame.  For a typical skeleton this is just the rest-pose
        bone offset broadcast across all T frames; for joints that carry
        per-frame translation channels (the root of every BVH, and *every*
        joint in the Talking-With-Hands files) it is the animated value.
        Passing it per-frame rather than as a static (J, 3) offset is what
        lets one code path serve both cases.
    parent_indices : (J,) int
        ``parent_indices[j]`` is the array index of joint ``j``'s parent, or
        ``-1`` if ``j`` is the root.  Must be in topological order, i.e.
        ``parent_indices[j] < j`` for every non-root ``j``.

    Returns
    -------
    world_positions : (T, J, 3) float32
    world_rotations : (T, J, 3, 3) float32
        Returned as well as the positions because callers that need to
        re-express rotations in world space (coordinate transforms, retarget
        checks) would otherwise have to recompute this whole loop.

    Raises
    ------
    ValueError
        If ``parent_indices`` is not topologically ordered.  This is checked
        rather than assumed because a violation produces plausible-looking
        output built on uninitialised parent transforms — the exact class of
        bug that is expensive to find later.
    """
    T, J = local_rotations.shape[:2]

    # Guard the ordering invariant the loop relies on.  A parent that appears
    # after its child would be read while still zero-filled, silently
    # collapsing that subtree onto the origin.
    non_root = parent_indices >= 0
    child_idx = np.arange(J)
    if np.any(parent_indices[non_root] >= child_idx[non_root]):
        offenders = child_idx[non_root][parent_indices[non_root] >= child_idx[non_root]]
        raise ValueError(
            f'parent_indices is not topologically ordered: joints {offenders.tolist()} '
            f'appear before their parents. Build the skeleton with a BFS/DFS from the '
            f'root so that every parent occupies a lower index than its children.'
        )

    world_rotations = np.zeros((T, J, 3, 3), dtype=np.float32)
    world_positions = np.zeros((T, J, 3),    dtype=np.float32)

    for j in range(J):
        p = parent_indices[j]

        if p < 0:
            # Root: nothing to inherit, local transform *is* the world transform.
            world_rotations[:, j] = local_rotations[:, j]
            world_positions[:, j] = local_translations[:, j]
            continue

        # (1) R_world[c] = R_world[p] @ R_local[c]
        # Batched over T: (T,3,3) @ (T,3,3) -> (T,3,3).
        world_rotations[:, j] = world_rotations[:, p] @ local_rotations[:, j]

        # (2) t_world[c] = t_world[p] + R_world[p] @ t_local[c]
        # einsum spells out "matrix times column vector, batched over frames":
        #   t -> frame, i -> output axis, k -> summed input axis.
        # Equivalent to (world_rotations[:, p] @ local_translations[:, j, :, None])[..., 0]
        # but without materialising the trailing singleton axis.
        rotated_offset = np.einsum(
            'tik,tk->ti', world_rotations[:, p], local_translations[:, j]
        )
        world_positions[:, j] = world_positions[:, p] + rotated_offset

    return world_positions, world_rotations


def static_offsets_to_translations(
    offsets:    np.ndarray,
    num_frames: int,
) -> np.ndarray:
    """Broadcast a skeleton's static rest offsets into per-frame translations.

    Convenience for the common case where only the root is animated in
    translation and every other joint sits at its fixed bone offset.

    Parameters
    ----------
    offsets : (J, 3) float
        Rest-pose bone offsets, e.g. from ``Skeleton.offsets()``.
    num_frames : int
        Number of frames T to broadcast across.

    Returns
    -------
    (T, J, 3) float32

    Notes
    -----
    Uses ``np.broadcast_to`` + ``copy`` rather than ``np.tile`` so the intent
    ("same offsets every frame") is explicit.  The copy is deliberate: the
    caller usually overwrites the root row with a real trajectory, and
    writing into a zero-stride broadcast view would scribble across all
    frames at once.
    """
    return np.broadcast_to(
        offsets.astype(np.float32), (num_frames, *offsets.shape)
    ).copy()
