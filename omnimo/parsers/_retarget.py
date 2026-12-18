"""Align source rest geometry to the shared joint space while retaining local rotations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from omnimo.core.skeleton import Joint, Skeleton

LEG_DIRECTION_JOINTS = frozenset({
    'LeftUpperLeg', 'LeftLowerLeg', 'RightUpperLeg', 'RightLowerLeg',
})
LIMB_DIRECTION_JOINTS = LEG_DIRECTION_JOINTS | frozenset({
    'LeftUpperArm', 'LeftLowerArm', 'RightUpperArm', 'RightLowerArm',
})


def anchor_spine_roll(
    skeleton: Skeleton,
    mapped: set[str],
    alignment: np.ndarray,
    parents: frozenset[str],
) -> np.ndarray:
    """Resolve a validated spine chain's free roll toward its chest branch.

    A single child fixes a direction, not a complete frame. An upstream anchor
    can leave a quarter-turn in a skinned intermediate spine, cancelled only at
    the chest. Work backwards from that anatomical branch instead. Preserve
    the old fitted direction exactly; this is not a new position fit and never
    estimates a neutral pose from observed motion.
    """
    if not parents <= {'Spine', 'Chest'}:
        raise ValueError('Spine roll anchoring only supports Spine and Chest')
    result = alignment.copy()
    for joint in reversed(skeleton.joint_list):
        if joint.name not in parents:
            continue
        if joint.name not in mapped:
            raise ValueError(f'{joint.name}: spine roll anchoring requires a mapped joint')
        children = _nearest_mapped_descendants(joint, mapped)
        if len(children) != 1 or children[0].name not in {'Chest', 'UpperChest'}:
            raise ValueError(f'{joint.name}: spine roll anchoring requires a chest descendant')
        child = children[0]
        direction = _unit(_offset_chain(child, joint.name))
        if np.linalg.norm(direction) < 1e-9:
            raise ValueError(f'{joint.name}: zero spine direction')
        anchor = result[child.index].astype(np.float64)
        fitted = alignment[joint.index].astype(np.float64) @ direction
        result[joint.index] = _minimal_swing(anchor @ direction, fitted) @ anchor
    return result


def _minimal_swing(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Shortest rotation between directions; deterministic at an ambiguous half-turn."""
    source, target = _unit(source), _unit(target)
    cosine = float(np.clip(source @ target, -1.0, 1.0))
    if cosine < -1.0 + 1e-10:
        axis = np.eye(3)[int(np.argmin(np.abs(source)))]
        axis = _unit(np.cross(source, axis))
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    x, y, z = np.cross(source, target)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + skew + skew @ skew / (1.0 + cosine)


def calibrate_body_directions(
    sjs_skeleton: Skeleton,
    source_skeleton: Skeleton,
    sjs_to_source: dict[str, str],
    alignment: np.ndarray,
    parents: frozenset[str],
    basis_mirror: tuple[float, float, float],
) -> np.ndarray:
    """Calibrate only explicitly selected single-child body frames.

    Branch/hand corrections are never propagated or refitted. Keeping their
    original Q freezes Hand/finger/Foot world rotations; wrist/ankle locals
    absorb the changed limb frames. Positions may change, as intended.
    """
    unknown = set(parents) - set(sjs_skeleton.joints)
    if unknown:
        raise ValueError(f'Unknown body direction joints: {sorted(unknown)}')
    result = alignment.copy()
    mapped = set(sjs_to_source)
    mirror = np.asarray(basis_mirror, dtype=np.float64)
    for joint in sjs_skeleton.joint_list:
        if joint.name not in parents:
            continue
        if (joint.parent is None or _in_the_hand(joint)
                or joint.name in {'LeftFoot', 'RightFoot', 'LeftToes', 'RightToes'}):
            raise ValueError(f'{joint.name}: body calibration cannot fit roots, hands or feet')
        if joint.name not in mapped:
            continue  # Optional source joints can be absent on a rig variant.
        children = _nearest_mapped_descendants(joint, mapped)
        if not children:
            continue
        if len(children) != 1:
            raise ValueError(f'{joint.name}: body calibration requires a single mapped child')
        child = children[0]
        source_parent = source_skeleton.joint(sjs_to_source[joint.name])
        source_child = source_skeleton.joint(sjs_to_source[child.name])
        if not _is_descendant(source_child, source_parent.name):
            continue
        a = _offset_chain(child, joint.name).astype(np.float64)
        b = _offset_chain(source_child, source_parent.name).astype(np.float64) * mirror
        if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-9:
            continue
        current = alignment[joint.index].astype(np.float64)
        result[joint.index] = (_minimal_swing(current @ a, b) @ current).astype(np.float32)
    return result


def calibrate_foot_endpoints(
    sjs_skeleton: Skeleton,
    source_skeleton: Skeleton,
    sjs_to_source: dict[str, str],
    alignment: np.ndarray,
    endpoints: dict[str, str],
    basis_mirror: tuple[float, float, float],
) -> np.ndarray:
    """Fit explicitly named foot frames to static source endpoints.

    A source End Site supplies a bone direction, not an observed toe joint.
    Only the Foot Q changes; toe local rotations/availability are untouched.
    This is separate from body calibration, which still refuses feet/branches.
    """
    result = alignment.copy()
    mirror = np.asarray(basis_mirror, dtype=np.float64)
    for foot, endpoint in endpoints.items():
        if foot not in {'LeftFoot', 'RightFoot'}:
            raise ValueError(f'{foot}: endpoint calibration only supports feet')
        if foot not in sjs_to_source:
            continue
        if endpoint not in source_skeleton.joints:
            raise ValueError(f'{foot}: missing source endpoint {endpoint}')
        source = source_skeleton.joint(sjs_to_source[foot])
        tip = source_skeleton.joint(endpoint)
        if tip.parent is not source or tip.children or not endpoint.endswith('_EndSite'):
            raise ValueError(f'{endpoint}: expected a direct leaf End Site of {source.name}')
        target = sjs_skeleton.joint(foot.replace('Foot', 'Toes'))
        if target.parent is not sjs_skeleton.joint(foot):
            raise ValueError(f'{foot}: expected a direct SJS toe endpoint')
        a = target.offset.astype(np.float64)
        b = tip.offset.astype(np.float64) * mirror
        if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-9:
            raise ValueError(f'{foot}: degenerate endpoint direction')
        current = alignment[sjs_skeleton.joint(foot).index].astype(np.float64)
        result[sjs_skeleton.joint(foot).index] = (
            _minimal_swing(current @ a, b) @ current
        ).astype(np.float32)
    return result


def _declared_axis_frame(
    current: np.ndarray,
    direction: np.ndarray,
    canonical_axis: np.ndarray,
    source_axis: np.ndarray,
) -> np.ndarray:
    """Resolve static roll without altering the already fitted outgoing ray."""
    current = np.asarray(current, dtype=np.float64)
    if (current.shape != (3, 3) or not np.isfinite(current).all()
            or not np.allclose(current.T @ current, np.eye(3), atol=1e-5, rtol=0)
            or np.linalg.det(current) <= 0):
        raise ValueError('Anatomical alignment requires a finite proper rotation')
    for vector in (direction, canonical_axis, source_axis):
        if (vector.shape != (3,) or not np.isfinite(vector).all()
                or np.linalg.norm(vector) <= 1e-12):
            raise ValueError('Anatomical alignment requires finite nonzero axes')
    along = direction / np.linalg.norm(direction)
    fitted = current @ along
    fitted = fitted / np.linalg.norm(fitted)
    target = canonical_axis - along * (canonical_axis @ along)
    actual = source_axis - fitted * (source_axis @ fitted)
    if (np.linalg.norm(target) / np.linalg.norm(canonical_axis) <= 1e-6
            or np.linalg.norm(actual) / np.linalg.norm(source_axis) <= 1e-6):
        raise ValueError('Anatomical reference axis is parallel to the bone')
    target, actual = target / np.linalg.norm(target), actual / np.linalg.norm(actual)
    return (np.column_stack([fitted, actual, np.cross(fitted, actual)])
            @ np.column_stack([along, target, np.cross(along, target)]).T)


def calibrate_palm_frames(
    skeleton: Skeleton,
    source: Skeleton,
    mapping: dict[str, str],
    alignment: np.ndarray,
    hands: frozenset[str],
    basis_mirror: tuple[float, float, float],
) -> np.ndarray:
    """Use declared palm landmarks, preserving one static frame per hand subtree.

    This is an explicit dataset policy, not a fit to observed wrist rotations.
    Missing landmarks leave that hand unchanged; degenerate declared geometry
    is refused. Availability of finger channels is never inferred here.
    """
    if hands - {'LeftHand', 'RightHand'}:
        raise ValueError('Palm frames only support LeftHand and RightHand')

    def frame(rig: Skeleton, names: dict[str, str], hand: str, mirror: np.ndarray) -> np.ndarray:
        wrist = names[hand]
        rays = [_offset_chain(rig.joint(names[hand.replace('Hand', finger + 'Proximal')]), wrist)
                * mirror for finger in ('Index', 'Middle', 'Little')]
        if any(not np.isfinite(ray).all() or np.linalg.norm(ray) <= 1e-12 for ray in rays):
            raise ValueError(f'{hand}: nonfinite or zero palm landmark ray')
        index, middle, little = rays
        cross = np.cross(index, little)
        if np.linalg.norm(cross) / (np.linalg.norm(index) * np.linalg.norm(little)) <= 1e-6:
            raise ValueError(f'{hand}: collinear palm landmarks')
        normal = _unit(cross)
        projected = middle - normal * (normal @ middle)
        if np.linalg.norm(projected) / np.linalg.norm(middle) <= 1e-6:
            raise ValueError(f'{hand}: middle ray is perpendicular to the palm plane')
        along = _unit(projected)
        return np.column_stack([along, np.cross(normal, along), normal])

    result = alignment.copy()
    identity = {name: name for name in skeleton.joints}
    for hand in sorted(hands):
        landmarks = [hand] + [hand.replace('Hand', finger + 'Proximal')
                              for finger in ('Index', 'Middle', 'Little')]
        if any(name not in mapping for name in landmarks):
            continue
        target = frame(skeleton, identity, hand, np.ones(3))
        origin = frame(source, mapping, hand, np.asarray(basis_mirror))
        wrist = origin @ target.T
        for joint in skeleton.joint_list:
            if joint.name == hand or any(ancestor.name == hand for ancestor in joint.ancestors()):
                result[joint.index] = wrist
    return result


def calibrate_anatomical_frames(
    skeleton: Skeleton,
    mapped: set[str],
    alignment: np.ndarray,
    hinge_axes: dict[str, tuple[float, float, float]],
    foot_axes: dict[str, tuple[float, float, float]],
) -> np.ndarray:
    """Apply only explicitly validated source hinge/foot frame conventions.

    Axes are declared in the mirrored source bone-local basis, never estimated
    from observed local rotation medians. Each Q preserves its fitted outgoing
    direction. Shoulders anchor to corrected upper arms; mapped hand subtrees
    inherit corrected forearms. Feet need their own complete frame: holding
    their world orientation can put a compensating half-turn into the ankle.
    Source temporal rotations, root trajectories and observation states are
    untouched. Missing mapped endpoints do not create new observations.
    """
    children = {side + parent: side + child for side in ('Left', 'Right')
                for parent, child in (('UpperLeg', 'LowerLeg'), ('LowerLeg', 'Foot'),
                                      ('UpperArm', 'LowerArm'), ('LowerArm', 'Hand'))}
    if set(hinge_axes) - set(children):
        raise ValueError('Anatomical hinge axes only support upper/lower arms and legs')
    if set(foot_axes) - {'LeftFoot', 'RightFoot'}:
        raise ValueError('Anatomical foot axes only support LeftFoot and RightFoot')
    result = alignment.copy()
    applied: set[str] = set()
    for name, source_axis in hinge_axes.items():
        child = children[name]
        if name not in mapped or child not in mapped:
            continue
        joint = skeleton.joint(name)
        direction = _offset_chain(skeleton.joint(child), name)
        canonical = (np.array([1., 0., 0.]) if 'Leg' in name else
                     np.array([0., 1. if name.startswith('Left') else -1., 0.]))
        result[joint.index] = _declared_axis_frame(
            result[joint.index], direction, canonical, np.asarray(source_axis, dtype=np.float64),
        )
        applied.add(name)
    for side in ('Left', 'Right'):
        arm, shoulder = side + 'UpperArm', side + 'Shoulder'
        if arm in applied and shoulder in mapped:
            joint = skeleton.joint(shoulder)
            direction = _unit(_offset_chain(skeleton.joint(arm), shoulder))
            anchor = result[skeleton.joint(arm).index].astype(np.float64)
            result[joint.index] = (
                _minimal_swing(anchor @ direction, result[joint.index] @ direction) @ anchor
            )
        hand, forearm = side + 'Hand', side + 'LowerArm'
        if forearm in applied and hand in mapped:
            for joint in skeleton.joint_list:
                if joint.name in mapped and (joint.name == hand
                                            or _is_descendant(joint, hand)):
                    result[joint.index] = result[skeleton.joint(forearm).index]
    for name, source_axis in foot_axes.items():
        shin, toe = name.replace('Foot', 'LowerLeg'), name.replace('Foot', 'Toes')
        if not {name, shin, toe} <= mapped:
            continue
        foot = skeleton.joint(name)
        direction = _offset_chain(skeleton.joint(toe), name)
        incoming = _offset_chain(foot, shin)
        canonical = np.cross(incoming, direction)
        result[foot.index] = _declared_axis_frame(
            result[foot.index], direction, canonical, np.asarray(source_axis, dtype=np.float64),
        )
        result[skeleton.joint(toe).index] = result[foot.index]
    return result


def _unit(vector: np.ndarray) -> np.ndarray:
    """Normalise a vector, returning it unchanged if it is degenerate."""
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-9 else vector


def _offset_chain(joint: Joint, ancestor_name: str) -> np.ndarray:
    """Sum the rest offsets from `ancestor_name` down to `joint`.

    Accumulating rather than reading a single offset is what makes this work
    across skeletons that disagree on joint counts: if SJS maps `Neck`
    directly under `Chest` while the source interposes an extra spine joint,
    the summed chain still describes the same physical bone.
    """
    total = np.zeros(3, dtype=np.float64)
    node: Joint | None = joint
    while node is not None and node.name != ancestor_name:
        total += node.offset
        node = node.parent
    return total


def _nearest_mapped_descendants(joint: Joint, mapped: set[str]) -> list[Joint]:
    """Find the closest mapped joint down each branch below `joint`.

    Descends through unmapped joints rather than stopping at them, so a
    skeleton with a helper joint between two mapped ones still contributes
    the bone that spans it. Recursion stops at the first mapped joint on each
    branch — going deeper would add bones that are children of that joint, not
    of `joint`.
    """
    found: list[Joint] = []
    for child in joint.children:
        if child.name in mapped:
            found.append(child)
        else:
            found.extend(_nearest_mapped_descendants(child, mapped))
    return found


# Weight of the identity anchor added to the correlation matrix. See _kabsch.
#
# Wanted: as small as possible while still decisively outweighing numerical
# noise in the undetermined subspace. Rounding error in the correlation is of
# order N * eps * ||C||, around 1e-15 here; this anchor is ~1e-9 * ||C||, six
# orders above that and far below the smallest genuine signal these rigs
# produce. A sweep confirms the resolution of the null space is flat for any
# weight below 1e-2, so nothing is gained by making it larger — and larger
# values do measurably rotate directions the data genuinely determines.
_IDENTITY_ANCHOR = 1e-9


def _kabsch(source_dirs: np.ndarray, target_dirs: np.ndarray,
            anchor: np.ndarray | None = None) -> np.ndarray:
    """Rotation best mapping `source_dirs` onto `target_dirs`.

    Parameters
    ----------
    source_dirs, target_dirs : (N, 3) arrays of unit vectors, paired by row.
    anchor : the rotation to fall back on where the inputs determine nothing.
        Defaults to the identity. `rest_alignment_rotations` passes the nearest
        mapped ancestor's `Q` instead — see its docstring for why that, and not
        the identity, is the right default for a skeleton.

    Returns
    -------
    (3, 3) proper rotation matrix R minimising sum ||R @ source_i - target_i||^2,
    resolved toward `anchor` in any direction the inputs leave undetermined.

    Notes
    -----
    Standard Kabsch. The vectors are directions rather than point clouds, so
    there is no centroid to subtract — a rotation about the joint is exactly
    what is wanted.

    The determinant correction: without it, SVD can return a reflection when
    the inputs are near-degenerate. A reflection would flip handedness and
    silently mirror the limb, which is the very failure this module exists to
    prevent. Negating the last column of U forces a proper rotation.

    Rank deficiency, and why the identity anchor is here
    ---------------------------------------------------
    The correlation matrix is routinely rank-deficient, and that is not an
    edge case — it is the normal situation for a skeleton:

        one mapped child      rank 1; two rotational DOF undetermined
                              (SJS Spine, Chest, Neck, every finger joint)
        coincident children   rank 1; BEAT places `LeftShoulder` and
                              `RightShoulder` at *identical* offsets, so both
                              clavicles contribute the same direction
        compressed children   rank 2; SJS separates the clavicles by 73.7 deg
                              while the genea rig separates them by 12.0 —
                              no rotation changes an angular separation, so
                              the pair constrains almost nothing

    In the undetermined directions ``u @ vt`` is whatever orthonormal
    completion LAPACK happens to produce. It is deterministic for a given
    matrix but essentially arbitrary across matrices, so two rigs describing
    the same body resolve the same missing DOF differently.

    That was measurable. BEAT and its GENEA re-release — the same performances
    on two rigs — retargeted with clavicles 50 degrees apart, which displaced
    each whole arm by 8 cm at the shoulder and carried that error unchanged
    down to the fingertips, while every bone direction below stayed correct.
    An angle check on the arm cannot see it; only the joint *positions* move.

    Adding ``lambda * anchor`` to the correlation makes the fit prefer that
    rotation wherever the data expresses no preference: the Kabsch solution
    maximises ``trace(R^T C)``, so the extra term contributes
    ``lambda * trace(R^T anchor)``, which is largest at ``R = anchor``.
    """
    correlation = target_dirs.T @ source_dirs          # (3, 3)
    if anchor is None:
        anchor = np.eye(3)

    # Anchor scaled by the correlation's own magnitude, so the fit stays
    # invariant to how many child bones happen to be summed into it.
    scale = float(np.linalg.norm(correlation, 2))
    if scale > 0.0:
        correlation = correlation + _IDENTITY_ANCHOR * scale * anchor

    u, _, vt = np.linalg.svd(correlation)

    if np.linalg.det(u @ vt) < 0:
        u = u.copy()
        u[:, -1] *= -1.0

    return u @ vt


def rest_alignment_rotations(
    sjs_skeleton:    Skeleton,
    source_skeleton: Skeleton,
    sjs_to_source:   dict[str, str],
    basis_mirror:    tuple[float, float, float] = (1.0, 1.0, 1.0),
    fit_subtrees:    frozenset[str] = frozenset(),
) -> np.ndarray:
    """Per-joint rotations aligning the SJS rest pose to the source rest pose.

    Parameters
    ----------
    sjs_skeleton : the 52-joint target rig.
    source_skeleton : the dataset's own rig.
    sjs_to_source : SJS joint name -> source joint name, for mapped joints only.
    basis_mirror : per-axis signs converting the source basis to the SJS one,
        matching `BaseParser.SOURCE_BASIS_MIRROR`. Applied to the source rest
        offsets here so that alignment is measured in a single basis; without
        it this would try to correct for the handedness difference and produce
        a 180 degree rotation on every X-dominant bone.
    fit_subtrees : names from `_SUBTREES` that keep their fit even on a rig
        whose rest is a stance, for a reason the rest pose cannot show -- a
        limb held away from SJS's rest, like Audio2Photoreal's A-pose arms.
        See `BaseParser.FIT_SUBTREES`. Empty by default, which is every rig
        before that one.

    Returns
    -------
    (J_sjs, 3, 3) float32. A joint with no mapped children inherits its nearest
    mapped ancestor's rotation rather than falling back to the identity.

    Why the fallback is the ancestor and not the identity
    -----------------------------------------------------
    The caller composes ``poses[c] = Q[p]^T @ R_src_world[s_p]^T @
    R_src_world[s_c] @ Q[c]``, where ``p`` is the nearest mapped ancestor. Feed
    a source its own rest pose — where every source world rotation is the same
    matrix, usually the identity for BVH — and that collapses to::

        poses[c] = Q[p]^T @ Q[c]

    So **rest in gives rest out only where a joint's Q agrees with its
    ancestor's.** Fitting each joint independently does not deliver that: two
    joints with different child sets get different rotations even when both are
    correct for their own children, and a leaf with no children got the
    identity while its parent got something else entirely.

    Talking-With-Hands is where this bites. Its bones run along local +X and
    SJS's along +Y, so every spine joint's Q is about a 90 degree turn — but
    ``UpperChest`` has three children (Neck and both clavicles) and resolves
    differently from ``Neck``, which has one, and ``Head`` is a leaf and used to
    resolve to the identity. The products then left roughly 90 degrees in
    ``Spine``, ``UpperChest``, ``Neck`` and ``Head`` at rest, against BEAT's
    17-26. Those constants cancel down the chain, so the world pose looked
    right and every bone-direction check passed — and Unity, which builds
    muscle values from the *local* decomposition, played the corpus with its
    neck folded.

    Anchoring the undetermined degrees of freedom to the ancestor's Q instead
    makes ``Q[c] ≈ Q[p]`` wherever the geometry has nothing to say, which is
    exactly the condition for rest in, rest out. Where the geometry *does*
    determine a direction it still wins: the anchor is 1e-9 of the correlation's
    own magnitude, far below any genuine signal.

    Rigs whose rest axes already match SJS are barely affected, because their
    ancestors' rotations are near the identity and anchoring to them is nearly
    the same thing as anchoring to the identity.
    """
    num_joints = len(sjs_skeleton)
    rotations = np.tile(np.eye(3, dtype=np.float32), (num_joints, 1, 1))

    # A rig whose declared rest pose is the pose it calls neutral needs no
    # correction at all: Q = I is exact, and anything a fit finds there is a
    # template shape difference rather than an axis convention. Five of the
    # seven rigs here are in this class. See `rest_pose_is_a_stance`.
    #
    # That is a whole-rig question; the degeneracy test is a per-subtree one on top of it. A
    # rig can pass it and still declare one limb collapsed onto a single point
    # at rest -- Trinity's arm chain, `LeftShoulder`/`RightShoulder` and
    # `LeftArm`/`RightArm` bit-identical between sides. `degenerate_subtrees`
    # names which branches (see `_SUBTREES`) that is true for; only those keep
    # fitting. Not worth computing when the rig fails the first question
    # outright -- nothing gets the identity there regardless of subtree.
    is_stance = rest_pose_is_a_stance(source_skeleton, sjs_to_source)
    unknown = set(fit_subtrees) - {subtree.name for subtree in _SUBTREES}
    if unknown:
        raise ValueError(f'fit_subtrees names {sorted(unknown)}; the subtrees '
                         f'are {sorted(s.name for s in _SUBTREES)}')
    # A parser can also name subtrees that keep their fit, for a reason the
    # rest pose cannot show -- see BaseParser.FIT_SUBTREES. Empty for every
    # parser but one, which leaves this exactly what it was for the rest.
    degenerate = ((degenerate_subtrees(source_skeleton, sjs_to_source)
                   | frozenset(fit_subtrees))
                  if is_stance else frozenset())

    mirror = np.asarray(basis_mirror, dtype=np.float64)
    mapped_sjs_names = set(sjs_to_source)

    # joint_list is topologically ordered, parent before child, so an
    # ancestor's rotation is always already resolved when its descendants are
    # reached. That is what lets a single forward pass propagate the anchor.
    for sjs_joint in sjs_skeleton.joint_list:
        if sjs_joint.name not in mapped_sjs_names:
            continue

        ancestor = next(
            (a for a in sjs_joint.ancestors() if a.name in mapped_sjs_names), None
        )
        anchor = (np.eye(3, dtype=np.float64) if ancestor is None
                  else rotations[ancestor.index].astype(np.float64))

        # Outside every degenerate subtree, a stance rig grants the identity
        # per joint rather than per rig. `not is_stance` still
        # fits everything, exactly as before subtrees were distinguished.
        if is_stance and not _in_a_degenerate_subtree(sjs_joint, degenerate):
            rotations[sjs_joint.index] = anchor.astype(np.float32)
            continue

        # The hand declines to fit at all — see "The hand" in the docstring.
        # There is evidence here, and it is evidence about a difference no
        # rotation can express, so using it does more harm than ignoring it.
        if _in_the_hand(sjs_joint):
            rotations[sjs_joint.index] = anchor.astype(np.float32)
            continue

        source_parent_name = sjs_to_source[sjs_joint.name]
        if source_parent_name not in source_skeleton.joints:
            continue
        source_parent = source_skeleton.joint(source_parent_name)

        sjs_dirs: list[np.ndarray] = []
        source_dirs: list[np.ndarray] = []

        for sjs_child in _nearest_mapped_descendants(sjs_joint, mapped_sjs_names):
            source_child_name = sjs_to_source[sjs_child.name]
            if source_child_name not in source_skeleton.joints:
                continue
            source_child = source_skeleton.joint(source_child_name)

            # The source child must actually sit below the source parent for
            # the pair to describe the same bone. Mappings that cross branches
            # are excluded rather than silently skewing the fit.
            if not _is_descendant(source_child, source_parent.name):
                continue

            sjs_direction = _unit(_offset_chain(sjs_child, sjs_joint.name))
            source_direction = _unit(
                _offset_chain(source_child, source_parent.name) * mirror
            )
            if np.linalg.norm(sjs_direction) < 1e-9:
                continue
            if np.linalg.norm(source_direction) < 1e-9:
                continue

            sjs_dirs.append(sjs_direction)
            source_dirs.append(source_direction)

        # A leaf, or a joint whose children are all unmapped, has no bone to
        # align — every fingertip, and Head on most rigs. There is no evidence
        # to fit from, so it inherits the ancestor's correction. The identity
        # would not be neutral here: it would leave the ancestor's whole
        # rotation sitting in this joint's local rotation at rest, which is
        # what folded Talking-With-Hands' head back.
        if not sjs_dirs:
            rotations[sjs_joint.index] = anchor.astype(np.float32)
            continue

        rotations[sjs_joint.index] = _kabsch(
            np.asarray(sjs_dirs), np.asarray(source_dirs), anchor
        ).astype(np.float32)

    return rotations


def _is_descendant(joint: Joint, ancestor_name: str) -> bool:
    """Whether `joint` sits anywhere below `ancestor_name`."""
    return any(a.name == ancestor_name for a in joint.ancestors())


# The three SJS landmarks that decide whether a rest pose is a stance. SJS is a
# fixed 52-joint rig with fixed names, so these are lookups and not guesses.
_STANCE_HEAD = 'Head'
_STANCE_HIPS = 'Hips'
_STANCE_FEET = ('LeftFoot', 'RightFoot')

# How much of the head-to-foot distance must lie along one axis before the rest
# pose counts as a stance.
#
# The separation this has to make is not close. Measured on the seven rigs this
# library parses, every rig with a T-pose rest puts 0.99 or more of its
# head-to-foot distance on one axis; Talking-With-Hands puts 0.68. There is no
# rig anywhere near the boundary, so anything from 0.75 to 0.95 classifies all
# seven identically.
_STANCE_AXIS_FRACTION = 0.85

# The two limb pairs whose declared-rest separation must be real, not just
# their head/hips/feet ordering. A rig can stand up everywhere the ordering
# test looks -- Trinity's spine and legs do -- and still declare its shoulders
# and arms with zero lateral offset, left and right bit-identical. Consumed by
# `_SUBTREES` below, one joint short of each subtree's own root -- see
# `_Subtree`'s docstring for why.
_STANCE_UPPER_ARMS = ('LeftUpperArm', 'RightUpperArm')
_STANCE_UPPER_LEGS = ('LeftUpperLeg', 'RightUpperLeg')

# How small a mapped limb pair's declared-rest separation may be, as a
# fraction of the rig's own head-to-hips height, before the pair counts as
# collapsed rather than merely narrow.
#
# A fraction of the rig's own scale rather than an absolute distance, because
# these rigs are not all in one unit -- BEAT and Trinity declare centimetres,
# SJS itself is metres. Measured on the seven rigs this library parses: every
# healthy rig separates its mapped upper arms by 0.42-0.66 of its head-to-hips
# height and its upper legs by 0.25-0.36 of it. Trinity's declared rest -- both
# releases, all 46 raw files -- separates its upper arms by exactly 0.0000:
# `LeftShoulder`/`RightShoulder` and `LeftArm`/`RightArm` share bit-identical
# OFFSETs. Nothing here is near the boundary, so anything from 0.02 to 0.20
# classifies every rig identically; 0.1 leaves a wide margin on both sides.
_DEGENERATE_LIMB_FRACTION = 0.1


@dataclass(frozen=True)
class _Subtree:
    """A branch of the SJS skeleton a whole-rig stance verdict is too coarse
    for.

    Trinity's spine and legs stand up like any healthy rig's, but its whole
    arm chain -- `LeftShoulder`/`RightShoulder` and `LeftArm`/`RightArm` --
    carries bit-identical OFFSETs between sides, all the way down to the
    hand. A single verdict for the whole rig has no way to grant `Q = I` to
    the spine while still fitting the arm, so the degeneracy check is scoped
    to one named branch at a time instead (`degenerate_subtrees`).

    `roots` are the SJS joints where a branch starts, per side -- everything
    at or below one of them, the same ancestry test `_in_the_hand` already
    uses for the wrist rule. `limb_pair` is the mapped pair whose
    declared-rest separation decides whether *this* branch is degenerate.

    The arm's `limb_pair` (`_STANCE_UPPER_ARMS`) sits one joint below its own
    `roots` -- `LeftUpperArm`/`RightUpperArm` rather than `LeftShoulder`/
    `RightShoulder` -- because that pairing is the original, scale-invariant
    check across all seven rigs here, and moving it would mean re-deriving
    `_DEGENERATE_LIMB_FRACTION` against a different joint. On Trinity the
    degeneracy in fact starts one joint higher, at the shoulder -- its raw
    file gives `LeftShoulder`/`RightShoulder` the identical offset
    `(0, 7.98668, 5.19711)` -- so the subtree that *fits* has to start there
    too, even though the subtree that is *checked* starts one joint down.
    """
    name:      str
    roots:     tuple[str, str]
    limb_pair: tuple[str, str]


# The two subtrees this library currently distinguishes. A rig with a third
# kind of degeneracy would need a third entry here rather than a change to
# the mechanism -- nothing about `degenerate_subtrees` or `_in_subtree` is
# specific to arms or legs.
_SUBTREES = (
    _Subtree('arm', roots=('LeftShoulder', 'RightShoulder'),
             limb_pair=_STANCE_UPPER_ARMS),
    _Subtree('leg', roots=('LeftUpperLeg', 'RightUpperLeg'),
             limb_pair=_STANCE_UPPER_LEGS),
)


def _rest_world_positions(skeleton: Skeleton) -> dict[str, np.ndarray]:
    """Joint positions in the skeleton's declared rest pose.

    A BVH rest pose is its OFFSET tree evaluated with every rotation at the
    identity, so accumulating offsets down the tree *is* forward kinematics
    here. No rotations are involved and none are needed.
    """
    positions: dict[str, np.ndarray] = {}
    for joint in skeleton.joint_list:          # topological: parent before child
        parent = joint.parent
        positions[joint.name] = (
            joint.offset.astype(np.float64) if parent is None
            else positions[parent.name] + joint.offset
        )
    return positions


def rest_pose_is_a_stance(
    source_skeleton: Skeleton,
    sjs_to_source:   dict[str, str],
) -> bool:
    """Detect a standing reference pose. Degenerate subtrees are assessed separately."""
    head = sjs_to_source.get(_STANCE_HEAD)
    hips = sjs_to_source.get(_STANCE_HIPS)
    feet = [sjs_to_source[f] for f in _STANCE_FEET if f in sjs_to_source]
    if head is None or hips is None or not feet:
        return False
    if head not in source_skeleton.joints or hips not in source_skeleton.joints:
        return False
    feet = [f for f in feet if f in source_skeleton.joints]
    if not feet:
        return False

    rest = _rest_world_positions(source_skeleton)

    # Each foot is tested on its own, and averaging them is a trap rather than a
    # tidier way to write the same thing. Talking-With-Hands splays one foot
    # 70 cm along +X and the other 85 cm along -X; their mean sits neatly under
    # the hips and makes the starfish look like a stance on every measure here.
    #
    # Whether a limb is separately degenerate at rest -- Trinity's arm chain
    # is, even though its spine and legs pass this test cleanly -- is
    # `degenerate_subtrees`' question, not this one.
    return all(_stands_over(rest, head, hips, f) for f in feet)


def degenerate_subtrees(
    source_skeleton: Skeleton,
    sjs_to_source:   dict[str, str],
) -> frozenset[str]:
    """Which named subtrees (see `_SUBTREES`) collapse at the declared rest.

    This is split out from the whole-rig verdict `rest_pose_is_a_stance`
    an earlier fix folded it into. A rig can pass every check that verdict
    makes -- Trinity's spine and legs stand up exactly like BEAT's -- while
    one limb's declared rest still sits both sides on top of each other:
    Trinity's `LeftShoulder`/`RightShoulder` and `LeftArm`/`RightArm` carry
    bit-identical OFFSETs, so `Q = I` there would collapse the retargeted arm
    onto a single point on every frame.

    Folding this into the whole-rig verdict was the safe answer for the arm
    and the wrong one for everything else: it forced the spine back into a
    Kabsch fit it never needed, and that fit reproduced the exact
    template-shape residual the shape correction exists to eliminate (Trinity's
    `UpperChest` at 11.89 degrees / 11.72 across the two releases, where
    BEAT's now reads 0.00). Naming the degenerate branch instead lets
    `rest_alignment_rotations` grant the identity everywhere else and fit
    only what is actually collapsed.

    Not worth calling when `rest_pose_is_a_stance` is already False: nothing
    there gets the identity regardless of subtree, so there is nothing this
    could add.

    Returns
    -------
    The `name` of every `_SUBTREES` entry whose `limb_pair` sits on the same
    point at rest, relative to the rig's own head-to-hips scale (see
    `_limb_pair_is_degenerate`). Empty for a rig with no such defect -- six
    of the seven here, and Trinity's own legs alongside its arm.
    """
    head = sjs_to_source.get(_STANCE_HEAD)
    hips = sjs_to_source.get(_STANCE_HIPS)
    rest = _rest_world_positions(source_skeleton)
    if head not in rest or hips not in rest:
        return frozenset()
    scale = float(np.linalg.norm(rest[head] - rest[hips]))

    return frozenset(
        subtree.name for subtree in _SUBTREES
        if _limb_pair_is_degenerate(rest, sjs_to_source, subtree.limb_pair, scale)
    )


def _stands_over(rest: dict[str, np.ndarray],
                 head: str, hips: str, foot: str) -> bool:
    """Head above hips above this foot, along one axis, in the rest pose."""
    span = rest[head] - rest[foot]
    distance = float(np.linalg.norm(span))
    if distance < 1e-9:
        return False

    up = int(np.argmax(np.abs(span)))
    if abs(span[up]) < _STANCE_AXIS_FRACTION * distance:
        return False

    # Ordered along that axis, in whichever direction this rig calls up — hence
    # the sign taken from the head-to-foot span itself rather than assumed.
    sign = float(np.sign(span[up]))
    return bool(sign * rest[head][up]
                > sign * rest[hips][up]
                > sign * rest[foot][up])


def _limb_pair_is_degenerate(
    rest:          dict[str, np.ndarray],
    sjs_to_source: dict[str, str],
    pair:          tuple[str, str],
    scale:         float,
) -> bool:
    """Whether a mapped left/right SJS pair sits on the same point at rest.

    `scale` is the rig's own head-to-hips height, so the comparison survives a
    change of unit -- see `_DEGENERATE_LIMB_FRACTION`.

    Returns False -- not degenerate -- when the pair cannot be checked at all:
    a joint this rig does not map has no chain to collapse, so missing
    evidence here must not manufacture a failure the ordering test above did
    not find either.
    """
    left, right = (sjs_to_source.get(name) for name in pair)
    if left is None or right is None or left not in rest or right not in rest:
        return False
    separation = float(np.linalg.norm(rest[left] - rest[right]))
    return separation < _DEGENERATE_LIMB_FRACTION * scale


# The two wrists, by name. SJS is a fixed 52-joint rig with fixed names, so
# this is a lookup and not a guess; a rig without hands simply never matches.
_WRISTS = ('LeftHand', 'RightHand')


def _in_the_hand(joint: Joint) -> bool:
    """Whether `joint` is a wrist or anything below one."""
    return (joint.name in _WRISTS
            or any(ancestor.name in _WRISTS for ancestor in joint.ancestors()))


def _in_subtree(joint: Joint, subtree: _Subtree) -> bool:
    """Whether `joint` is `subtree`'s root, on either side, or below it.

    Same shape of test as `_in_the_hand` -- name or ancestry -- against
    whichever pair of roots this subtree declares.
    """
    return (joint.name in subtree.roots
            or any(a.name in subtree.roots for a in joint.ancestors()))


def _in_a_degenerate_subtree(joint: Joint, degenerate: frozenset[str]) -> bool:
    """Whether `joint` sits at or below the root of a subtree in `degenerate`.

    `degenerate` is a set of `_Subtree.name`s, as `degenerate_subtrees`
    returns -- typically empty, or `{'arm'}` for a rig with Trinity's defect.
    """
    return any(
        subtree.name in degenerate and _in_subtree(joint, subtree)
        for subtree in _SUBTREES
    )
