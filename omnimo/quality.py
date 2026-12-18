"""
omnimo/quality.py

Detect rigid takes and abrupt wrist rotations.

Both detectors read **local rotations only** -- a `Take`'s `rotations` (6-D,
memory-mapped straight off `motion.npz`) or a `MotionClip`'s `poses` (already
matrices) -- and compare each joint against itself one frame later. Neither
runs forward kinematics or touches a position.

In SJS, a mapped joint "c" stores the following local rotation.

    poses[c](t) = Q[p]ᵀ @ A(t) @ Q[c]

where `Q[p]`, `Q[c]` are the constant per-joint corrections `_retarget.py`
fits once and `A(t)` is built entirely from the *source* rig's own world
rotations at frame `t`. A consecutive-frame delta is then

    poses[c](t)ᵀ @ poses[c](t+1)
        = Q[c]ᵀ @ A(t)ᵀ @ (Q[p] Q[p]ᵀ) @ A(t+1) @ Q[c]
        = Q[c]ᵀ @ (A(t)ᵀ A(t+1)) @ Q[c]                    (Q[p] Q[p]ᵀ = I)

`Q[p]` cancels outright, whatever it is, because it meets its own transpose
in the middle -- true for any rotation matrix, fitted or identity. `Q[c]`
survives, but only as a conjugation `Q[c]ᵀ M Q[c]`, and conjugating by an
orthogonal matrix preserves a matrix's trace -- so the rotation *angle*
`geodesic_degrees` reads off this delta is exactly the angle of
`A(t)ᵀ A(t+1)`, a quantity built from the source rig alone. Retargeting
cannot move it when the same corrections apply to both frames. The SJS
hand rotation is already relative to the lower arm.

Neither function mutates a `Take` or a `MotionClip`. `rigid_take` returns a
verdict for the whole take -- a canned pose is not a span to cut, it is the
take -- and `wrist_flips` returns candidate spans in exactly the shape
`Take.need_cut` already carries: take-local, half-open, ready to hand to the
same `need_cut='exclude'` machinery `Take.segments()` honours. Whether to
actually cut, and whether a take's damage is bad enough to drop outright
instead, is a builder's decision; this module only measures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from omnimo.core._rotation_utils import sixd_to_rotmat
from omnimo.core.clip import MotionClip
from omnimo.datasets.tree import Take

# ---------------------------------------------------------------------------
# Thresholds and joint groups
# ---------------------------------------------------------------------------

RIGID_THRESHOLD_DEG = 1.0     # p99 change in degrees per frame for both groups
FLIP_THRESHOLD_DEG  = 90.0    # flag changes above this many degrees per frame
FLIP_PAD_SECONDS    = 5 / 30  # equivalent to five frames at 30 fps
FLIP_MERGE_SECONDS  = 0.5

# Include head motion so that gestures with resting arms remain visible.
SPINE_JOINTS: tuple[str, ...] = ('Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head')
ARM_JOINTS:   tuple[str, ...] = (
    'LeftShoulder', 'LeftUpperArm', 'LeftLowerArm', 'LeftHand',
    'RightShoulder', 'RightUpperArm', 'RightLowerArm', 'RightHand',
)
HAND_JOINTS:  tuple[str, ...] = ('LeftHand', 'RightHand')


# ---------------------------------------------------------------------------
# geodesic_degrees -- the shared primitive
# ---------------------------------------------------------------------------

def geodesic_degrees(rotations: np.ndarray) -> np.ndarray:
    """Rotation angle of each (..., 3, 3) matrix, in degrees.

    Clip the argument to arccos because floating-point error can push
    the trace of a near-identity rotation outside its valid range.
    """
    trace = np.trace(rotations, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def frame_to_frame_degrees(rotations: np.ndarray) -> np.ndarray:
    """How much each joint's local rotation changed, frame to frame, in degrees.

    `rotations` is (T, ..., 3, 3); the result is (T-1, ...), one frame shorter
    because a change needs two frames to compare. This is `geodesic_degrees`
    of the consecutive delta `R(t)ᵀ @ R(t+1)` -- see the module docstring for
    why that delta is invariant to the retarget's per-joint correction `Q`.
    """
    delta = np.swapaxes(rotations[:-1], -1, -2) @ rotations[1:]
    return geodesic_degrees(delta)


# ---------------------------------------------------------------------------
# Reading either a Take or a MotionClip
# ---------------------------------------------------------------------------

def _local_rotations(source: Take | MotionClip) -> tuple[np.ndarray, list[str]]:
    """(T, J, 3, 3) local rotations and their joint names, from either input.

    A `Take`'s rotations are 6-D and memory-mapped straight off the group's
    `motion.npz` -- decoding them costs a Gram-Schmidt, nothing more. A
    `MotionClip`'s `poses` are already matrices. Neither path runs forward
    kinematics or reads a position.
    """
    if isinstance(source, MotionClip):
        return source.poses, [j.name for j in source.skeleton.joint_list]
    return sixd_to_rotmat(np.asarray(source.rotations)), list(source.group.joints)


def _column_indices(joint_names: Sequence[str], wanted: Sequence[str]) -> list[int]:
    """Column index of each of `wanted` within `joint_names`, in that order.

    Raised rather than a bare `KeyError`, and naming every missing joint at
    once: the likely cause is a `JointSelector` run before this rather than
    after it, since both detectors read fixed SJS names and need the full
    skeleton to find them.
    """
    lookup = {name: i for i, name in enumerate(joint_names)}
    missing = [name for name in wanted if name not in lookup]
    if missing:
        raise ValueError(
            f'Missing joint(s) {missing}. omnimo.quality reads fixed SJS joint '
            f'names and needs the full skeleton -- run these checks before any '
            f'JointSelector step, not after.'
        )
    return [lookup[name] for name in wanted]


def _require_two_frames(poses: np.ndarray, caller: str) -> None:
    if poses.shape[0] < 2:
        raise ValueError(
            f'{caller} needs at least 2 frames to measure a frame-to-frame '
            f'change; got {poses.shape[0]}.'
        )


# ---------------------------------------------------------------------------
# Rigid takes
# ---------------------------------------------------------------------------

@dataclass
class RigidTakeReport:
    """Report whether a take remains still across both joint groups.

    `rigid` requires **both** groups to be quiet. See `rigid_take` for why an
    arms-only test would misfire on a gesture that genuinely rests the arms
    while the head performs it.
    """
    spine_p99_deg: float
    arms_p99_deg:  float
    threshold_deg: float
    rigid:         bool


def rigid_take(
    source: Take | MotionClip,
    *,
    threshold_deg: float = RIGID_THRESHOLD_DEG,
    spine_joints:  Sequence[str] = SPINE_JOINTS,
    arm_joints:    Sequence[str] = ARM_JOINTS,
) -> RigidTakeReport:
    """Measure the 99th percentile of local rotation changes per joint group.

    A whole take is rigid only when both groups are quiet. This avoids
    rejecting a head gesture just because the arms are still.

    Raises
    ------
    ValueError
        If the take is shorter than 2 frames, or a wanted joint (see
        `spine_joints`, `arm_joints`) is not in `source`'s skeleton.
    """
    poses, joint_names = _local_rotations(source)
    _require_two_frames(poses, 'rigid_take')

    deltas    = frame_to_frame_degrees(poses)              # (T-1, J) deg/frame
    spine_idx = _column_indices(joint_names, spine_joints)
    arm_idx   = _column_indices(joint_names, arm_joints)

    spine_p99 = float(np.percentile(deltas[:, spine_idx], 99))
    arms_p99  = float(np.percentile(deltas[:, arm_idx], 99))

    return RigidTakeReport(
        spine_p99_deg=spine_p99,
        arms_p99_deg=arms_p99,
        threshold_deg=threshold_deg,
        rigid=spine_p99 < threshold_deg and arms_p99 < threshold_deg,
    )


# ---------------------------------------------------------------------------
# Wrist flips
# ---------------------------------------------------------------------------

@dataclass
class WristFlipEvent:
    """One frame where a hand's local rotation jumped past the flip threshold."""
    joint:   str     # 'LeftHand' or 'RightHand'
    frame:   int     # take-local index of the frame the jump lands on
    degrees: float   # size of the jump itself, for "quote real numbers"


@dataclass
class WristFlipReport:
    """Report jumps above the threshold and their candidate cut spans.

    `spans` are take-local, half-open, already padded by `pad_seconds` around
    each event and merged where two events land within `merge_seconds` of each
    other -- exactly the shape `Take.need_cut` returns, so a caller can feed
    them straight to `need_cut='exclude'` / `Take.segments()`. Nothing in this
    module writes them anywhere; that is a builder's decision.
    """
    threshold_deg: float
    num_frames:    int
    events:        list[WristFlipEvent]
    spans:         list[tuple[int, int]]

    @property
    def count(self) -> int:
        return len(self.events)

    @property
    def cut_fraction(self) -> float:
        """Fraction of the take `spans` would remove.

        Use this fraction to decide whether the remaining take is usable.
        """
        cut = sum(b - a for a, b in self.spans)
        return cut / self.num_frames if self.num_frames else 0.0


def _merge_spans(spans: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """Sort and coalesce spans separated by `gap` frames or fewer.

    The caller converts the merge interval from seconds to frames.
    """
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start - last_end <= gap:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def wrist_flips(
    source: Take | MotionClip,
    *,
    threshold_deg: float = FLIP_THRESHOLD_DEG,
    pad_seconds:   float = FLIP_PAD_SECONDS,
    merge_seconds: float = FLIP_MERGE_SECONDS,
    hand_joints:   Sequence[str] = HAND_JOINTS,
) -> WristFlipReport:
    """Flag wrist rotation changes above the selected per-frame threshold.

    Review candidate spans before excluding them. A rapid intentional
    movement can also trigger this detector.

    Reads both hands and reports a **single** span list, because a cut span
    removes a frame range from the whole take -- every joint in it -- not
    from one joint alone; `events` keeps the per-hand detail.

    Parameters
    ----------
    pad_seconds, merge_seconds : float
        Padding and merge interval in seconds, converted using the input fps.

    Raises
    ------
    ValueError
        If the take is shorter than 2 frames, or a wanted joint (see
        `hand_joints`) is not in `source`'s skeleton.
    """
    poses, joint_names = _local_rotations(source)
    _require_two_frames(poses, 'wrist_flips')
    num_frames = poses.shape[0]

    pad = max(0, round(pad_seconds * source.fps))
    gap = max(0, round(merge_seconds * source.fps))

    hand_idx = _column_indices(joint_names, hand_joints)
    deltas   = frame_to_frame_degrees(poses[:, hand_idx])      # (T-1, H) deg/frame

    events: list[WristFlipEvent] = []
    raw_spans: list[tuple[int, int]] = []
    for col, joint in enumerate(hand_joints):
        for t in np.flatnonzero(deltas[:, col] > threshold_deg):
            frame = int(t) + 1                    # the frame the jump lands on
            events.append(WristFlipEvent(joint=joint, frame=frame,
                                          degrees=float(deltas[t, col])))
            raw_spans.append((max(0, frame - pad), min(num_frames, frame + pad + 1)))

    events.sort(key=lambda event: event.frame)

    return WristFlipReport(
        threshold_deg=threshold_deg,
        num_frames=num_frames,
        events=events,
        spans=_merge_spans(raw_spans, gap=gap),
    )


QUALITY_DETECTOR_VERSION = '1.2.1'
FINGER_TRANSITION_DETECTOR_VERSION = '0.1.0'


def observed_legs(source: Take | MotionClip) -> tuple[str, ...]:
    """Leg channels explicitly declared captured/authored, never default zeros.

    Fitted joints need a separate reviewed policy; this detector does not infer
    observation from model topology or from the amount of numerical motion.
    """
    profile = (source.metadata.tags.get('observation_profile')
               if isinstance(source, MotionClip) else source.observation_profile)
    if not isinstance(profile, dict):
        return ()
    family = profile.get('families', {}).get('legs', {})
    overrides = profile.get('joints_override', {})
    names = ([joint.name for joint in source.skeleton.joint_list] if isinstance(source, MotionClip)
             else source.group.joints)
    result = []
    for name in names:
        if name not in {side + part for side in ('Left', 'Right')
                        for part in ('UpperLeg', 'LowerLeg', 'Foot', 'Toes')}:
            continue
        entry = overrides.get(name, family)
        if (isinstance(entry, dict) and entry.get('state') == 'observed'
                and entry.get('origin') in ('captured', 'authored')):
            result.append(name)
    return tuple(result)


@dataclass(frozen=True)
class QualityCandidate:
    """A measurement requiring review, never an instruction to exclude data.

    Bounds are take-local half-open frames at the input's fps. Tree/take identity
    and input fingerprints belong to the caller's persisted report. Multiple
    reasons may overlap: a one-frame impulse also triggers two large deltas.
    """

    start: int
    end: int
    reason: str
    score: float
    joints: tuple[str, ...] = ()
    status: str = 'candidate'
    score_units: str = 'degrees'


def rapid_finger_transitions(
    source: Take | MotionClip,
    *,
    net_threshold_deg: float = 120.0,
    max_transition_seconds: float = 0.1,
    min_peak_deg_s: float = 1350.0,
    hold_seconds: float = 0.1,
    hold_threshold_deg: float = 20.0,
) -> list[QualityCandidate]:
    """Opt-in measurements of a fast captured finger transition into a hold.

    This is not an anatomical defect detector: a legitimate curl can qualify.
    Only explicitly observed captured/authored finger channels are eligible,
    using the Take profile or MotionClip metadata.tags['observation_profile'].
    Fitted, absent and unknown channels never become evidence of a capture.

    A qualifying transition has a large net local SO(3) angle in at most the
    requested time, one sufficiently fast adjacent step, and a complete future
    hold within the landing rotation's angular radius. The maximum transition
    length rounds DOWN and the required hold rounds UP at the input fps.
    Bounds [anchor+1, landing+1) cover a transition measurement, excluding its
    anchor and the future hold used only as evidence. Overlapping measurements
    merge per joint, with the maximum net angle as score. Nothing is modified,
    confirmed, excluded, or added to the default quality_candidates detector.
    A merged envelope may exceed one burst window and is not an exact cut span.
    """
    for value in (net_threshold_deg, hold_threshold_deg):
        if not np.isfinite(value) or not 0 < value <= 180:
            raise ValueError('finger angle thresholds must be finite and in (0, 180]')
    for value in (max_transition_seconds, min_peak_deg_s, hold_seconds):
        if not np.isfinite(value) or value <= 0:
            raise ValueError('finger time and speed thresholds must be finite and positive')
    if not np.isfinite(source.fps) or source.fps <= 0:
        raise ValueError('rapid_finger_transitions requires a finite positive fps')
    poses, names = _local_rotations(source)
    if not np.isfinite(poses).all():
        raise ValueError('rapid_finger_transitions requires finite rotations')
    profile = (source.metadata.tags.get('observation_profile')
               if isinstance(source, MotionClip) else source.observation_profile)
    if not isinstance(profile, dict):
        return []
    columns = []
    for col, name in enumerate(names):
        side = 'left' if name.startswith('Left') else 'right' if name.startswith('Right') else None
        if side is None or not any(token in name for token in
                                   ('Thumb', 'Index', 'Middle', 'Ring', 'Little')):
            continue
        entry = profile.get('joints_override', {}).get(
            name, profile.get('families', {}).get('fingers_' + side, {}))
        if (isinstance(entry, dict) and entry.get('state') == 'observed'
                and entry.get('origin') in ('captured', 'authored')):
            columns.append(col)
    burst = int(np.floor(max_transition_seconds * source.fps + 1e-10))
    hold = int(np.ceil(hold_seconds * source.fps - 1e-10))
    count = len(poses)
    if not columns or burst < 1 or count < hold + 2:
        return []
    rotations = poses[:, columns].astype(np.float64)
    deltas = frame_to_frame_degrees(rotations)
    measurements: list[list[tuple[int, int, float]]] = [[] for _ in columns]
    for width in range(1, min(burst, count - hold - 1) + 1):
        n = count - width - hold
        landing = rotations[width:width + n]
        net = geodesic_degrees(np.swapaxes(rotations[:n], -1, -2) @ landing)
        peak = np.maximum.reduce([deltas[k:k + n] for k in range(width)]) * source.fps
        held = np.zeros_like(net)
        for k in range(1, hold + 1):
            held = np.maximum(held, geodesic_degrees(
                np.swapaxes(landing, -1, -2) @ rotations[width + k:width + k + n]))
        anchors, joints = np.nonzero((net >= net_threshold_deg) & (peak >= min_peak_deg_s)
                                    & (held <= hold_threshold_deg))
        for anchor, joint in zip(anchors, joints):
            measurements[joint].append((int(anchor) + 1, int(anchor) + width + 1,
                                        float(net[anchor, joint])))
    result: list[QualityCandidate] = []
    for col, measured in zip(columns, measurements):
        merged: list[tuple[int, int, float]] = []
        for start, end, score in sorted(measured):
            if merged and start < merged[-1][1]:
                a, b, previous = merged[-1]
                merged[-1] = (a, max(b, end), max(previous, score))
            else:
                merged.append((start, end, score))
        result.extend(QualityCandidate(a, b, 'rapid_finger_transition', score, (names[col],))
                      for a, b, score in merged)
    return sorted(result, key=lambda item: (item.start, item.end, item.joints))


def quality_candidates(
    source: Take | MotionClip,
    *,
    flip_threshold_deg: float = FLIP_THRESHOLD_DEG,
    body_impulse_deg_s: float = 300.0,
    finger_impulse_deg_s: float = 500.0,
    toe_impulse_deg_s: float | None = None,
    impulse_return_ratio: float = 0.5,
    rigid_threshold_deg: float = RIGID_THRESHOLD_DEG,
    min_quiet_seconds: float = 10.0,
    observed_leg_joints: Sequence[str] | None = None,
) -> list[QualityCandidate]:
    """Measure quiet takes, exact repeats, wrist/root jumps and impulse frames.

    A fast legitimate gesture can exceed a jump threshold; a genuine hold can
    be quiet or repeat exactly. Therefore NO result is a confirmed defect and
    none is written into ``need_cut``. Reviewers decide what to cut. The
    existing rigid metric concerns rotation only (root travel is not evidence
    that its limbs were captured), and its reason says ``low_rotation`` rather
    than asserting a canned pose.

    Exact repeats require ALL local rotations and the root position to equal
    the previous frame, with no tolerance that could flag a smooth small step.
    A repeat span excludes its first, distinct anchor frame. Impulses require
    two fast adjacent deltas on the SAME joint and a small two-frame return;
    smooth fast motion and step-and-hold jumps do not meet that definition.
    Root and wrist jumps use local SO(3) angles, not Euler/quaternion signs or
    wrist world motion. Finger and body impulses are measured separately from
    those joint-specific jump candidates.

    Toe impulses are disabled until an explicit toe speed is supplied: gait
    push-off is often a legitimate short toe impulse. Low rotation also needs
    quiet observed legs. Without an observation profile (or an explicit
    research override), that candidate is skipped; default-filled legs are
    not evidence of a quiet capture. ``observed_legs`` exposes this coverage.
    """
    if not (0 < flip_threshold_deg <= 180):
        raise ValueError('flip_threshold_deg must be in (0, 180]')
    if not (0 < impulse_return_ratio < 1):
        raise ValueError('impulse_return_ratio must be in (0, 1)')
    for value in (body_impulse_deg_s, finger_impulse_deg_s,
                  *((toe_impulse_deg_s,) if toe_impulse_deg_s is not None else ())):
        if not np.isfinite(value) or value <= 0:
            raise ValueError('impulse speed thresholds must be finite and positive')
    if not np.isfinite(min_quiet_seconds) or min_quiet_seconds < 0:
        raise ValueError('min_quiet_seconds must be finite and nonnegative')
    if not np.isfinite(rigid_threshold_deg) or rigid_threshold_deg < 0:
        raise ValueError('rigid_threshold_deg must be finite and nonnegative')
    if not np.isfinite(source.fps) or source.fps <= 0:
        raise ValueError('quality_candidates requires a finite positive fps')
    poses, names = _local_rotations(source)
    legs = (observed_legs(source) if observed_leg_joints is None
            else tuple(observed_leg_joints))
    valid_legs = {side + part for side in ('Left', 'Right')
                  for part in ('UpperLeg', 'LowerLeg', 'Foot', 'Toes')}
    if any(name not in valid_legs for name in legs):
        raise ValueError('observed_leg_joints must contain only SJS leg joints')
    leg_columns = _column_indices(names, legs)
    if isinstance(source, MotionClip):
        root = source.positions[:, source.skeleton.root.index]
    else:
        root = np.asarray(source.root)
    if not np.isfinite(poses).all() or not np.isfinite(root).all():
        raise ValueError('quality_candidates requires finite rotations and root positions')
    count = len(poses)
    if count < 2:
        return []
    result: list[QualityCandidate] = []
    rotations = poses.astype(np.float64)
    deltas = frame_to_frame_degrees(rotations)
    quiet = rigid_take(source, threshold_deg=rigid_threshold_deg)
    head_columns = _column_indices(names, ['Neck', 'Head'])
    head_p99 = float(np.percentile(deltas[:, head_columns], 99))
    leg_p99 = (float(np.percentile(deltas[:, leg_columns], 99))
               if leg_columns else float('inf'))
    if (count / source.fps >= min_quiet_seconds and quiet.rigid
            and head_p99 < rigid_threshold_deg and leg_p99 < rigid_threshold_deg):
        result.append(QualityCandidate(
            0, count, 'low_rotation',
            max(quiet.spine_p99_deg, quiet.arms_p99_deg, head_p99, leg_p99),
            score_units='degrees/frame'))
    repeated = (np.all(poses[1:] == poses[:-1], axis=(1, 2, 3))
                & np.all(root[1:] == root[:-1], axis=1))
    for start, end in _merge_spans(
        [(int(t) + 1, int(t) + 2) for t in np.flatnonzero(repeated)], gap=0
    ):
        result.append(QualityCandidate(start, end, 'exact_repeat', float(end - start),
                                       score_units='frames'))
    for joint in ('Hips', *HAND_JOINTS):
        col = _column_indices(names, [joint])[0]
        events = np.flatnonzero(deltas[:, col] > flip_threshold_deg)
        for start, end in _merge_spans([(int(t) + 1, int(t) + 2) for t in events], gap=0):
            result.append(QualityCandidate(
                start, end, 'root_jump' if joint == 'Hips' else 'wrist_jump',
                float(deltas[start - 1:end - 1, col].max()), (joint,)))
    if count >= 3:
        returns = geodesic_degrees(
            np.swapaxes(rotations[:-2], -1, -2) @ rotations[2:])
        finger_tokens = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
        thresholds = np.array([
            (toe_impulse_deg_s if toe_impulse_deg_s is not None else float('inf'))
            if name.endswith('Toes')
            else finger_impulse_deg_s if any(token in name for token in finger_tokens)
            else body_impulse_deg_s for name in names])
        speeds = np.minimum(deltas[:-1], deltas[1:]) * source.fps
        impulses = ((speeds > thresholds)
                    & (returns < impulse_return_ratio * np.minimum(deltas[:-1], deltas[1:])))
        for col, name in enumerate(names):
            events = np.flatnonzero(impulses[:, col])
            for start, end in _merge_spans(
                [(int(t) + 1, int(t) + 2) for t in events], gap=0
            ):
                result.append(QualityCandidate(
                    start, end, 'single_frame_impulse',
                    float(speeds[start - 1:end - 1, col].max()), (name,),
                    score_units='degrees/second'))
    return sorted(result, key=lambda item: (item.start, item.end, item.reason, item.joints))
