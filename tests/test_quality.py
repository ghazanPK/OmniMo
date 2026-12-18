from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core._rotation_utils import rotmat_to
from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.datasets.tree import Take, load_dataset
from omnimo.quality import (
    ARM_JOINTS,
    FLIP_THRESHOLD_DEG,
    RIGID_THRESHOLD_DEG,
    SPINE_JOINTS,
    RigidTakeReport,
    WristFlipReport,
    _merge_spans,
    frame_to_frame_degrees,
    geodesic_degrees,
    quality_candidates,
    rapid_finger_transitions,
    rigid_take,
    wrist_flips,
)
from omnimo.sjs import SJS_YAML

FPS = 30.0


def _ramp(num_frames: int, degrees_per_frame: float, axis=(1.0, 0.0, 0.0)) -> np.ndarray:
    step = Rotation.from_rotvec(np.radians(degrees_per_frame) * np.asarray(axis)).as_matrix()
    mats = np.empty((num_frames, 3, 3), dtype=np.float32)
    mats[0] = np.eye(3, dtype=np.float32)
    for t in range(1, num_frames):
        mats[t] = (mats[t - 1] @ step).astype(np.float32)
    return mats


def _stepped(num_frames: int, jumps: dict[int, float], axis=(0.0, 1.0, 0.0)) -> np.ndarray:
    mats = np.empty((num_frames, 3, 3), dtype=np.float32)
    current = np.eye(3, dtype=np.float32)
    for t in range(num_frames):
        if t in jumps:
            step = Rotation.from_rotvec(np.radians(jumps[t]) * np.asarray(axis)).as_matrix()
            current = (current @ step).astype(np.float32)
        mats[t] = current
    return mats


def _clip(skel: Skeleton, joint_series: dict[str, np.ndarray], num_frames: int) -> MotionClip:
    J = len(skel)
    poses = np.tile(np.eye(3, dtype=np.float32), (num_frames, J, 1, 1))
    for name, series in joint_series.items():
        poses[:, skel.joint(name).index] = series
    return MotionClip(
        skeleton=skel,
        poses=poses,
        positions=np.zeros((num_frames, J, 3), dtype=np.float32),
        fps=FPS,
        metadata=MotionMetadata(source_format='synthetic', dataset='test'),
    )


@pytest.fixture
def skel() -> Skeleton:
    return Skeleton.from_yaml(SJS_YAML)


def test_geodesic_degrees_identity_is_zero():
    identity = np.eye(3, dtype=np.float32)
    assert geodesic_degrees(identity) == pytest.approx(0.0, abs=1e-4)


def test_geodesic_degrees_matches_known_angle():
    r = Rotation.from_rotvec(np.radians(37.0) * np.array([0.0, 1.0, 0.0])).as_matrix()
    assert geodesic_degrees(r.astype(np.float32)) == pytest.approx(37.0, abs=1e-3)


def test_frame_to_frame_degrees_shape_and_zero_for_still_joints():
    poses = np.tile(np.eye(3, dtype=np.float32), (10, 4, 1, 1))
    deltas = frame_to_frame_degrees(poses)
    assert deltas.shape == (9, 4)
    np.testing.assert_allclose(deltas, 0.0, atol=1e-4)


def test_frame_to_frame_degrees_matches_ramp_rate():
    series = _ramp(20, degrees_per_frame=3.5)[:, None]
    deltas = frame_to_frame_degrees(series)
    np.testing.assert_allclose(deltas, 3.5, atol=1e-3)


def test_rigid_take_is_detected(skel):
    clip = _clip(skel, {}, num_frames=60)
    report = rigid_take(clip)

    assert isinstance(report, RigidTakeReport)
    assert report.rigid
    assert report.spine_p99_deg == pytest.approx(0.0, abs=1e-4)
    assert report.arms_p99_deg == pytest.approx(0.0, abs=1e-4)


def test_live_take_is_not_rigid(skel):
    """Both groups genuinely moving, well past the threshold."""
    series = {name: _ramp(60, degrees_per_frame=5.0) for name in (*SPINE_JOINTS, *ARM_JOINTS)}
    clip = _clip(skel, series, num_frames=60)
    report = rigid_take(clip)

    assert not report.rigid
    assert report.spine_p99_deg == pytest.approx(5.0, abs=1e-2)
    assert report.arms_p99_deg == pytest.approx(5.0, abs=1e-2)
    assert report.spine_p99_deg > RIGID_THRESHOLD_DEG
    assert report.arms_p99_deg > RIGID_THRESHOLD_DEG


def test_quiet_arms_with_a_moving_head_is_not_rigid(skel):
    series = {'Head': _ramp(60, degrees_per_frame=8.0)}
    clip = _clip(skel, series, num_frames=60)
    report = rigid_take(clip)

    assert report.arms_p99_deg < RIGID_THRESHOLD_DEG
    assert report.spine_p99_deg > RIGID_THRESHOLD_DEG
    assert not report.rigid


def test_rigid_take_needs_two_frames(skel):
    clip = _clip(skel, {}, num_frames=1)
    with pytest.raises(ValueError, match='at least 2 frames'):
        rigid_take(clip)


def test_rigid_take_names_missing_joints(skel):
    """A JointSelector-pruned clip should say which joint it is missing, not KeyError."""
    pruned = skel.subset(['Hips', 'Spine'])
    clip = _clip(pruned, {}, num_frames=10)
    with pytest.raises(ValueError, match='Missing joint'):
        rigid_take(clip)


def test_wrist_flip_caught_at_threshold(skel):
    """A synthetic 175-degree flip on LeftHand is caught, with the right frame."""
    jump_frame = 15
    series = {'LeftHand': _stepped(30, {jump_frame: 175.0})}
    clip = _clip(skel, series, num_frames=30)
    report = wrist_flips(clip)

    assert isinstance(report, WristFlipReport)
    assert report.count == 1
    event = report.events[0]
    assert event.joint == 'LeftHand'
    assert event.frame == jump_frame
    assert event.degrees == pytest.approx(175.0, abs=1e-2)
    assert event.degrees > FLIP_THRESHOLD_DEG
    assert report.spans == [(jump_frame - 5, jump_frame + 5 + 1)]


def test_fast_but_human_motion_is_not_caught(skel):
    series = {'RightHand': _stepped(30, {15: 60.0})}
    clip = _clip(skel, series, num_frames=30)
    report = wrist_flips(clip)

    assert report.count == 0
    assert report.events == []
    assert report.spans == []


def test_both_hands_are_checked_independently(skel):
    series = {
        'LeftHand':  _stepped(30, {10: 175.0}),
        'RightHand': _stepped(30, {20: 178.0}),
    }
    clip = _clip(skel, series, num_frames=30)
    report = wrist_flips(clip)

    joints_flagged = {event.joint for event in report.events}
    assert joints_flagged == {'LeftHand', 'RightHand'}
    assert report.count == 2


@pytest.mark.parametrize('spans,gap,expected', [
    ([(20, 30), (0, 5)], 0, [(0, 5), (20, 30)]),
    ([(20, 30), (0, 5), (4, 10)], 0, [(0, 10), (20, 30)]),
    ([(20, 30), (0, 5), (5, 20)], 0, [(0, 30)]),
    ([(20, 30), (0, 5)], 15, [(0, 30)]),
    ([], 0, []),
])
def test_merge_spans_keeps_earliest_unsorted_interval(spans, gap, expected):
    assert _merge_spans(spans, gap) == expected


def test_earlier_right_hand_event_has_a_span_and_a_quality_candidate(skel):
    clip = _clip(skel, {'LeftHand': _stepped(60, {40: 175.0}),
                        'RightHand': _stepped(60, {5: 178.0})}, num_frames=60)
    candidates = [c for c in quality_candidates(clip) if c.reason == 'wrist_jump']
    assert [(c.start, c.end, c.joints) for c in candidates] == [
        (5, 6, ('RightHand',)), (40, 41, ('LeftHand',))]
    report = wrist_flips(clip, pad_seconds=0, merge_seconds=0)
    assert report.spans == [(5, 6), (40, 41)]
    assert all(any(a <= event.frame < b for a, b in report.spans) for event in report.events)


def test_close_flips_merge_into_one_span(skel):
    """Two events under 0.5s apart (15 frames at 30 fps) become one cut span."""
    series = {'RightHand': _stepped(60, {10: 175.0, 30: 175.0})}
    clip = _clip(skel, series, num_frames=60)
    report = wrist_flips(clip)

    assert report.count == 2
    assert report.spans == [(5, 36)]


def test_distant_flips_stay_separate_spans(skel):
    series = {'RightHand': _stepped(60, {10: 175.0, 50: 175.0})}
    clip = _clip(skel, series, num_frames=60)
    report = wrist_flips(clip)

    assert report.count == 2
    assert report.spans == [(5, 16), (45, 56)]


def test_wrist_flips_needs_two_frames(skel):
    clip = _clip(skel, {}, num_frames=1)
    with pytest.raises(ValueError, match='at least 2 frames'):
        wrist_flips(clip)


def test_cut_fraction():
    report = WristFlipReport(threshold_deg=90.0, num_frames=100,
                              events=[], spans=[(0, 10), (50, 55)])
    assert report.cut_fraction == pytest.approx(0.15)


def test_cut_fraction_empty_take_is_zero():
    report = WristFlipReport(threshold_deg=90.0, num_frames=0, events=[], spans=[])
    assert report.cut_fraction == 0.0


_TAKE_JOINTS = list(SPINE_JOINTS) + list(ARM_JOINTS)
_TAKE_PARENTS = np.array([-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12], dtype=np.int32)


def _write_take(tmp_path: Path, poses: np.ndarray) -> Take:
    T = poses.shape[0]
    group_dir = tmp_path / 'mini' / '1'
    group_dir.mkdir(parents=True)

    np.savez(
        group_dir / 'motion.npz',
        rotations=rotmat_to(poses, 'sixd'),
        root=np.zeros((T, 3), dtype=np.float32),
        joints=np.array(_TAKE_JOINTS),
        parents=_TAKE_PARENTS,
        offsets=np.zeros((len(_TAKE_JOINTS), 3), dtype=np.float32),
        fps=np.float32(FPS),
    )
    meta = {
        'dataset': 'mini', 'version': '0.1-test', 'built_by': None,
        'speaker': {'id': '1'}, 'fps': FPS, 'joints': _TAKE_JOINTS,
        'total_frames': T, 'source_format': 'synthetic',
        'takes': [{'sequence_id': 'take0', 'frame_start': 0, 'frame_end': T}],
        'excluded': [],
    }
    (group_dir / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    (tmp_path / 'mini' / 'dataset.json').write_text(json.dumps({
        'dataset': 'mini', 'version': '0.1-test', 'built_by': None,
        'totals': {'groups': 1, 'takes': 1, 'frames': T},
    }), encoding='utf-8')

    ds = load_dataset(tmp_path / 'mini', check_provenance=False)
    return ds.group('1').takes[0]


def test_rigid_take_from_a_processed_take(tmp_path):
    poses = np.tile(np.eye(3, dtype=np.float32), (60, len(_TAKE_JOINTS), 1, 1))
    take = _write_take(tmp_path, poses)
    assert isinstance(take, Take)

    report = rigid_take(take)
    assert report.rigid


def test_wrist_flip_from_a_processed_take(tmp_path):
    poses = np.tile(np.eye(3, dtype=np.float32), (30, len(_TAKE_JOINTS), 1, 1))
    hand_col = _TAKE_JOINTS.index('LeftHand')
    poses[15:, hand_col] = _stepped(15, {0: 175.0})

    take = _write_take(tmp_path, poses)
    report = wrist_flips(take)

    assert report.count == 1
    assert report.events[0].frame == 15
    assert report.events[0].joint == 'LeftHand'


def test_quality_candidates_repeats_include_root_and_exclude_anchor(skel):
    clip = _clip(skel, {}, 5)
    clip.positions[:, skel.root.index, 0] = [0, 0, 1, 1, 2]
    reports = quality_candidates(clip, min_quiet_seconds=0, observed_leg_joints=['LeftUpperLeg'])
    assert [(r.start, r.end) for r in reports if r.reason == 'exact_repeat'] == [(1, 2), (3, 4)]
    assert all(r.status == 'candidate' for r in reports)
    assert any(r.reason == 'low_rotation' for r in reports)


def test_quality_candidates_impulse_differs_from_step_and_fast_motion(skel):
    clip = _clip(skel, {
        'LeftHand': _stepped(8, {3: 120, 4: -120}),
        'RightHand': _stepped(8, {3: 120}),
        'Head': _ramp(8, 100),
    }, 8)
    reports = quality_candidates(clip)
    impulses = [r for r in reports if r.reason == 'single_frame_impulse']
    assert [(r.start, r.end, r.joints) for r in impulses] == [(3, 4, ('LeftHand',))]
    assert len([r for r in reports if r.reason == 'wrist_jump']) == 2
    assert not any(r.reason == 'root_jump' for r in reports)


def test_quality_candidates_root_jump_and_no_mutation(skel):
    clip = _clip(skel, {'Hips': _stepped(6, {2: 120})}, 6)
    poses, positions = clip.poses.copy(), clip.positions.copy()
    assert [(r.start, r.end, r.joints) for r in quality_candidates(clip)
            if r.reason == 'root_jump'] == [(2, 3, ('Hips',))]
    np.testing.assert_array_equal(clip.poses, poses)
    np.testing.assert_array_equal(clip.positions, positions)


@pytest.mark.parametrize('frames', [0, 1])
def test_quality_candidates_short_take_has_no_temporal_evidence(skel, frames):
    assert quality_candidates(_clip(skel, {}, frames)) == []


def _finger_transition_clip(skel, angles, fps=30.0):
    vectors = np.radians(np.asarray(angles))[:, None] * np.array([[1., 0., 0.]])
    rotations = Rotation.from_rotvec(vectors).as_matrix().astype(np.float32)
    clip = _clip(skel, {'LeftMiddleProximal': rotations}, len(angles))
    clip.fps = fps
    clip.metadata.tags['observation_profile'] = {'families': {
        'fingers_left': {'state': 'observed', 'origin': 'captured'}}}
    return clip


def test_finger_burst_is_separate_from_impulse_and_excludes_anchor_and_hold(skel):
    clip = _finger_transition_clip(skel, [0, 50, 110, 160, 160, 160, 160])
    original = clip.poses.copy()
    result = rapid_finger_transitions(clip)
    assert [(r.start, r.end, r.joints, r.status) for r in result] == [
        (1, 4, ('LeftMiddleProximal',), 'candidate')]
    assert result[0].score == pytest.approx(160, abs=.001)
    assert not any(r.reason == 'rapid_finger_transition' for r in quality_candidates(clip))
    np.testing.assert_array_equal(clip.poses, original)


def test_finger_burst_requires_declared_capture_and_respects_joint_override(skel):
    clip = _finger_transition_clip(skel, [0, 50, 110, 160, 160, 160, 160])
    profile = clip.metadata.tags.pop('observation_profile')
    assert not rapid_finger_transitions(clip)
    clip.metadata.tags['observation_profile'] = profile
    for state, origin in [('observed', 'fitted'), ('absent', 'captured'), ('unknown', 'captured')]:
        profile['families']['fingers_left'] = {'state': state, 'origin': origin}
        assert not rapid_finger_transitions(clip)
    profile['families']['fingers_left'] = {'state': 'observed', 'origin': 'authored'}
    assert rapid_finger_transitions(clip)
    profile['joints_override'] = {'LeftMiddleProximal': {'state': 'absent'}}
    assert not rapid_finger_transitions(clip)


@pytest.mark.parametrize('angles', [
    [0, 85, 85, 72, 85, 85, 85, 85],
    list(np.arange(20) * 15),
    list(np.arange(20) * 60),
])
def test_finger_burst_keeps_fast_curl_slow_curl_and_continuous_controls(skel, angles):
    assert not rapid_finger_transitions(_finger_transition_clip(skel, angles))


@pytest.mark.parametrize('fps', [30., 60.])
def test_finger_burst_seconds_scale_with_fps(skel, fps):
    t = np.arange(round(.3 * fps) + 1) / fps
    angles = np.minimum(t / .1 * 160, 160)
    result = rapid_finger_transitions(_finger_transition_clip(skel, angles, fps))
    assert result and result[0].start == 1
    assert result[0].start <= round(.1 * fps) < result[0].end
    assert result[0].end <= round(.2 * fps) + 1


def test_finger_burst_requires_complete_future_hold_and_rounds_conservatively(skel):
    angles = [0, 30, 60, 90, 120, 160] + [160] * 5
    assert not rapid_finger_transitions(_finger_transition_clip(skel, angles, 59.94))
    assert rapid_finger_transitions(_finger_transition_clip(skel, angles + [160], 59.94))
    assert not rapid_finger_transitions(_finger_transition_clip(skel, [0, 160, 160], 5.))


def test_finger_burst_is_invariant_to_left_right_basis_and_reflection(skel):
    clip = _finger_transition_clip(skel, [0, 50, 110, 160, 160, 160, 160])
    expected = rapid_finger_transitions(clip)
    left = Rotation.from_euler('xyz', [13, 21, 47], degrees=True).as_matrix()
    right = Rotation.from_euler('xyz', [-31, 16, 25], degrees=True).as_matrix()
    for a, b in [(left, right), (np.diag([-1, 1, 1]), np.diag([-1, 1, 1]))]:
        changed = _finger_transition_clip(skel, [0, 50, 110, 160, 160, 160, 160])
        changed.poses = a @ changed.poses @ b
        result = rapid_finger_transitions(changed)
        assert [(r.start, r.end, r.joints) for r in result] == [
            (r.start, r.end, r.joints) for r in expected]
        assert result[0].score == pytest.approx(expected[0].score, abs=.001)


@pytest.mark.parametrize('kwargs', [
    {'net_threshold_deg': 181}, {'net_threshold_deg': float('nan')},
    {'max_transition_seconds': 0}, {'hold_seconds': -1}, {'min_peak_deg_s': float('inf')},
    {'hold_threshold_deg': 0},
])
def test_finger_burst_refuses_invalid_settings(skel, kwargs):
    with pytest.raises(ValueError):
        rapid_finger_transitions(_finger_transition_clip(skel, [0, 50, 110, 160]), **kwargs)


def test_finger_burst_refuses_nonfinite_input(skel):
    clip = _finger_transition_clip(skel, [0, 50, 110, 160])
    clip.fps = 0
    with pytest.raises(ValueError, match='fps'):
        rapid_finger_transitions(clip)
    clip.fps = 30
    clip.poses[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='finite rotations'):
        rapid_finger_transitions(clip)


@pytest.mark.parametrize('kwargs', [
    {'flip_threshold_deg': 0}, {'flip_threshold_deg': float('nan')},
    {'impulse_return_ratio': 1}, {'rigid_threshold_deg': -1},
    {'body_impulse_deg_s': float('nan')}, {'finger_impulse_deg_s': -1},
    {'min_quiet_seconds': -1},
])
def test_quality_candidates_invalid_thresholds(skel, kwargs):
    with pytest.raises(ValueError):
        quality_candidates(_clip(skel, {}, 3), **kwargs)


def test_quality_candidates_reject_nonfinite_input(skel):
    clip = _clip(skel, {}, 3)
    clip.positions[1, skel.root.index, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        quality_candidates(clip)


def test_small_finger_impulse_uses_speed_and_preserves_joint_group_thresholds(skel):
    clip = _clip(skel, {
        'LeftIndexProximal': _stepped(5, {2: 20, 3: -20}),
        'RightIndexProximal': _stepped(5, {2: 12, 3: -12}),
        'Head': _stepped(5, {2: 12, 3: -12}),
    }, 5)
    impulses = [r for r in quality_candidates(clip) if r.reason == 'single_frame_impulse']
    assert {r.joints for r in impulses} == {('LeftIndexProximal',), ('Head',)}
    assert all(r.score_units == 'degrees/second' for r in impulses)
    assert not any(r.reason == 'wrist_jump' for r in quality_candidates(clip))


def test_impulse_speed_uses_actual_fps(skel):
    clip = _clip(skel, {'Head': _stepped(5, {2: 6, 3: -6})}, 5)
    assert not any(r.reason == 'single_frame_impulse' for r in quality_candidates(clip))
    clip.fps = 60.
    impulses = [r for r in quality_candidates(clip) if r.reason == 'single_frame_impulse']
    assert len(impulses) == 1 and impulses[0].score == pytest.approx(360., abs=.01)


def test_quiet_candidates_require_duration_and_separate_head_quietness(skel):
    assert not any(r.reason == 'low_rotation' for r in quality_candidates(_clip(skel, {}, 30)))
    clip = _clip(skel, {'Head': _ramp(330, 2.)}, 330)
    assert not any(r.reason == 'low_rotation' for r in quality_candidates(clip))
    assert any(r.reason == 'low_rotation' for r in quality_candidates(
        _clip(skel, {}, 330), observed_leg_joints=['LeftUpperLeg']))


def test_quiet_requires_observed_legs_and_checks_their_motion(skel):
    clip = _clip(skel, {}, 330)
    assert not any(r.reason == 'low_rotation' for r in quality_candidates(clip))
    clip.metadata.tags['observation_profile'] = {
        'families': {'legs': {'state': 'observed', 'origin': 'captured'}}}
    assert any(r.reason == 'low_rotation' for r in quality_candidates(clip))
    clip.poses[:, skel.joint('LeftUpperLeg').index] = _ramp(330, 2.)
    assert not any(r.reason == 'low_rotation' for r in quality_candidates(clip))
    clip.metadata.tags['observation_profile']['joints_override'] = {
        'LeftUpperLeg': {'state': 'absent', 'origin': 'none'}}
    assert any(r.reason == 'low_rotation' for r in quality_candidates(clip))


@pytest.mark.parametrize('state,origin', [('absent', 'none'), ('unknown', 'captured'),
                                         ('observed', 'fitted')])
def test_default_or_fitted_legs_do_not_establish_quietness(skel, state, origin):
    clip = _clip(skel, {}, 330)
    clip.metadata.tags['observation_profile'] = {
        'families': {'legs': {'state': state, 'origin': origin}}}
    assert not any(r.reason == 'low_rotation' for r in quality_candidates(clip))


def test_toe_impulses_require_an_explicit_calibrated_threshold(skel):
    clip = _clip(skel, {'LeftToes': _stepped(5, {2: 20, 3: -20})}, 5)
    assert not any(r.reason == 'single_frame_impulse' for r in quality_candidates(clip))
    events = [r for r in quality_candidates(clip, toe_impulse_deg_s=500)
              if r.reason == 'single_frame_impulse']
    assert len(events) == 1 and events[0].joints == ('LeftToes',)


@pytest.mark.parametrize('kwargs', [{'toe_impulse_deg_s': 0},
                                  {'toe_impulse_deg_s': float('nan')},
                                  {'observed_leg_joints': ['LeftHand']}])
def test_invalid_toe_threshold_or_leg_override(skel, kwargs):
    with pytest.raises(ValueError):
        quality_candidates(_clip(skel, {}, 3), **kwargs)
