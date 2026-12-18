"""Anatomical rest directions, explicit dataset scopes, and unchanged extremity rotations."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core.skeleton import Skeleton
from omnimo.parsers._retarget import (
    LEG_DIRECTION_JOINTS,
    LIMB_DIRECTION_JOINTS,
    _minimal_swing,
    calibrate_body_directions,
)
from omnimo.parsers.base import BaseParser, RawMotion, _sjs_yaml_path

REFERENCE = Skeleton.from_yaml(_sjs_yaml_path())


class ChannelNeutralParser(BaseParser):
    DATASET_NAME = 'synthetic_directions'
    SOURCE_BASIS_MIRROR = (1.0, 1.0, 1.0)
    UNIT_SCALE_TO_METRES = 1.0
    SJS_MAPPING = {joint.name: joint.name for joint in REFERENCE.joint_list}

    def parse_raw(self, path):
        raise NotImplementedError('Tests construct analytic raw motion directly')


class AnatomicalParser(ChannelNeutralParser):
    BODY_DIRECTION_JOINTS = LIMB_DIRECTION_JOINTS


def raw_motion(rest=False):
    offsets = REFERENCE.offsets().copy()
    for name, axis, angle in [('LeftLowerArm', 'z', 20), ('LeftHand', 'y', -5),
                              ('LeftLowerLeg', 'z', 20), ('LeftFoot', 'z', 20),
                              ('RightLowerLeg', 'z', -15), ('RightFoot', 'z', -15)]:
        index = REFERENCE.joint(name).index
        offsets[index] = Rotation.from_euler(axis, angle, degrees=True).apply(offsets[index])
    offsets[REFERENCE.joint('LeftIndexProximal').index, 2] += 0.03
    source = Skeleton.from_hierarchy([
        (j.name, j.parent.name if j.parent else None, offsets[j.index])
        for j in REFERENCE.joint_list
    ])
    frames = 5
    rng = np.random.default_rng(17)
    vectors = np.zeros((frames, len(source), 3)) if rest else rng.normal(
        scale=0.15, size=(frames, len(source), 3))
    poses = Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().astype(np.float32)
    poses = poses.reshape(frames, len(source), 3, 3)
    translations = static_offsets_to_translations(offsets, frames)
    translations[:, source.root.index] = [0.0, 1.0, 0.0]
    return RawMotion(fps=30, source_skeleton=source, local_rotations=poses,
                     local_translations=translations, has_hands=True)


def worlds(clip):
    return forward_kinematics(clip.poses, np.zeros_like(clip.positions),
                              clip.skeleton.parent_indices())[1]


def test_selected_bones_follow_physical_source_directions():
    raw = raw_motion()
    candidate = AnatomicalParser()._to_clip(raw, Path('analytic'))
    source, _ = forward_kinematics(raw.local_rotations, raw.local_translations,
                                   raw.source_skeleton.parent_indices())
    for parent, child in [('LeftUpperArm', 'LeftLowerArm'), ('LeftLowerArm', 'LeftHand'),
                          ('LeftUpperLeg', 'LeftLowerLeg'), ('LeftLowerLeg', 'LeftFoot')]:
        p, c = [REFERENCE.joint(n).index for n in (parent, child)]
        a, b = source[:, c]-source[:, p], candidate.positions[:, c]-candidate.positions[:, p]
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        b /= np.linalg.norm(b, axis=-1, keepdims=True)
        np.testing.assert_allclose(a, b, atol=2e-6)


def test_hands_feet_and_fingers_keep_their_world_rotations():
    raw = raw_motion()
    baseline = ChannelNeutralParser()._to_clip(raw, Path('analytic'))
    candidate = AnatomicalParser()._to_clip(raw, Path('analytic'))
    before, after = worlds(baseline), worlds(candidate)
    frozen = ['Hips', 'UpperChest', 'Neck', 'Head', 'LeftHand', 'RightHand',
              'LeftFoot', 'RightFoot']
    fingers = [j.index for j in REFERENCE.joint_list if any(
        digit in j.name for digit in ('Thumb', 'Index', 'Middle', 'Ring', 'Little'))]
    indices = [REFERENCE.joint(n).index for n in frozen] + fingers
    np.testing.assert_allclose(before[:, indices], after[:, indices], atol=1e-6)
    np.testing.assert_array_equal(baseline.poses[:, fingers], candidate.poses[:, fingers])
    for name in ('Neck', 'Head'):
        index = REFERENCE.joint(name).index
        np.testing.assert_array_equal(baseline.positions[:, index], candidate.positions[:, index])
    wrist = REFERENCE.joint('LeftHand').index
    assert not np.allclose(baseline.poses[:, wrist], candidate.poses[:, wrist])
    assert candidate.metadata.tags['body_direction_policy']['method'] == 'single-child-swing-v1'


def test_anatomical_rest_is_explicitly_different_from_channel_neutral_rest():
    raw = raw_motion(rest=True)
    baseline = ChannelNeutralParser()._to_clip(raw, Path('rest'))
    candidate = AnatomicalParser()._to_clip(raw, Path('rest'))
    np.testing.assert_allclose(baseline.poses, np.broadcast_to(np.eye(3), baseline.poses.shape))
    index = REFERENCE.joint('LeftUpperArm').index
    assert not np.allclose(candidate.poses[:, index], np.eye(3), atol=1e-3)


@pytest.mark.parametrize('name', ['Hips', 'UpperChest', 'LeftHand', 'LeftFoot', 'not_a_joint'])
def test_invalid_or_branch_parent_cannot_silently_be_fitted(name):
    alignment = np.tile(np.eye(3, dtype=np.float32), (len(REFERENCE), 1, 1))
    with pytest.raises(ValueError):
        calibrate_body_directions(REFERENCE, REFERENCE, ChannelNeutralParser.SJS_MAPPING,
                                  alignment, frozenset({name}), (1, 1, 1))


def test_half_turn_swing_is_finite_proper_and_maps_the_direction():
    result = _minimal_swing(np.array([1., 0, 0]), np.array([-1., 0, 0]))
    np.testing.assert_allclose(result @ [1, 0, 0], [-1, 0, 0], atol=1e-10)
    np.testing.assert_allclose(result.T @ result, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(result), 1.0)


def test_dataset_scopes_are_explicit_and_not_inherited_by_all_smplx_sources():
    from omnimo.parsers.datasets import (
        AmassParser,
        Audio2PhotorealParser,
        BEAT2Parser,
        BEATParser,
        CMUParser,
        Embody3DParser,
        FineDanceParser,
        SeamlessParser,
        SeGParser,
    )
    from omnimo.parsers.smplx_parser import SmplxParser

    assert CMUParser.BODY_DIRECTION_JOINTS == LEG_DIRECTION_JOINTS
    assert Audio2PhotorealParser.BODY_DIRECTION_JOINTS == LEG_DIRECTION_JOINTS
    assert BEATParser.BODY_DIRECTION_JOINTS == frozenset({'Spine', 'Chest', 'Neck'})
    for parser in (AmassParser, BEAT2Parser, Embody3DParser):
        assert parser.BODY_DIRECTION_JOINTS == LIMB_DIRECTION_JOINTS
    for parser in (SmplxParser, FineDanceParser, SeamlessParser, SeGParser):
        assert parser.BODY_DIRECTION_JOINTS == frozenset()


def test_static_leg_frames_do_not_invent_rotations_to_follow_sliding_source_knees():
    class LegsOnly(ChannelNeutralParser):
        BODY_DIRECTION_JOINTS = LEG_DIRECTION_JOINTS

    raw = raw_motion(rest=True)
    translations = raw.local_translations.copy()
    knee = raw.source_skeleton.joint('LeftLowerLeg').index
    translations[2, knee, 0] += .01
    moving = replace(raw, local_translations=translations)
    parser = LegsOnly()
    fixed_clip = parser._to_clip(raw, Path('fixed'))
    moving_clip = parser._to_clip(moving, Path('sliding'))
    np.testing.assert_array_equal(fixed_clip.poses, moving_clip.poses)
    np.testing.assert_array_equal(fixed_clip.positions, moving_clip.positions)
    source_fixed = parser._to_source_clip(raw, Path('fixed'))
    source_moving = parser._to_source_clip(moving, Path('sliding'))
    assert np.linalg.norm(source_fixed.positions[2, knee]
                          - source_moving.positions[2, knee]) > .009


def test_declared_frame_policy_is_explicit_and_alignment_can_be_bypassed():
    from omnimo.parsers.datasets import (
        BandaiParser,
        BEATGeneaParser,
        BEATParser,
        Lafan1Parser,
        TWHParser,
    )

    for parser in (BEATParser, BEATGeneaParser):
        assert parser.ANATOMICAL_HINGE_AXES == {}
        assert parser.ANATOMICAL_FOOT_AXES == {}
    assert set(TWHParser.ANATOMICAL_HINGE_AXES) == {'RightUpperArm', 'RightLowerArm'}
    assert TWHParser.PALM_FRAME_HANDS == frozenset({'LeftHand', 'RightHand'})
    for parser in (BandaiParser, Lafan1Parser):
        assert len(parser.ANATOMICAL_HINGE_AXES) == 8
        assert set(parser.ANATOMICAL_FOOT_AXES) == {'LeftFoot', 'RightFoot'}

    class DeclaredParser(ChannelNeutralParser):
        ANATOMICAL_HINGE_AXES = {'LeftLowerArm': (0., 1., 0.)}

    raw = raw_motion()
    clip = DeclaredParser()._to_clip(raw, Path('analytic'))
    assert clip.metadata.tags['anatomical_frame_policy']['hinge_axes'] == {
        'LeftLowerArm': [0., 1., 0.]}
    bypass = DeclaredParser(align_rest_pose=False)._to_clip(raw, Path('analytic'))
    neutral = ChannelNeutralParser(align_rest_pose=False)._to_clip(raw, Path('analytic'))
    np.testing.assert_array_equal(bypass.poses, neutral.poses)
    assert 'anatomical_frame_policy' not in bypass.metadata.tags
