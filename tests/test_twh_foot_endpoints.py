"""Foot endpoint direction is anatomical data even when toes have no channels."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core.skeleton import Skeleton
from omnimo.parsers._retarget import calibrate_foot_endpoints
from omnimo.parsers.base import RawMotion, _sjs_yaml_path
from omnimo.parsers.datasets.beat_genea import BEATGeneaParser
from omnimo.parsers.datasets.twh import TWHParser

SJS = Skeleton.from_yaml(_sjs_yaml_path())


class SyntheticTWH(TWHParser):
    ROOT_RETARGET = False
    FINGER_DIRECTION_HANDS = frozenset()
    SOURCE_BASIS_MIRROR = (1., 1., 1.)
    UNIT_SCALE_TO_METRES = 1.


class LegacyTWH(SyntheticTWH):
    FOOT_DIRECTION_ENDPOINTS = {}


def source_motion():
    inverse = {target: raw for raw, target in TWHParser.SJS_MAPPING.items()}
    specs = []
    for joint in SJS.joint_list:
        if joint.name not in inverse:
            continue
        specs.append((inverse[joint.name], inverse[joint.parent.name] if joint.parent else None,
                      joint.offset.copy()))
    for side, sign in [('Left', 1), ('Right', -1)]:
        foot = inverse[side + 'Foot']
        endpoint = Rotation.from_euler('x', sign * 25, degrees=True).apply(
            SJS.joint(side + 'Toes').offset)
        specs.append((foot + '_EndSite', foot, endpoint))
    skeleton = Skeleton.from_hierarchy(specs)
    rng = np.random.default_rng(131)
    vectors = rng.normal(scale=.15, size=(7, len(skeleton), 3))
    for joint in skeleton.joint_list:
        if joint.name.endswith('_EndSite'):
            vectors[:, joint.index] = 0
    rotations = Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(
        7, len(skeleton), 3, 3).astype(np.float32)
    translations = static_offsets_to_translations(skeleton.offsets(), 7)
    return RawMotion(30, skeleton, rotations, translations, has_hands=True)


def test_twh_foot_direction_matches_source_endpoint_without_changing_other_motion():
    raw = source_motion()
    old = LegacyTWH()._to_clip(raw, Path('analytic'))
    new = SyntheticTWH()._to_clip(raw, Path('analytic'))
    source_pos, _ = forward_kinematics(raw.local_rotations, raw.local_translations,
                                      raw.source_skeleton.parent_indices())
    _, old_world = forward_kinematics(old.poses, np.zeros_like(old.positions), SJS.parent_indices())
    _, new_world = forward_kinematics(new.poses, np.zeros_like(new.positions), SJS.parent_indices())
    changed = {SJS.joint(side + 'Foot').index for side in ('Left', 'Right')}
    for joint in SJS.joint_list:
        if joint.index not in changed:
            np.testing.assert_array_equal(old.poses[:, joint.index], new.poses[:, joint.index])
        if joint.name not in {'LeftFoot', 'RightFoot', 'LeftToes', 'RightToes'}:
            np.testing.assert_array_equal(old_world[:, joint.index], new_world[:, joint.index])
    np.testing.assert_array_equal(old.positions[:, 0], new.positions[:, 0])
    for side, letter in [('Left', 'l'), ('Right', 'r')]:
        foot = SJS.joint(side + 'Foot').index
        toe = SJS.joint(side + 'Toes').index
        src = raw.source_skeleton.joint(f'b_{letter}_foot').index
        end = raw.source_skeleton.joint(f'b_{letter}_foot_EndSite').index
        a = source_pos[:, end] - source_pos[:, src]
        b = new.positions[:, toe] - new.positions[:, foot]
        np.testing.assert_allclose(a / np.linalg.norm(a, axis=-1, keepdims=True),
                                   b / np.linalg.norm(b, axis=-1, keepdims=True), atol=2e-6)
        old_steps = Rotation.from_matrix(old.poses[:-1, foot].swapaxes(-1, -2)
                                        @ old.poses[1:, foot]).magnitude()
        new_steps = Rotation.from_matrix(new.poses[:-1, foot].swapaxes(-1, -2)
                                        @ new.poses[1:, foot]).magnitude()
        np.testing.assert_allclose(old_steps, new_steps, atol=2e-6)
        np.testing.assert_array_equal(new.poses[:, toe], np.tile(np.eye(3), (7, 1, 1)))
        assert side + 'Toes' in new.metadata.tags['unmapped_joints']
    assert new.metadata.tags['foot_direction_policy']['toe_channels'] == 'not inferred'


def test_policy_is_twh_only_and_disabling_rest_alignment_disables_it():
    assert not BEATGeneaParser.FOOT_DIRECTION_ENDPOINTS
    raw = source_motion()
    old = LegacyTWH(align_rest_pose=False)._to_clip(raw, Path('analytic'))
    new = SyntheticTWH(align_rest_pose=False)._to_clip(raw, Path('analytic'))
    np.testing.assert_array_equal(old.poses, new.poses)
    assert 'foot_direction_policy' not in new.metadata.tags
    assert LegacyTWH()._cache_options() != SyntheticTWH()._cache_options()


@pytest.mark.parametrize('parent,endpoint', [('Hips', 'b_l_foot_EndSite'),
                                           ('LeftFoot', 'missing'),
                                           ('LeftFoot', 'b_r_foot_EndSite')])
def test_endpoint_policy_rejects_wrong_scope_missing_or_unrelated_reference(parent, endpoint):
    source = source_motion().source_skeleton
    alignment = np.tile(np.eye(3), (len(SJS), 1, 1))
    inverse = {target: raw for raw, target in TWHParser.SJS_MAPPING.items()}
    with pytest.raises(ValueError):
        calibrate_foot_endpoints(SJS, source, inverse, alignment, {parent: endpoint}, (1, 1, 1))
