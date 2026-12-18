"""Source thumb opposition/directions survive a noncongruent canonical fan."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._hand_frames import (
    FINGERS,
    PARTS,
    FingerEndpoint,
    calibrate_hand_directions,
)
from omnimo.parsers.base import BaseParser, RawMotion


def hand_rig(source=False, tips=True):
    specs = [('Hips', None, np.zeros(3)), ('LeftHand', 'Hips', np.array([0., .5, 0.]))]
    rays = {'Thumb': [-.6, 0., .5], 'Index': [.3, 0., 1.],
            'Middle': [0., 0., 1.], 'Ring': [-.2, 0., 1.], 'Little': [-.3, 0., 1.]}
    for finger in FINGERS:
        parent = 'LeftHand'
        along = (np.array([1., 0., 1.]) / np.sqrt(2)
                 if source and finger == 'Thumb' else np.array([0., 0., 1.]))
        for part, length in zip(PARTS, [1., .4, .3], strict=True):
            name = 'Left' + finger + part
            vector = np.array(rays[finger]) * (1.7 if source else 1.) \
                if part == 'Proximal' else length * along
            specs.append((name, parent, vector))
            parent = name
        if source and tips:
            specs.append((parent + '_EndSite', parent, .2 * along))
    return Skeleton.from_hierarchy(specs)


def mapping(target):
    return {name: name for name in target.joints}


@pytest.mark.parametrize('mirror', [(1., 1., 1.), (-1., 1., 1.)])
def test_opposition_and_each_phalanx_direction_survive_real_axial_motion(mirror):
    target, source = hand_rig(), hand_rig(source=True)
    q, refs = calibrate_hand_directions(
        target, source, mapping(target), np.tile(np.eye(3), (len(target), 1, 1)),
        frozenset({'LeftHand'}), mirror)
    assert len(refs) == 15
    np.testing.assert_array_equal(target.offsets(), hand_rig().offsets())
    thumb = target.joint('LeftThumbProximal').index
    index = target.joint('LeftIndexProximal').index
    along = np.array([0., 0., 1.])
    cosine = (q[thumb] @ along) @ (q[index] @ along)
    assert np.rad2deg(np.arccos(np.clip(cosine, -1, 1))) == pytest.approx(45., abs=1e-5)
    np.testing.assert_allclose(np.linalg.det(q), 1., atol=2e-7)
    hand = Rotation.from_euler('xyz', [[17, -32, 49], [-21, 61, 8], [34, 25, -67]],
                               degrees=True).as_matrix()
    axis = np.array([1., 0., 1.]) / np.sqrt(2)
    spin = Rotation.from_rotvec(np.deg2rad([-80., 29., 168.])[:, None] * axis).as_matrix()
    basis = np.diag(mirror)
    source_world = basis @ (hand @ spin) @ basis
    converted_world = source_world @ q[thumb]
    expected = (hand @ spin) @ axis
    np.testing.assert_allclose(converted_world @ along, expected @ basis, atol=1e-7)
    before = Rotation.from_matrix(np.swapaxes(source_world[:-1], -1, -2)
                                  @ source_world[1:]).magnitude()
    after = Rotation.from_matrix(np.swapaxes(converted_world[:-1], -1, -2)
                                 @ converted_world[1:]).magnitude()
    np.testing.assert_allclose(before, after, atol=1e-7)
    for name, ref in refs.items():
        target_joint = target.joint(name)
        next_part = PARTS.index(next(p for p in PARTS if name.endswith(p))) + 1
        vector = (target.joint(name.removesuffix(PARTS[next_part-1]) + PARTS[next_part]).offset
                  if next_part < 3 else target_joint.offset)
        actual = q[target_joint.index] @ vector
        actual /= np.linalg.norm(actual)
        np.testing.assert_allclose(actual, ref['source_rest_direction_mirrored'], atol=1e-7)


def test_distal_geometry_is_required_and_explicit_model_endpoint_is_supported():
    target, source = hand_rig(), hand_rig(source=True, tips=False)
    q = np.tile(np.eye(3), (len(target), 1, 1))
    with pytest.raises(ValueError, match='declared distal endpoint'):
        calibrate_hand_directions(target, source, mapping(target), q,
                                  frozenset({'LeftHand'}), (1., 1., 1.))
    endpoints = {'Left' + f + 'Distal': FingerEndpoint(
        source.joint('Left' + f + 'Distal').offset.copy(), 'model-tip') for f in FINGERS}
    _, refs = calibrate_hand_directions(target, source, mapping(target), q,
                                       frozenset({'LeftHand'}), (1., 1., 1.), endpoints)
    assert all(refs[n]['source_endpoint'] == 'model-tip' for n in endpoints)


class HandParser(BaseParser):
    DATASET_NAME = 'synthetic-hand'
    SJS_MAPPING = {'Hips': 'Hips'}

    def parse_raw(self, path):
        raise NotImplementedError('synthetic in-memory control')


@pytest.mark.parametrize('availability', ['no-hands', 'explicit-absent'])
def test_unobserved_hands_do_not_gain_directions_or_observations(availability):
    target, source = hand_rig(), hand_rig(source=True)
    parser = HandParser(cache=False)
    parser._sjs = target
    parser.SJS_MAPPING = mapping(target)
    raw = RawMotion(
        fps=30, source_skeleton=source,
        local_rotations=np.tile(np.eye(3, dtype=np.float32), (2, len(source), 1, 1)),
        local_translations=np.tile(source.offsets(), (2, 1, 1)),
        has_hands=availability != 'no-hands')
    if availability == 'explicit-absent':
        raw.metadata['observation_profile'] = {
            'families': {'fingers_left': {'state': 'absent', 'origin': 'none'}}}
    before = parser._to_clip(raw, Path('synthetic.bvh'))
    baseline_options = parser._cache_options()
    parser.FINGER_DIRECTION_HANDS = frozenset({'LeftHand'})
    assert parser._cache_options() != baseline_options
    after = parser._to_clip(raw, Path('synthetic.bvh'))
    np.testing.assert_array_equal(before.poses, after.poses)
    np.testing.assert_array_equal(before.positions, after.positions)
    assert 'hand_direction_policy' not in after.metadata.tags


def test_accepted_policy_scope_does_not_leak_to_unverified_or_distinct_rigs():
    from omnimo.parsers.datasets import (
        AmassParser,
        Audio2PhotorealParser,
        BEAT2Parser,
        BEATGeneaParser,
        BEATParser,
        Embody3DParser,
        FineDanceParser,
        SeamlessParser,
    )
    from omnimo.parsers.smplx_parser import SmplxParser
    for cls in (AmassParser, Audio2PhotorealParser, BEAT2Parser, BEATParser,
                Embody3DParser, FineDanceParser):
        assert cls.FINGER_DIRECTION_HANDS == frozenset({'LeftHand', 'RightHand'})
    for cls in (BEATGeneaParser, SeamlessParser, SmplxParser):
        assert not cls.FINGER_DIRECTION_HANDS
    assert Audio2PhotorealParser.DECLARED_ARM_FRAMES
