"""Declared palm geometry fixes frames without fitting captured motion."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._retarget import calibrate_palm_frames
from omnimo.parsers.datasets.beat_genea import BEATGeneaParser
from omnimo.parsers.datasets.twh import TWHParser


def rig(rotation=np.eye(3), collapsed=False):
    points = [('LeftHand', None, [0., 0., 0.]),
              ('LeftIndexProximal', 'LeftHand', [1., 0., 1.]),
              ('LeftMiddleProximal', 'LeftHand', [1., 0., 0.]),
              ('LeftLittleProximal', 'LeftHand', [1., 0., -1.]),
              ('LeftIndexIntermediate', 'LeftIndexProximal', [1., 0., 0.])]
    return Skeleton.from_hierarchy([(n, p, rotation @ np.array([1., 0., 0.] if collapsed else d))
                                    for n, p, d in points])


def test_known_palm_frame_and_noncommuting_axial_motion():
    target = rig()
    expected = Rotation.from_euler('xyz', [35., -82., 137.], degrees=True).as_matrix()
    source = rig(expected)
    mapping = {n: n for n in target.joints}
    old = np.tile(np.eye(3), (len(target), 1, 1))
    result = calibrate_palm_frames(target, source, mapping, old,
                                   frozenset({'LeftHand'}), (1., 1., 1.))
    np.testing.assert_allclose(result, np.tile(expected, (len(target), 1, 1)), atol=1e-7)
    captured = Rotation.from_euler('xyz', [[20, 10, 155], [-45, 70, -130], [95, -22, 60]],
                                   degrees=True).as_matrix()
    world = captured @ result[0]
    np.testing.assert_allclose(world @ result[0].T, captured, atol=1e-7)
    before = Rotation.from_matrix(captured[:-1].transpose(0, 2, 1) @ captured[1:]).magnitude()
    after = Rotation.from_matrix(world[:-1].transpose(0, 2, 1) @ world[1:]).magnitude()
    np.testing.assert_allclose(before, after, atol=1e-7)
    np.testing.assert_array_equal(old, np.tile(np.eye(3), (len(target), 1, 1)))


def test_missing_and_degenerate_landmarks():
    target = rig()
    old = np.tile(np.eye(3), (len(target), 1, 1))
    mapping = {n: n for n in target.joints}
    incomplete = {n: v for n, v in mapping.items() if n != 'LeftLittleProximal'}
    np.testing.assert_array_equal(calibrate_palm_frames(
        target, target, incomplete, old, frozenset({'LeftHand'}), (1., 1., 1.)), old)
    with pytest.raises(ValueError, match='collinear'):
        calibrate_palm_frames(target, rig(collapsed=True), mapping, old,
                              frozenset({'LeftHand'}), (1., 1., 1.))
    with pytest.raises(ValueError, match='only support'):
        calibrate_palm_frames(target, target, mapping, old,
                              frozenset({'Hips'}), (1., 1., 1.))


def test_accepted_twh_policy_and_genea_explicitly_excluded():
    assert TWHParser.PALM_FRAME_HANDS == frozenset({'LeftHand', 'RightHand'})
    assert TWHParser.ANATOMICAL_HINGE_AXES == {
        'RightUpperArm': (0., 0., -1.), 'RightLowerArm': (0., 0., -1.)}
    assert BEATGeneaParser.__dict__['PALM_FRAME_HANDS'] == frozenset()
    assert BEATGeneaParser.__dict__['ANATOMICAL_HINGE_AXES'] == {}


def test_cache_binds_palm_landmark_policy():
    parser = TWHParser()
    before = parser._cache_options()
    parser.PALM_FRAME_HANDS = frozenset()
    after = parser._cache_options()
    assert before != after
    assert after['policies']['PALM_FRAME_HANDS'] == []
