"""Declared frame conventions preserve outgoing rays and captured axial motion."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._retarget import _declared_axis_frame, calibrate_anatomical_frames


@pytest.mark.parametrize('scale', [1e-10, 1., 1e6])
def test_known_roll_resolved_without_removing_dynamic_axial_motion(scale):
    along = np.array([0., 0., 1.])
    transverse = np.array([0., 1., 0.])
    old = Rotation.from_euler('z', 137, degrees=True).as_matrix()
    new = _declared_axis_frame(old, scale * along, transverse, transverse)
    np.testing.assert_allclose(new, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(old @ along, new @ along, atol=1e-12)
    source = Rotation.from_rotvec(np.deg2rad([-80, 12, 63, 169])[:, None] * along).as_matrix()
    before, after = source @ old, source @ new
    np.testing.assert_allclose(after, source, atol=1e-12)
    for stream in (before, after):
        steps = np.swapaxes(stream[:-1], -1, -2) @ stream[1:]
        np.testing.assert_allclose(
            Rotation.from_matrix(steps).magnitude(), np.deg2rad([92, 51, 106]), atol=1e-12)


@pytest.mark.parametrize('bad', ['zero', 'nan', 'parallel_source', 'parallel_target', 'reflection'])
def test_invalid_reference_rejected(bad):
    q, d, a, b = np.eye(3), np.array([0., 0., 1.]), np.array([0., 1., 0.]), np.array([0., 1., 0.])
    if bad == 'zero':
        d[:] = 0
    elif bad == 'nan':
        b[0] = np.nan
    elif bad == 'parallel_source':
        b = d.copy()
    elif bad == 'parallel_target':
        a = d.copy()
    else:
        q[0, 0] = -1
    with pytest.raises(ValueError):
        _declared_axis_frame(q, d, a, b)


def arm_rig():
    return Skeleton.from_hierarchy([
        ('Hips', None, np.zeros(3)),
        ('LeftShoulder', 'Hips', np.array([1., 0., 0.])),
        ('LeftUpperArm', 'LeftShoulder', np.array([0., 0., 1.])),
        ('LeftLowerArm', 'LeftUpperArm', np.array([0., 0., 1.])),
        ('LeftHand', 'LeftLowerArm', np.array([0., 0., 1.])),
        ('LeftIndexProximal', 'LeftHand', np.array([0., 0., 1.])),
    ])


def test_shoulder_ray_and_mapped_hand_inheritance_without_false_observations():
    skel = arm_rig()
    q = np.tile(Rotation.from_euler('z', 90, degrees=True).as_matrix(), (len(skel), 1, 1))
    original = q.copy()
    mapped = set(skel.joints) - {'LeftIndexProximal'}
    result = calibrate_anatomical_frames(
        skel, mapped, q, {'LeftUpperArm': (0., 1., 0.), 'LeftLowerArm': (0., 1., 0.)}, {})
    for name in ('LeftShoulder', 'LeftUpperArm', 'LeftLowerArm', 'LeftHand'):
        j = skel.joint(name).index
        np.testing.assert_allclose(result[j], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(result[j] @ [0., 0., 1.], q[j] @ [0., 0., 1.], atol=1e-12)
    np.testing.assert_array_equal(q, original)
    np.testing.assert_array_equal(result[-1], q[-1])
    np.testing.assert_array_equal(
        calibrate_anatomical_frames(skel, {'Hips'}, q, {'LeftLowerArm': (0., 1., 0.)}, {}), q)


def test_ankle_complete_frame_and_toe_inheritance():
    skel = Skeleton.from_hierarchy([
        ('LeftLowerLeg', None, np.zeros(3)),
        ('LeftFoot', 'LeftLowerLeg', np.array([0., -1., 0.])),
        ('LeftToes', 'LeftFoot', np.array([0., 0., 1.])),
    ])
    q = np.tile(np.eye(3), (3, 1, 1))
    q[1:] = Rotation.from_euler('z', 180, degrees=True).as_matrix()
    result = calibrate_anatomical_frames(skel, set(skel.joints), q, {}, {'LeftFoot': (-1., 0., 0.)})
    np.testing.assert_allclose(result, np.tile(np.eye(3), (3, 1, 1)), atol=1e-12)
    np.testing.assert_allclose(result[1] @ [0., 0., 1.], q[1] @ [0., 0., 1.], atol=1e-12)
    np.testing.assert_array_equal(
        calibrate_anatomical_frames(skel, {'LeftFoot'}, q, {}, {'LeftFoot': (-1., 0., 0.)}), q)


def test_unsupported_targets_rejected():
    skel = arm_rig()
    q = np.tile(np.eye(3), (len(skel), 1, 1))
    for hinges, feet in [({'Hips': (0., 1., 0.)}, {}), ({}, {'LeftHand': (0., 1., 0.)})]:
        with pytest.raises(ValueError, match='only support'):
            calibrate_anatomical_frames(skel, set(skel.joints), q, hinges, feet)
