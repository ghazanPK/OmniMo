from pathlib import Path

import numpy as np
import pytest

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._orientation import (
    GROSS_TURN_DEGREES,
    body_frame,
    rest_positions,
    rig_turn,
    rotation_axis,
    turn_skeleton,
    turn_world_rotations,
)
from omnimo.parsers.base import RawMotion
from omnimo.parsers.bvh_parser import BvhParser

BVH_MIRROR = (-1.0, 1.0, 1.0)

SJS_TO_SOURCE = {
    'Hips': 'Hips',
    'Head': 'Head',
    'LeftUpperArm': 'LeftArm',
    'RightUpperArm': 'RightArm',
}

SOURCE_TO_SJS = {
    'Hips': 'Hips',
    'Spine': 'Spine',
    'Neck': 'Neck',
    'Head': 'Head',
    'LeftShoulder': 'LeftShoulder',
    'RightShoulder': 'RightShoulder',
    'LeftArm': 'LeftUpperArm',
    'RightArm': 'RightUpperArm',
}

RIG = [
    ('Hips',          None,            [0.0, 0.0, 0.0]),
    ('Spine',         'Hips',          [0.0, 20.0, 0.0]),
    ('Neck',          'Spine',         [0.0, 25.0, 0.0]),
    ('Head',          'Neck',          [0.0, 10.0, 0.0]),
    ('LeftShoulder',  'Spine',         [0.0, 20.0, 5.0]),
    ('RightShoulder', 'Spine',         [0.0, 20.0, 5.0]),
    ('LeftArm',       'LeftShoulder',  [15.0, 0.0, 0.0]),
    ('RightArm',      'RightShoulder', [-15.0, 0.0, 0.0]),
]


def _yaw(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), 0.0, np.sin(a)],
                     [0.0, 1.0, 0.0],
                     [-np.sin(a), 0.0, np.cos(a)]])


def _rig(turn=None, specs=None):
    specs = specs if specs is not None else RIG
    if turn is not None:
        specs = [(n, p, list(turn @ np.array(o))) for n, p, o in specs]
    return Skeleton.from_hierarchy(
        [(n, p, np.array(o, dtype=np.float32)) for n, p, o in specs]
    )


@pytest.fixture(scope='module')
def parser():
    """A parser over the synthetic rig. Loads SJS; touches no dataset."""
    class _SyntheticParser(BvhParser):
        DATASET_NAME = 'synthetic'
        HAS_HANDS = False
        UNIT_SCALE_TO_METRES = 0.01
        SJS_MAPPING = SOURCE_TO_SJS

    return _SyntheticParser()


@pytest.fixture(scope='module')
def sjs(parser):
    return parser._sjs


def test_an_unturned_rig_is_left_alone(sjs):
    assert rig_turn(sjs, _rig(), SJS_TO_SOURCE, BVH_MIRROR) is None


def test_a_half_turn_is_detected(sjs):
    turn = rig_turn(sjs, _rig(_yaw(180)), SJS_TO_SOURCE, BVH_MIRROR)
    assert turn is not None
    degrees = np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))
    assert degrees == pytest.approx(180.0, abs=1e-3)


def test_the_detected_turn_undoes_the_applied_one(sjs):
    """Detection must recover the turn itself, not merely notice one."""
    for applied in (90.0, 180.0, -90.0):
        turned = _rig(_yaw(applied))
        turn = rig_turn(sjs, turned, SJS_TO_SOURCE, BVH_MIRROR)
        assert turn is not None, f'{applied} deg went undetected'
        np.testing.assert_allclose(
            turn_skeleton(turned, turn).offsets(), _rig().offsets(), atol=1e-4
        )


def test_a_small_difference_is_left_to_the_per_joint_fit(sjs):
    assert rig_turn(sjs, _rig(_yaw(GROSS_TURN_DEGREES - 5)),
                    SJS_TO_SOURCE, BVH_MIRROR) is None


def test_a_rig_tipped_about_a_horizontal_axis_is_left_alone(sjs):
    tipped = np.array([[1.0, 0.0, 0.0],
                       [0.0, 0.0, -1.0],
                       [0.0, 1.0, 0.0]])
    assert rig_turn(sjs, _rig(tipped), SJS_TO_SOURCE, BVH_MIRROR) is None


def test_only_the_four_frame_joints_decide(sjs):
    rerouted = [
        ('Hips',          None,            [0.0, 0.0, 0.0]),
        ('Spine',         'Hips',          [0.0, 12.0, 0.0]),
        ('Spine1',        'Spine',         [0.0, 8.0, 0.0]),
        ('Neck',          'Spine1',        [0.0, 25.0, 0.0]),
        ('Head',          'Neck',          [0.0, 10.0, 0.0]),
        ('LeftShoulder',  'Spine1',        [4.0, 20.0, 5.0]),
        ('RightShoulder', 'Spine1',        [-4.0, 20.0, 5.0]),
        ('LeftArm',       'LeftShoulder',  [11.0, 0.0, 0.0]),
        ('RightArm',      'RightShoulder', [-11.0, 0.0, 0.0]),
    ]
    assert rig_turn(sjs, _rig(specs=rerouted), SJS_TO_SOURCE, BVH_MIRROR) is None


def test_missing_frame_joints_are_not_guessed_at(sjs):
    """A rig without the joints the frame needs gets no correction at all."""
    assert rig_turn(sjs, _rig(_yaw(180)), {'Hips': 'Hips', 'Head': 'Head'},
                    BVH_MIRROR) is None


def test_the_body_frame_is_a_proper_rotation():
    rig = _rig()
    idx = {j.name: j.index for j in rig.joint_list}
    frame = body_frame(rest_positions(rig), idx['Hips'], idx['Head'],
                       idx['LeftArm'], idx['RightArm'])
    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-6)
    assert np.linalg.det(frame) == pytest.approx(1.0, abs=1e-6)


def test_the_body_frame_declines_a_degenerate_body():
    """Coincident joints give no direction, and inventing one would be worse."""
    assert body_frame(np.zeros((4, 3)), 0, 1, 2, 3) is None


@pytest.mark.parametrize('degrees', [30.0, 90.0, 179.0, 180.0, -90.0])
def test_the_rotation_axis_survives_a_half_turn(degrees):
    axis = rotation_axis(_yaw(degrees))
    assert abs(abs(axis @ np.array([0.0, 1.0, 0.0])) - 1.0) < 1e-6


def _world_positions(skeleton, world_rotations):
    """(T, J, 3) from world rotations and rest offsets, root at the origin."""
    parents = skeleton.parent_indices()
    offsets = skeleton.offsets().astype(np.float64)
    T, J = world_rotations.shape[:2]
    out = np.zeros((T, J, 3))
    for j in range(1, J):
        p = parents[j]
        out[:, j] = out[:, p] + np.einsum('tab,b->ta',
                                          world_rotations[:, p], offsets[j])
    return out


def _random_rotations(shape, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape + (3, 3))
    for index in np.ndindex(shape):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        out[index] = q * np.sign(np.linalg.det(q))
    return out


def test_turning_a_rig_does_not_move_the_character():
    rig = _rig()
    world = _random_rotations((5, len(rig)))
    turn = _yaw(180)

    before = _world_positions(rig, world)
    after = _world_positions(turn_skeleton(rig, turn),
                             turn_world_rotations(world, turn))

    np.testing.assert_allclose(after, before, atol=1e-6)


def test_the_turned_skeleton_keeps_its_bone_lengths():
    """A rotation cannot change a distance. If it did, the fix would be a scale."""
    rig = _rig()
    np.testing.assert_allclose(
        np.linalg.norm(turn_skeleton(rig, _yaw(180)).offsets(), axis=1),
        np.linalg.norm(rig.offsets(), axis=1),
        atol=1e-5,
    )


def _raw(skeleton, local_rotations, root_trajectory):
    """A RawMotion over `skeleton`, rest offsets repeated per frame."""
    T = local_rotations.shape[0]
    translations = np.tile(skeleton.offsets().astype(np.float32), (T, 1, 1))
    translations[:, 0] = root_trajectory
    return RawMotion(
        fps=30.0,
        source_skeleton=skeleton,
        local_rotations=local_rotations.astype(np.float32),
        local_translations=translations,
    )


def test_a_turned_rig_retargets_to_the_same_thing_as_an_unturned_one(parser):
    rig = _rig()
    T, J = 4, len(rig)
    turn = _yaw(180)

    local = _random_rotations((T, J), seed=7)
    trajectory = np.tile(np.array([3.0, 90.0, -2.0], dtype=np.float32), (T, 1))

    local_turned = np.einsum('ab,tjbc,dc->tjad', turn, local, turn)
    local_turned[:, 0] = local[:, 0] @ turn.T

    plain = parser._to_clip(_raw(rig, local, trajectory), Path('plain.bvh'))
    turned = parser._to_clip(
        _raw(_rig(turn), local_turned, trajectory), Path('turned.bvh')
    )

    np.testing.assert_allclose(turned.positions, plain.positions, atol=1e-5)
    np.testing.assert_allclose(turned.poses, plain.poses, atol=1e-5)


def test_the_upper_arm_span_is_what_the_defect_broke(parser):
    sjs = parser._sjs
    left = sjs.joint('LeftUpperArm').index
    right = sjs.joint('RightUpperArm').index

    rig = _rig()
    T, J = 4, len(rig)
    turn = _yaw(180)
    trajectory = np.zeros((T, 3), dtype=np.float32)

    local = _random_rotations((T, J), seed=11)
    above_the_arms = [rig.joint(n).index for n in
                      ('Hips', 'Spine', 'Neck', 'Head',
                       'LeftShoulder', 'RightShoulder')]
    local[:, above_the_arms] = np.eye(3)

    local_turned = np.einsum('ab,tjbc,dc->tjad', turn, local, turn)
    local_turned[:, 0] = local[:, 0] @ turn.T

    def span_of(skeleton, rotations, label):
        clip = parser._to_clip(_raw(skeleton, rotations, trajectory),
                               Path(f'{label}.bvh'))
        return np.linalg.norm(
            clip.positions[:, left] - clip.positions[:, right], axis=1
        )

    plain = span_of(rig, local, 'plain')
    turned = span_of(_rig(turn), local_turned, 'turned')

    assert plain.std() < 1e-5
    np.testing.assert_allclose(turned, plain, atol=1e-5)

    assert plain[0] > 0.3
