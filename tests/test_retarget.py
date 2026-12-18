import numpy as np
import pytest

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._retarget import (
    _kabsch,
    degenerate_subtrees,
    rest_alignment_rotations,
    rest_pose_is_a_stance,
)


def _skeleton(specs):
    """Build a Skeleton from (name, parent, offset) triples."""
    return Skeleton.from_hierarchy(
        [(n, p, np.array(o, dtype=np.float32)) for n, p, o in specs]
    )


def _clavicle_fit(source_clavicle_separation: float):
    sjs = np.array([[0.0, 1.0, 0.0],
                    [-0.6, 0.8, 0.0],
                    [0.6, 0.8, 0.0]])
    sjs /= np.linalg.norm(sjs, axis=1, keepdims=True)

    x, y, z = source_clavicle_separation, 0.96, 0.27
    source = np.array([[0.0, 0.998, 0.056],
                       [-x, y, z],
                       [x, y, z]])
    source /= np.linalg.norm(source, axis=1, keepdims=True)
    return sjs, source


def test_kabsch_is_symmetric_when_the_inputs_are():
    sjs, source = _clavicle_fit(source_clavicle_separation=0.0)
    rotation = _kabsch(sjs, source)

    mirror = np.diag([-1.0, 1.0, 1.0])
    np.testing.assert_allclose(mirror @ rotation @ mirror, rotation, atol=1e-6)


def test_kabsch_agrees_across_rigs_that_differ_only_where_nothing_is_determined():
    sjs, coincident = _clavicle_fit(source_clavicle_separation=0.0)
    _,   separated  = _clavicle_fit(source_clavicle_separation=0.105)

    left_clavicle = sjs[1]
    a = _kabsch(sjs, coincident) @ left_clavicle
    b = _kabsch(sjs, separated) @ left_clavicle

    degrees = np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0)))
    assert degrees < 2.0, f'clavicle resolved {degrees:.1f} deg apart across rigs'


def test_kabsch_identity_when_already_aligned():
    dirs = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    np.testing.assert_allclose(_kabsch(dirs, dirs), np.eye(3), atol=1e-6)


def test_kabsch_recovers_a_known_rotation():
    """A 90 degree turn about Z maps +X->+Y and +Y->-X; Kabsch must find it."""
    source = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    target = np.array([[0, 1.0, 0], [-1.0, 0, 0]])

    rotation = _kabsch(source, target)

    np.testing.assert_allclose(rotation @ source[0], target[0], atol=1e-6)
    np.testing.assert_allclose(rotation @ source[1], target[1], atol=1e-6)


def test_kabsch_returns_proper_rotation_for_single_vector():
    source = np.array([[1.0, 0.0, 0.0]])
    target = np.array([[0.0, 0.0, 1.0]])

    rotation = _kabsch(source, target)

    assert np.linalg.det(rotation) > 0
    np.testing.assert_allclose(rotation @ source[0], target[0], atol=1e-6)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)


def test_kabsch_output_is_orthonormal_for_antiparallel_input():
    """A 180 degree flip is the other degenerate case SVD can mishandle."""
    source = np.array([[1.0, 0.0, 0.0]])
    target = np.array([[-1.0, 0.0, 0.0]])

    rotation = _kabsch(source, target)

    assert np.linalg.det(rotation) > 0
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)


def test_matching_rest_poses_need_no_correction():
    """Two rigs with the same bone axes must produce identity corrections."""
    target = _skeleton([
        ('Hips',  None,   [0, 0, 0]),
        ('Spine', 'Hips', [0, 1, 0]),
        ('Head',  'Spine', [0, 1, 0]),
    ])
    source = _skeleton([
        ('hip',  None,  [0, 0, 0]),
        ('spn',  'hip', [0, 4, 0]),
        ('hd',   'spn', [0, 4, 0]),
    ])

    alignment = rest_alignment_rotations(
        target, source, {'Hips': 'hip', 'Spine': 'spn', 'Head': 'hd'}
    )

    expected = np.tile(np.eye(3), (len(target), 1, 1))
    np.testing.assert_allclose(alignment, expected, atol=1e-6)


def test_bone_along_x_source_is_corrected():
    target = _skeleton([
        ('Hips',  None,    [0, 0, 0]),
        ('Spine', 'Hips',  [0, 1, 0]),
    ])
    source = _skeleton([
        ('hip', None,  [0, 0, 0]),
        ('spn', 'hip', [1, 0, 0]),
    ])

    alignment = rest_alignment_rotations(target, source, {'Hips': 'hip', 'Spine': 'spn'})
    hips = alignment[target.joint('Hips').index]

    np.testing.assert_allclose(hips @ np.array([0, 1.0, 0]), [1.0, 0, 0], atol=1e-6)
    assert np.linalg.det(hips) > 0


def test_leaf_joints_inherit_their_ancestors_correction():
    target = _skeleton([('Hips', None, [0, 0, 0]), ('Spine', 'Hips', [0, 1, 0])])
    source = _skeleton([('hip', None, [0, 0, 0]), ('spn', 'hip', [1, 0, 0])])

    alignment = rest_alignment_rotations(target, source, {'Hips': 'hip', 'Spine': 'spn'})
    hips = alignment[target.joint('Hips').index]
    spine = alignment[target.joint('Spine').index]

    np.testing.assert_allclose(spine, hips, atol=1e-6)

    np.testing.assert_allclose(hips.T @ spine, np.eye(3), atol=1e-6)


def test_unmapped_intermediate_joints_are_spanned():
    target = _skeleton([
        ('Hips',  None,   [0, 0, 0]),
        ('Spine', 'Hips', [0, 2, 0]),
    ])
    source = _skeleton([
        ('hip',   None,    [0, 0, 0]),
        ('twist', 'hip',   [0, 1, 0]),
        ('spn',   'twist', [0, 1, 0]),
    ])

    alignment = rest_alignment_rotations(target, source, {'Hips': 'hip', 'Spine': 'spn'})

    np.testing.assert_allclose(
        alignment[target.joint('Hips').index], np.eye(3), atol=1e-6
    )


def test_basis_mirror_is_applied_to_source_offsets():
    target = _skeleton([
        ('Chest',         None,    [0, 0, 0]),
        ('LeftUpperArm', 'Chest',  [-1, 0, 0]),
    ])
    source = _skeleton([
        ('chest', None,    [0, 0, 0]),
        ('l_arm', 'chest', [1, 0, 0]),
    ])
    mapping = {'Chest': 'chest', 'LeftUpperArm': 'l_arm'}

    with_mirror = rest_alignment_rotations(
        target, source, mapping, basis_mirror=(-1.0, 1.0, 1.0)
    )
    np.testing.assert_allclose(
        with_mirror[target.joint('Chest').index], np.eye(3), atol=1e-6
    )

    without_mirror = rest_alignment_rotations(target, source, mapping)
    assert not np.allclose(
        without_mirror[target.joint('Chest').index], np.eye(3), atol=1e-3
    )


def test_all_alignments_are_proper_rotations():
    """Every returned matrix must be a rotation, never a reflection."""
    target = _skeleton([
        ('Hips',   None,    [0, 0, 0]),
        ('Spine',  'Hips',  [0, 1, 0]),
        ('LeftUpperArm', 'Spine', [-1, 0, 0]),
        ('RightUpperArm', 'Spine', [1, 0, 0]),
    ])
    source = _skeleton([
        ('hip', None,  [0, 0, 0]),
        ('spn', 'hip', [1, 0, 0]),
        ('la',  'spn', [0, 0, 1]),
        ('ra',  'spn', [0, 0, -1]),
    ])

    alignment = rest_alignment_rotations(
        target, source,
        {'Hips': 'hip', 'Spine': 'spn', 'LeftUpperArm': 'la', 'RightUpperArm': 'ra'},
    )

    for index, matrix in enumerate(alignment):
        assert np.linalg.det(matrix) == pytest.approx(1.0, abs=1e-5), f'joint {index}'
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-5)


def _arm_and_hand(source_fan: float):
    target = _skeleton([
        ('Hips',          None,           [0, 0, 0]),
        ('Spine',         'Hips',         [0, 1, 0]),
        ('LeftUpperArm',  'Spine',        [-1, 0, 0]),
        ('LeftLowerArm',  'LeftUpperArm', [-1, 0, 0]),
        ('LeftHand',      'LeftLowerArm', [-1, 0, 0]),
        ('LeftIndexProximal',     'LeftHand',           [-0.9, 0, 0.1]),
        ('LeftIndexIntermediate', 'LeftIndexProximal',  [-0.4, 0, 0]),
        ('LeftMiddleProximal',    'LeftHand',           [-0.9, 0, 0]),
        ('LeftLittleProximal',    'LeftHand',           [-0.9, 0, -0.1]),
    ])
    source = _skeleton([
        ('hip',   None,   [0, 0, 0]),
        ('spn',   'hip',  [0, 1, 0]),
        ('arm',   'spn',  [-1, 0, 0]),
        ('fore',  'arm',  [-1, 0, 0]),
        ('wrist', 'fore', [-1, 0, 0]),
        ('idx1',  'wrist', [-0.9, 0, source_fan]),
        ('idx2',  'idx1',  [-0.4, 0, 0.1]),
        ('mid1',  'wrist', [-0.9, 0, 0]),
        ('lit1',  'wrist', [-0.9, 0, -source_fan]),
    ])
    mapping = {
        'Hips': 'hip', 'Spine': 'spn',
        'LeftUpperArm': 'arm', 'LeftLowerArm': 'fore', 'LeftHand': 'wrist',
        'LeftIndexProximal': 'idx1', 'LeftIndexIntermediate': 'idx2',
        'LeftMiddleProximal': 'mid1', 'LeftLittleProximal': 'lit1',
    }
    return target, source, mapping


def test_the_hand_inherits_rather_than_fitting_its_own_shape():
    target, source, mapping = _arm_and_hand(source_fan=0.4)
    alignment = rest_alignment_rotations(target, source, mapping)

    wrist = alignment[target.joint('LeftHand').index]
    forearm = alignment[target.joint('LeftLowerArm').index]

    np.testing.assert_allclose(forearm.T @ wrist, np.eye(3), atol=1e-6)
    for name in ('LeftIndexProximal', 'LeftIndexIntermediate',
                 'LeftMiddleProximal', 'LeftLittleProximal'):
        np.testing.assert_allclose(
            wrist.T @ alignment[target.joint(name).index], np.eye(3), atol=1e-6,
            err_msg=f'{name} did not come back at rest',
        )


def test_the_hand_rule_does_not_reach_above_the_wrist():
    target, source, mapping = _arm_and_hand(source_fan=0.1)

    source = _skeleton([
        ('hip',   None,   [0, 0, 0]),
        ('spn',   'hip',  [1, 0, 0]),
        ('arm',   'spn',  [-1, 0, 0]),
        ('fore',  'arm',  [-1, 0, 0]),
        ('wrist', 'fore', [-1, 0, 0]),
        ('idx1',  'wrist', [-0.9, 0, 0.1]),
        ('idx2',  'idx1',  [-0.4, 0, 0]),
        ('mid1',  'wrist', [-0.9, 0, 0]),
        ('lit1',  'wrist', [-0.9, 0, -0.1]),
    ])

    alignment = rest_alignment_rotations(target, source, mapping)
    hips = alignment[target.joint('Hips').index]

    np.testing.assert_allclose(hips @ np.array([0, 1.0, 0]), [1.0, 0, 0], atol=1e-6)


def test_a_hand_that_already_agrees_is_left_alone():
    target, source, mapping = _arm_and_hand(source_fan=0.1)
    source = _skeleton([
        ('hip',   None,   [0, 0, 0]),
        ('spn',   'hip',  [0, 1, 0]),
        ('arm',   'spn',  [-1, 0, 0]),
        ('fore',  'arm',  [-1, 0, 0]),
        ('wrist', 'fore', [-1, 0, 0]),
        ('idx1',  'wrist', [-0.9, 0, 0.1]),
        ('idx2',  'idx1',  [-0.4, 0, 0]),
        ('mid1',  'wrist', [-0.9, 0, 0]),
        ('lit1',  'wrist', [-0.9, 0, -0.1]),
    ])

    alignment = rest_alignment_rotations(target, source, mapping)

    expected = np.tile(np.eye(3), (len(target), 1, 1))
    np.testing.assert_allclose(alignment, expected, atol=1e-6)


def _body(spine, left_leg, right_leg, arm):
    spine, left_leg, right_leg, arm = (
        np.asarray(v, dtype=float) for v in (spine, left_leg, right_leg, arm)
    )
    return _skeleton([
        ('Hips',          None,            [0, 0, 0]),
        ('Spine',         'Hips',          spine * 40),
        ('Neck',          'Spine',         spine * 20),
        ('Head',          'Neck',          spine * 10),
        ('LeftShoulder',  'Spine',         -arm * 5),
        ('LeftUpperArm',  'LeftShoulder',  -arm * 25),
        ('RightShoulder', 'Spine',         arm * 5),
        ('RightUpperArm', 'RightShoulder', arm * 25),
        ('LeftUpperLeg',  'Hips',          [-8, 0, 0]),
        ('LeftLowerLeg',  'LeftUpperLeg',  left_leg * 40),
        ('LeftFoot',      'LeftLowerLeg',  left_leg * 40),
        ('RightUpperLeg', 'Hips',          [8, 0, 0]),
        ('RightLowerLeg', 'RightUpperLeg', right_leg * 40),
        ('RightFoot',     'RightLowerLeg', right_leg * 40),
    ])


_IDENTITY_MAPPING = {n: n for n in (
    'Hips', 'Spine', 'Neck', 'Head',
    'LeftShoulder', 'LeftUpperArm', 'RightShoulder', 'RightUpperArm',
    'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot',
    'RightUpperLeg', 'RightLowerLeg', 'RightFoot',
)}


def _t_pose():
    """Head up, feet down, arms out — a rig whose rest pose is its neutral."""
    return _body(spine=[0, 1, 0], left_leg=[0, -1, 0], right_leg=[0, -1, 0],
                 arm=[1, 0, 0])


def _starfish():
    return _body(spine=[1, 0, 0], left_leg=[1, 0, 0], right_leg=[-1, 0, 0],
                 arm=[1, 0, 0])


def test_a_t_pose_rest_is_recognised_as_a_stance():
    assert rest_pose_is_a_stance(_t_pose(), _IDENTITY_MAPPING)


def test_a_bone_local_rest_is_not_a_stance():
    """The starfish must be rejected, or it gets Q = I and every bone is 90 out."""
    assert not rest_pose_is_a_stance(_starfish(), _IDENTITY_MAPPING)


def test_the_feet_are_tested_one_at_a_time():
    starfish = _starfish()
    positions = {}
    for joint in starfish.joint_list:
        positions[joint.name] = (
            joint.offset.astype(float) if joint.parent is None
            else positions[joint.parent.name] + joint.offset
        )
    midpoint = (positions['LeftFoot'] + positions['RightFoot']) / 2.0
    assert abs(midpoint[0]) < 1e-6, 'the trap requires the feet to cancel'

    assert not rest_pose_is_a_stance(starfish, _IDENTITY_MAPPING)


def test_a_stance_rig_gets_no_correction_at_all():
    target = _t_pose()
    source = _body(spine=[0, 1, 0], left_leg=[-0.30, -0.95, 0],
                   right_leg=[0.30, -0.95, 0], arm=[0.99, 0.14, 0])

    alignment = rest_alignment_rotations(target, source, _IDENTITY_MAPPING)

    np.testing.assert_allclose(
        alignment, np.tile(np.eye(3), (len(target), 1, 1)), atol=1e-6
    )


def test_rest_in_rest_out_holds_above_the_wrist_on_a_stance_rig():
    target = _t_pose()
    source = _body(spine=[0, 1, 0], left_leg=[-0.30, -0.95, 0],
                   right_leg=[0.30, -0.95, 0], arm=[0.99, 0.14, 0])

    alignment = rest_alignment_rotations(target, source, _IDENTITY_MAPPING)

    for joint in target.joint_list:
        if joint.name not in _IDENTITY_MAPPING:
            continue
        ancestor = next(
            (a for a in joint.ancestors() if a.name in _IDENTITY_MAPPING), None
        )
        parent_q = (np.eye(3) if ancestor is None
                    else alignment[ancestor.index])
        np.testing.assert_allclose(
            parent_q.T @ alignment[joint.index], np.eye(3), atol=1e-6,
            err_msg=f'{joint.name} does not return to rest',
        )


def test_a_rig_without_the_landmarks_still_fits():
    source = _skeleton([('hip', None, [0, 0, 0]), ('spn', 'hip', [1, 0, 0])])
    assert not rest_pose_is_a_stance(source, {'Hips': 'hip', 'Spine': 'spn'})


def _stance_body_with_limbs(arm_lateral: float, leg_lateral: float):
    return _skeleton([
        ('Hips',          None,            [0, 0, 0]),
        ('Spine',         'Hips',          [0, 40, 0]),
        ('Neck',          'Spine',         [0, 20, 0]),
        ('Head',          'Neck',          [0, 10, 0]),
        ('LeftShoulder',  'Spine',         [-arm_lateral, 8, 5]),
        ('LeftUpperArm',  'LeftShoulder',  [-arm_lateral, 18, 0]),
        ('RightShoulder', 'Spine',         [arm_lateral, 8, 5]),
        ('RightUpperArm', 'RightShoulder', [arm_lateral, 18, 0]),
        ('LeftUpperLeg',  'Hips',          [-leg_lateral, 0, 0]),
        ('LeftLowerLeg',  'LeftUpperLeg',  [0, -40, 0]),
        ('LeftFoot',      'LeftLowerLeg',  [0, -40, 0]),
        ('RightUpperLeg', 'Hips',          [leg_lateral, 0, 0]),
        ('RightLowerLeg', 'RightUpperLeg', [0, -40, 0]),
        ('RightFoot',     'RightLowerLeg', [0, -40, 0]),
    ])


def _rescaled(skeleton: Skeleton, factor: float) -> Skeleton:
    return _skeleton([
        (j.name, j.parent.name if j.parent is not None else None, j.offset * factor)
        for j in skeleton.joint_list
    ])


def test_a_degenerate_arm_chain_is_named():
    source = _stance_body_with_limbs(arm_lateral=0.0, leg_lateral=8.0)
    assert degenerate_subtrees(source, _IDENTITY_MAPPING) == frozenset({'arm'})


def test_a_degenerate_leg_chain_is_named_too():
    source = _stance_body_with_limbs(arm_lateral=10.0, leg_lateral=0.0)
    assert degenerate_subtrees(source, _IDENTITY_MAPPING) == frozenset({'leg'})


def test_a_healthy_stance_rig_has_no_degenerate_subtree():
    source = _stance_body_with_limbs(arm_lateral=10.0, leg_lateral=8.0)
    assert degenerate_subtrees(source, _IDENTITY_MAPPING) == frozenset()


def test_degenerate_subtree_tolerance_is_scale_invariant():
    healthy = _stance_body_with_limbs(arm_lateral=10.0, leg_lateral=8.0)
    degenerate = _stance_body_with_limbs(arm_lateral=0.0, leg_lateral=8.0)

    assert degenerate_subtrees(healthy, _IDENTITY_MAPPING) == frozenset()
    assert degenerate_subtrees(_rescaled(healthy, 0.01), _IDENTITY_MAPPING) == frozenset()

    assert degenerate_subtrees(degenerate, _IDENTITY_MAPPING) == frozenset({'arm'})
    assert (degenerate_subtrees(_rescaled(degenerate, 0.01), _IDENTITY_MAPPING)
            == frozenset({'arm'}))


def test_ordering_and_degeneracy_are_independent_questions():
    source = _stance_body_with_limbs(arm_lateral=0.0, leg_lateral=8.0)
    assert rest_pose_is_a_stance(source, _IDENTITY_MAPPING)
    assert degenerate_subtrees(source, _IDENTITY_MAPPING) == frozenset({'arm'})


def test_a_degenerate_subtree_fits_while_the_rest_of_a_stance_rig_does_not():
    target = _t_pose()
    source = _stance_body_with_limbs(arm_lateral=0.0, leg_lateral=8.0)

    alignment = rest_alignment_rotations(target, source, _IDENTITY_MAPPING)

    untouched = ('Hips', 'Spine', 'Neck', 'Head',
                 'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot',
                 'RightUpperLeg', 'RightLowerLeg', 'RightFoot')
    for name in untouched:
        np.testing.assert_allclose(
            alignment[target.joint(name).index], np.eye(3), atol=1e-6,
            err_msg=f'{name} should be untouched -- it is outside the degenerate subtree',
        )

    for name in ('LeftShoulder', 'LeftUpperArm', 'RightShoulder', 'RightUpperArm'):
        assert not np.allclose(
            alignment[target.joint(name).index], np.eye(3), atol=1e-3
        ), f'{name} should have been fitted -- its subtree is degenerate'


def test_a_healthy_stance_rig_is_unaffected_by_the_subtree_mechanism():
    target = _t_pose()
    source = _stance_body_with_limbs(arm_lateral=10.0, leg_lateral=8.0)

    alignment = rest_alignment_rotations(target, source, _IDENTITY_MAPPING)

    np.testing.assert_allclose(
        alignment, np.tile(np.eye(3), (len(target), 1, 1)), atol=1e-6
    )


def test_a_non_stance_rig_fits_everywhere_regardless_of_subtree():
    target = _t_pose()
    source = _starfish()
    assert not rest_pose_is_a_stance(source, _IDENTITY_MAPPING)

    alignment = rest_alignment_rotations(target, source, _IDENTITY_MAPPING)

    for name in ('Hips', 'LeftUpperLeg'):
        assert not np.allclose(
            alignment[target.joint(name).index], np.eye(3), atol=1e-3
        ), f'{name} should have been fitted -- this rig has no declared neutral pose'


def test_the_hand_still_inherits_inside_a_degenerate_subtree():
    target = _skeleton([
        ('Hips',              None,            [0, 0, 0]),
        ('Spine',             'Hips',          [0, 40, 0]),
        ('Neck',              'Spine',         [0, 20, 0]),
        ('Head',              'Neck',          [0, 10, 0]),
        ('LeftShoulder',      'Spine',         [-5, 8, 0]),
        ('LeftUpperArm',      'LeftShoulder',  [-25, 0, 0]),
        ('LeftLowerArm',      'LeftUpperArm',  [-25, 0, 0]),
        ('LeftHand',          'LeftLowerArm',  [-20, 0, 0]),
        ('LeftIndexProximal', 'LeftHand',      [-9, 0, 1]),
        ('RightShoulder',     'Spine',         [5, 8, 0]),
        ('RightUpperArm',     'RightShoulder', [25, 0, 0]),
        ('LeftUpperLeg',      'Hips',          [-8, 0, 0]),
        ('LeftLowerLeg',      'LeftUpperLeg',  [0, -40, 0]),
        ('LeftFoot',          'LeftLowerLeg',  [0, -40, 0]),
    ])
    source = _skeleton([
        ('Hips',              None,            [0, 0, 0]),
        ('Spine',             'Hips',          [0, 40, 0]),
        ('Neck',              'Spine',         [0, 20, 0]),
        ('Head',              'Neck',          [0, 10, 0]),
        ('LeftShoulder',      'Spine',         [0, 8, 5]),
        ('LeftUpperArm',      'LeftShoulder',  [0, 18, 0]),
        ('LeftLowerArm',      'LeftUpperArm',  [-20, 4, 0]),
        ('LeftHand',          'LeftLowerArm',  [-15, 0, 2]),
        ('LeftIndexProximal', 'LeftHand',      [-9, 0, 3]),
        ('RightShoulder',     'Spine',         [0, 8, 5]),
        ('RightUpperArm',     'RightShoulder', [0, 18, 0]),
        ('LeftUpperLeg',      'Hips',          [-8, 0, 0]),
        ('LeftLowerLeg',      'LeftUpperLeg',  [0, -40, 0]),
        ('LeftFoot',          'LeftLowerLeg',  [0, -40, 0]),
    ])
    mapping = {n: n for n in (
        'Hips', 'Spine', 'Neck', 'Head',
        'LeftShoulder', 'LeftUpperArm', 'LeftLowerArm', 'LeftHand', 'LeftIndexProximal',
        'RightShoulder', 'RightUpperArm',
        'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot',
    )}
    assert rest_pose_is_a_stance(source, mapping)
    assert degenerate_subtrees(source, mapping) == frozenset({'arm'})

    alignment = rest_alignment_rotations(target, source, mapping)

    for name in ('Hips', 'Spine', 'Neck', 'Head',
                 'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot'):
        np.testing.assert_allclose(
            alignment[target.joint(name).index], np.eye(3), atol=1e-6
        )

    shoulder = alignment[target.joint('LeftShoulder').index]
    assert not np.allclose(shoulder, np.eye(3), atol=1e-3), (
        'the shoulder is inside the degenerate subtree and must be fitted'
    )

    forearm = alignment[target.joint('LeftLowerArm').index]
    wrist = alignment[target.joint('LeftHand').index]
    finger = alignment[target.joint('LeftIndexProximal').index]
    np.testing.assert_allclose(forearm.T @ wrist, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(wrist.T @ finger, np.eye(3), atol=1e-6)
