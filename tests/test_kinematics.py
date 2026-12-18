import numpy as np
import pytest

from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations


RZ90 = np.array([
    [0.0, -1.0, 0.0],
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
], dtype=np.float32)

RX90 = np.array([
    [1.0, 0.0,  0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0,  0.0],
], dtype=np.float32)

IDENTITY = np.eye(3, dtype=np.float32)


CHAIN_PARENTS = np.array([-1, 0, 1], dtype=np.int32)
CHAIN_OFFSETS = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float32)


def _chain(*rotations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    local_rot = np.stack(rotations)[None, ...]
    local_trans = static_offsets_to_translations(CHAIN_OFFSETS, num_frames=1)
    return local_rot.astype(np.float32), local_trans


def test_identity_rotations_give_rest_pose():
    rot, trans = _chain(IDENTITY, IDENTITY, IDENTITY)
    pos, _ = forward_kinematics(rot, trans, CHAIN_PARENTS)

    expected = np.array([[0.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0],
                         [0.0, 2.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(pos[0], expected, atol=1e-6)


def test_root_rotation_swings_the_chain():
    rot, trans = _chain(RZ90, IDENTITY, IDENTITY)
    pos, _ = forward_kinematics(rot, trans, CHAIN_PARENTS)

    expected = np.array([[ 0.0, 0.0, 0.0],
                         [-1.0, 0.0, 0.0],
                         [-2.0, 0.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(pos[0], expected, atol=1e-6)


def test_leaf_rotation_moves_nothing():
    """A rotation on the leaf has no positional effect — it has no children."""
    rot_rest, trans = _chain(IDENTITY, IDENTITY, IDENTITY)
    rot_spun, _     = _chain(IDENTITY, IDENTITY, RZ90)

    pos_rest, _ = forward_kinematics(rot_rest, trans, CHAIN_PARENTS)
    pos_spun, _ = forward_kinematics(rot_spun, trans, CHAIN_PARENTS)

    np.testing.assert_allclose(pos_rest, pos_spun, atol=1e-6)


def test_nested_rotation_composition_order():
    rot, trans = _chain(RZ90, RX90, IDENTITY)
    pos, world_rot = forward_kinematics(rot, trans, CHAIN_PARENTS)

    expected = np.array([[ 0.0, 0.0, 0.0],
                         [-1.0, 0.0, 0.0],
                         [-1.0, 0.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(pos[0], expected, atol=1e-6)

    np.testing.assert_allclose(world_rot[0, 1], RZ90 @ RX90, atol=1e-6)


def test_per_joint_translation_is_rotated_by_parent():
    rot, trans = _chain(RZ90, IDENTITY, IDENTITY)
    trans[0, 1] = [0.0, 2.0, 0.0]

    pos, _ = forward_kinematics(rot, trans, CHAIN_PARENTS)
    np.testing.assert_allclose(pos[0, 1], [-2.0, 0.0, 0.0], atol=1e-6)


def test_root_translation_offsets_everything():
    """Animating the root translation shifts the entire chain rigidly."""
    rot, trans = _chain(IDENTITY, IDENTITY, IDENTITY)
    trans[0, 0] = [5.0, 0.0, -3.0]

    pos, _ = forward_kinematics(rot, trans, CHAIN_PARENTS)
    expected = np.array([[5.0, 0.0, -3.0],
                         [5.0, 1.0, -3.0],
                         [5.0, 2.0, -3.0]], dtype=np.float32)
    np.testing.assert_allclose(pos[0], expected, atol=1e-6)


def test_multiple_frames_are_independent():
    """Frames must not leak into one another: frame 0 rest, frame 1 rotated."""
    local_rot = np.stack([
        np.stack([IDENTITY, IDENTITY, IDENTITY]),
        np.stack([RZ90,     IDENTITY, IDENTITY]),
    ]).astype(np.float32)
    local_trans = static_offsets_to_translations(CHAIN_OFFSETS, num_frames=2)

    pos, _ = forward_kinematics(local_rot, local_trans, CHAIN_PARENTS)

    assert pos.shape == (2, 3, 3)
    np.testing.assert_allclose(pos[0, 2], [0.0, 2.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pos[1, 2], [-2.0, 0.0, 0.0], atol=1e-6)


def test_output_is_float32():
    """Downstream arrays are float32 throughout; FK must not silently upcast."""
    rot, trans = _chain(RZ90, RX90, IDENTITY)
    pos, world_rot = forward_kinematics(rot, trans, CHAIN_PARENTS)
    assert pos.dtype == np.float32
    assert world_rot.dtype == np.float32


def test_non_topological_parents_raise():
    """A child listed before its parent must raise, not silently produce zeros."""
    bad_parents = np.array([2, 0, -1], dtype=np.int32)
    rot, trans = _chain(IDENTITY, IDENTITY, IDENTITY)

    with pytest.raises(ValueError, match='topologically ordered'):
        forward_kinematics(rot, trans, bad_parents)
