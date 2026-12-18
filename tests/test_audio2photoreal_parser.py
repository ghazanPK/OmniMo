from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.parsers.base import forward_kinematics
from omnimo.parsers.datasets.audio2photoreal import Audio2PhotorealParser

NAMES = ['body_world', 'b_root', 'b_spine0', 'b_head']
PARENTS = [-1, 0, 1, 2]
OFFSETS = np.array([[0, 0, 0], [0, 90, 0], [10, 0, 0], [20, 0, 0]], dtype=float)
PRE_ROOT = Rotation.from_euler('z', 90, degrees=True)
N_POSE = 4


def _row(bone: int, channel: int) -> int:
    return bone * 7 + channel


def _write_rig(tmp_path: Path, scale: float = 0.0) -> Path:
    transform = np.zeros((len(NAMES) * 7, N_POSE + 1))
    transform[_row(1, 1), 0] = 10.0
    transform[_row(1, 3), 1] = 1.0
    transform[_row(1, 4), 2] = 1.0
    transform[_row(1, 5), 3] = 1.0
    transform[_row(1, 6), 4] = 1.0
    pre = np.tile([0.0, 0.0, 0.0, 1.0], (len(NAMES), 1))
    pre[1] = PRE_ROOT.as_quat()
    path = tmp_path / 'rig.npz'
    np.savez(path, names=np.array(NAMES), parents=np.array(PARENTS),
             pre_rotation=pre, translation_offset=OFFSETS,
             transform=transform, transform_offsets=np.zeros(len(NAMES) * 7),
             lbs_scale=np.array([scale]), n_pose=np.int64(N_POSE))
    return path


def _write_pose(tmp_path: Path, pose: np.ndarray) -> Path:
    path = tmp_path / 'SUBJ01' / 'scene01_body_pose.npy'
    path.parent.mkdir(exist_ok=True)
    np.save(path, pose.astype(np.float32))
    return path


def _cabody_from_xyz(r: np.ndarray) -> np.ndarray:
    """ca_body/utils/quaternion.py's batchFromXYZ, verbatim, as x y z w."""
    rm = r * np.array([-0.5, 0.5, 0.5])
    rc, rs = np.cos(rm), np.sin(rm)
    return np.stack([
        -rs[:, 0] * rc[:, 1] * rc[:, 2] - rc[:, 0] * rs[:, 1] * rs[:, 2],
        rc[:, 0] * rs[:, 1] * rc[:, 2] - rs[:, 0] * rc[:, 1] * rs[:, 2],
        rc[:, 0] * rc[:, 1] * rs[:, 2] + rs[:, 0] * rs[:, 1] * rc[:, 2],
        rc[:, 0] * rc[:, 1] * rc[:, 2] - rs[:, 0] * rs[:, 1] * rs[:, 2],
    ], axis=1)


def _reference_positions(pose: np.ndarray, scale: float) -> np.ndarray:
    local_rot = [Rotation.identity(), PRE_ROOT * Rotation.from_euler('xyz', pose[1:]),
                 Rotation.identity(), Rotation.identity()]
    local_t = OFFSETS.copy()
    local_t[1, 1] += 10.0 * pose[0]
    local_s = [1.0, 2.0 ** scale, 1.0, 1.0]
    rot, pos, s = [local_rot[0]], [local_t[0]], [local_s[0]]
    for j in range(1, len(NAMES)):
        p = PARENTS[j]
        pos.append(pos[p] + rot[p].apply(local_t[j] * s[p]))
        rot.append(rot[p] * local_rot[j])
        s.append(s[p] * local_s[j])
    return np.array(pos)


def test_euler_convention_is_cabody_batchFromXYZ():
    angles = np.random.default_rng(0).normal(size=(50, 3))
    np.testing.assert_allclose(
        Rotation.from_quat(_cabody_from_xyz(angles)).as_matrix(),
        Rotation.from_euler('xyz', angles).as_matrix(), atol=1e-12)


def test_the_bind_pose_is_the_declared_rest(tmp_path):
    parser = Audio2PhotorealParser(rig_path=_write_rig(tmp_path))
    raw = parser.parse_raw(_write_pose(tmp_path, np.zeros((1, N_POSE))))

    np.testing.assert_allclose(raw.local_rotations[0], np.tile(np.eye(3), (4, 1, 1)),
                               atol=1e-6)
    np.testing.assert_allclose(raw.source_skeleton.offsets(),
                               [[0, 0, 0], [0, 90, 0], [0, 10, 0], [0, 20, 0]],
                               atol=1e-5)


@pytest.mark.parametrize('scale', [0.0, 0.5])
def test_the_bake_moves_nothing(tmp_path, scale):
    pose = np.array([0.7, 0.3, -0.6, 0.9])
    parser = Audio2PhotorealParser(rig_path=_write_rig(tmp_path, scale=scale))
    raw = parser.parse_raw(_write_pose(tmp_path, pose[None]))
    positions, _ = forward_kinematics(raw.local_rotations, raw.local_translations,
                                      raw.source_skeleton.parent_indices())
    np.testing.assert_allclose(positions[0], _reference_positions(pose, scale),
                               atol=1e-4)


def test_rotation_is_the_euler_conjugated_by_bind(tmp_path):
    angles = np.array([[0.3, -0.2, 0.5], [0.0, 0.4, -0.1]])
    pose = np.concatenate([np.zeros((2, 1)), angles], axis=1)
    parser = Audio2PhotorealParser(rig_path=_write_rig(tmp_path))
    raw = parser.parse_raw(_write_pose(tmp_path, pose))

    bind = PRE_ROOT.as_matrix()
    expected = bind @ Rotation.from_euler('xyz', angles).as_matrix() @ bind.T
    np.testing.assert_allclose(raw.local_rotations[:, 1], expected, atol=1e-6)


def test_scale_folds_into_child_offsets(tmp_path):
    parser = Audio2PhotorealParser(rig_path=_write_rig(tmp_path, scale=1.0))
    raw = parser.parse_raw(_write_pose(tmp_path, np.zeros((1, N_POSE))))
    np.testing.assert_allclose(raw.local_translations[0],
                               [[0, 0, 0], [0, 90, 0], [0, 20, 0], [0, 40, 0]],
                               atol=1e-5)


def test_translation_parameter_lands_on_its_joint(tmp_path):
    parser = Audio2PhotorealParser(rig_path=_write_rig(tmp_path))
    raw = parser.parse_raw(_write_pose(tmp_path, np.array([[1.5, 0.0, 0.0, 0.0]])))
    np.testing.assert_allclose(raw.local_translations[0, 1], [0, 105, 0], atol=1e-5)


def test_rejects_the_wrong_width(tmp_path):
    parser = Audio2PhotorealParser(rig_path=_write_rig(tmp_path))
    with pytest.raises(ValueError, match='Momentum model parameters'):
        parser.parse_raw(_write_pose(tmp_path, np.zeros((2, 7))))


def test_parses_to_sjs(tmp_path):
    parser = Audio2PhotorealParser(rig_path=_write_rig(tmp_path))
    parser.DECLARED_ARM_FRAMES = False
    parser.ROOT_RETARGET = False
    clip = parser.parse(_write_pose(tmp_path, np.zeros((3, N_POSE))))
    assert clip.num_frames == 3
    assert clip.num_joints == 52
    assert clip.metadata.dataset == 'audio2photoreal'


def test_replaced_momentum_rig_is_not_hidden_by_process_cache(tmp_path):
    path = _write_rig(tmp_path, scale=0.)
    parser = Audio2PhotorealParser(rig_path=path)
    before = parser.joint_parameters(np.zeros((1, N_POSE)))
    _write_rig(tmp_path, scale=1.)
    after = parser.joint_parameters(np.zeros((1, N_POSE)))
    assert before[0, 1, 6] == 0.
    assert after[0, 1, 6] == 1.
