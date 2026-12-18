from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core._rotation_utils import sixd_to_rotmat
from omnimo.parsers.datasets.finedance import FineDanceParser, sixd_rows_to_rotmat

N_JOINTS = 55
N_VERTICES = 8
N_BETAS = 4


def _fake_smplx_model(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    v_template = rng.normal(scale=0.3, size=(N_VERTICES, 3))
    shapedirs = rng.normal(scale=0.05, size=(N_VERTICES, 3, N_BETAS))
    weights = rng.random((N_JOINTS, N_VERTICES))
    j_regressor = weights / weights.sum(axis=1, keepdims=True)

    kintree = np.zeros((2, N_JOINTS), dtype=np.int64)
    kintree[1, :] = np.arange(N_JOINTS)

    path = tmp_path / 'fake_smplx_model.npz'
    np.savez(path, v_template=v_template, shapedirs=shapedirs,
             J_regressor=j_regressor, kintree_table=kintree)
    return path


def _random_rotations(n: int, seed: int) -> np.ndarray:
    rotvecs = np.random.default_rng(seed).normal(size=(n, 3))
    return Rotation.from_rotvec(rotvecs).as_matrix()


def _rows_6d(matrices: np.ndarray) -> np.ndarray:
    """pytorch3d's matrix_to_rotation_6d: the first two rows, flattened."""
    return matrices[..., :2, :].reshape(*matrices.shape[:-2], 6)


def _write_take(path: Path, rotvecs: np.ndarray, trans: np.ndarray) -> None:
    """One FineDance take from (T, 52, 3) rotation vectors and (T, 3) trans."""
    frames = rotvecs.shape[0]
    matrices = Rotation.from_rotvec(rotvecs.reshape(-1, 3)).as_matrix()
    sixd = _rows_6d(matrices).reshape(frames, 52 * 6)
    np.save(path, np.concatenate([trans, sixd], axis=1).astype(np.float32))


def test_rows_decode_back_to_the_matrix():
    matrices = _random_rotations(20, seed=1)
    np.testing.assert_allclose(sixd_rows_to_rotmat(_rows_6d(matrices)),
                               matrices, atol=1e-10)


def test_omnimo_column_decoder_returns_the_transpose():
    matrices = _random_rotations(20, seed=2)
    np.testing.assert_allclose(sixd_to_rotmat(_rows_6d(matrices)),
                               np.transpose(matrices, (0, 2, 1)), atol=1e-5)


def test_parses_a_synthetic_take(tmp_path):
    model = _fake_smplx_model(tmp_path)
    path = tmp_path / '001.npy'
    rotvecs = np.random.default_rng(3).normal(scale=0.2, size=(4, 52, 3))
    _write_take(path, rotvecs, np.zeros((4, 3)))

    clip = FineDanceParser(model_path=model, align_rest_pose=False).parse(path)

    assert clip.num_frames == 4
    assert clip.num_joints == 52
    assert clip.fps == 30.0
    assert clip.metadata.dataset == 'finedance'


def test_hands_land_after_the_jaw_and_eyes(tmp_path):
    model = _fake_smplx_model(tmp_path)
    path = tmp_path / '002.npy'
    rotvecs = np.zeros((2, 52, 3))
    rotvecs[:, 4] = [0.5, 0.0, 0.0]
    rotvecs[:, 22] = [0.3, 0.0, 0.0]
    rotvecs[:, 51] = [0.0, 0.0, -0.4]
    _write_take(path, rotvecs, np.zeros((2, 3)))

    raw = FineDanceParser(model_path=model).parse_raw(path)
    got = Rotation.from_matrix(
        raw.local_rotations.reshape(-1, 3, 3).astype(np.float64)
    ).as_rotvec().reshape(2, N_JOINTS, 3)

    np.testing.assert_allclose(got[:, 4], rotvecs[:, 4], atol=1e-5)
    np.testing.assert_allclose(got[:, 22:25], 0.0, atol=1e-6)
    np.testing.assert_allclose(got[:, 25], rotvecs[:, 22], atol=1e-5)
    np.testing.assert_allclose(got[:, 54], rotvecs[:, 51], atol=1e-5)


def test_translation_rides_on_the_root(tmp_path):
    model = _fake_smplx_model(tmp_path)
    path = tmp_path / '003.npy'
    trans = np.array([[0.0, 0.0, 0.0], [0.1, -0.2, 0.3]])
    _write_take(path, np.zeros((2, 52, 3)), trans)

    parser = FineDanceParser(model_path=model)
    raw = parser.parse_raw(path)
    pelvis_rest = parser.rest_joints(None)[0]
    np.testing.assert_allclose(raw.local_translations[:, 0],
                               pelvis_rest + trans, atol=1e-6)


def test_rejects_the_wrong_width(tmp_path):
    model = _fake_smplx_model(tmp_path)
    path = tmp_path / 'bad.npy'
    np.save(path, np.zeros((3, 312), dtype=np.float32))
    with pytest.raises(ValueError, match='315'):
        FineDanceParser(model_path=model).parse_raw(path)
