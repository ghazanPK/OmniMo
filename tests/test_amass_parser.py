from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from omnimo.core.clip import MotionClip
from omnimo.parsers.datasets.amass import _WORLD_UP_FIX, AmassParser

N_JOINTS = 55
N_VERTICES = 8
N_BETAS = 4


@pytest.fixture(autouse=True)
def synthetic_topology_has_no_official_fingertip_landmarks(monkeypatch):
    monkeypatch.setattr(AmassParser, 'FINGER_DIRECTION_HANDS', frozenset())
    monkeypatch.setattr(AmassParser, 'ROOT_RETARGET', False)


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


def _write_take(path: Path, poses: np.ndarray, betas: np.ndarray,
                trans: np.ndarray, fps: float = 120.0,
                gender: str = 'neutral') -> None:
    """One `<name>_stageii.npz`, in AMASS's own flat one-file-one-take shape."""
    np.savez(path, poses=poses, betas=betas, trans=trans,
             mocap_frame_rate=np.float64(fps), gender=gender,
             surface_model_type='smplx')


def _default_take(frames: int, seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        'poses': rng.normal(scale=0.1, size=(frames, N_JOINTS * 3)),
        'betas': rng.normal(size=N_BETAS),
        'trans': rng.normal(scale=0.2, size=(frames, 3)) + np.array([0, 1.0, 0]),
    }


def test_mapping_names_real_sjs_joints(tmp_path):
    dummy_model = tmp_path / 'unopened.npz'
    dummy_model.write_bytes(b'')
    AmassParser(model_path=dummy_model)


def test_parses_a_synthetic_take(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    take_path = tmp_path / 'walk_01_stageii.npz'
    _write_take(take_path, **_default_take(5), fps=120.0)

    clip = AmassParser(model_path=model_path).parse(take_path)

    assert clip.num_joints == 52
    assert clip.fps == 120.0
    assert clip.poses.shape == (5, 52, 3, 3)
    assert clip.metadata.dataset == 'amass'
    assert len(clip.metadata.tags['mapped_joints']) == 51
    assert 'Spine' in clip.metadata.tags['unmapped_joints']


def test_no_file_kind_confusion_at_the_parser_level(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    stagei_path = tmp_path / 'neutral_stagei.npz'
    np.savez(stagei_path, betas=np.zeros(N_BETAS), gender='neutral',
             surface_model_type='smplx')

    with pytest.raises(Exception, match='poses'):
        AmassParser(model_path=model_path).parse(stagei_path)


def test_world_up_fix_is_a_proper_rotation():
    should_be_identity = _WORLD_UP_FIX.T @ _WORLD_UP_FIX
    np.testing.assert_allclose(should_be_identity, np.eye(3), atol=1e-12)
    assert np.linalg.det(_WORLD_UP_FIX) == pytest.approx(1.0)


def test_world_up_fix_transforms_root_translation_and_rotation_only(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    parser = AmassParser(model_path=model_path)

    frames = 3
    poses = np.zeros((frames, N_JOINTS * 3))
    betas = np.array([0.5, -0.3, 0.1, 0.0])
    trans = np.tile(np.array([0.1, 0.2, 5.0]), (frames, 1))
    take_path = tmp_path / 'still_01_stageii.npz'
    _write_take(take_path, poses=poses, betas=betas, trans=trans, fps=60.0)

    raw = parser.parse_raw(take_path)

    rest_pelvis = parser.rest_joints(betas)[0]
    expected_pre_fix = rest_pelvis + trans[0]
    expected_translation = expected_pre_fix @ _WORLD_UP_FIX.T
    expected_rotation = _WORLD_UP_FIX @ np.eye(3)

    for frame in range(frames):
        np.testing.assert_allclose(
            raw.local_translations[frame, 0], expected_translation, atol=1e-5)
        np.testing.assert_allclose(
            raw.local_rotations[frame, 0], expected_rotation, atol=1e-6)

    np.testing.assert_allclose(
        raw.local_rotations[:, 1:], np.tile(np.eye(3), (frames, N_JOINTS - 1, 1, 1)),
        atol=1e-6)


def test_world_up_fix_puts_a_z_dominant_translation_onto_y(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    parser = AmassParser(model_path=model_path)

    frames = 2
    poses = np.zeros((frames, N_JOINTS * 3))
    betas = np.zeros(N_BETAS)
    trans = np.tile(np.array([0.0, 0.0, 3.0]), (frames, 1))
    take_path = tmp_path / 'still_02_stageii.npz'
    _write_take(take_path, poses=poses, betas=betas, trans=trans, fps=60.0)

    clip = parser.parse(take_path)
    root = clip.positions[:, clip.skeleton.root.index]

    assert root[:, 1].mean() == pytest.approx(3.0, abs=0.5)
    assert abs(root[:, 0].mean()) < 0.5
    assert abs(root[:, 2].mean()) < 0.5


def test_omni_roundtrip(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    take_path = tmp_path / 'roundtrip_01_stageii.npz'
    _write_take(take_path, **_default_take(5), fps=120.0)

    clip = AmassParser(model_path=model_path).parse(take_path)
    clip.save(tmp_path / 'sample.omni')
    loaded = MotionClip.load(tmp_path / 'sample.omni')

    assert loaded.num_frames == clip.num_frames
    np.testing.assert_array_equal(loaded.poses, clip.poses)
