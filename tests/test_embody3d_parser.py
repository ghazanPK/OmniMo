from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from omnimo.core.clip import MotionClip
from omnimo.parsers.datasets.embody3d import Embody3DParser


@pytest.fixture(autouse=True)
def synthetic_topology_has_no_official_fingertip_landmarks(monkeypatch):
    monkeypatch.setattr(Embody3DParser, 'FINGER_DIRECTION_HANDS', frozenset())
    monkeypatch.setattr(Embody3DParser, 'ROOT_RETARGET', False)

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


def _default_arrays(frames: int, seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    betas = np.tile(rng.normal(size=(1, N_BETAS)), (frames, 1))
    return {
        'smplx_mesh_global_orient': rng.normal(scale=0.1, size=(frames, 3)),
        'smplx_mesh_body_pose':     rng.normal(scale=0.1, size=(frames, 63)),
        'smplx_mesh_left_hand_pose':  rng.normal(scale=0.05, size=(frames, 45)),
        'smplx_mesh_right_hand_pose': rng.normal(scale=0.05, size=(frames, 45)),
        'smplx_mesh_transl':        rng.normal(scale=0.1, size=(frames, 3)),
        'smplx_mesh_betas':         betas,
    }


def _write_person_dir(
    raw_root: Path, capture: str, pid: str, arrays: dict[str, np.ndarray]
) -> Path:
    person_dir = raw_root / capture / pid
    for feature, array in arrays.items():
        feature_dir = person_dir / feature
        feature_dir.mkdir(parents=True, exist_ok=True)
        np.save(feature_dir / f'{capture}.npy', array)
    return person_dir


def test_mapping_names_real_sjs_joints(tmp_path):
    dummy_model = tmp_path / 'unopened.npz'
    dummy_model.write_bytes(b'')
    Embody3DParser(model_path=dummy_model)


def test_parses_a_synthetic_capture(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    capture = 'c--20250101--0000--ABC123--XYZ789--pilot--MotionPrior--TEST_scene--000100-000104'
    pdir = _write_person_dir(tmp_path / 'raw', capture, 'ABC123', _default_arrays(5))

    clip = Embody3DParser(model_path=model_path).parse(pdir)

    assert clip.num_joints == 52
    assert clip.fps == 30.0
    assert clip.poses.shape == (5, 52, 3, 3)
    assert clip.metadata.dataset == 'embody3d'
    assert clip.metadata.subject_id == 'ABC123'
    assert clip.metadata.sequence_id == f'{capture}/ABC123'


def test_capture_name_comes_from_the_parent_directory(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    capture = 'c--20250101--0000--ABC123--pilot--MotionPrior--TEST_scene--000200-000204'
    pdir = _write_person_dir(tmp_path / 'raw', capture, 'ABC123', _default_arrays(5))

    raw = Embody3DParser(model_path=model_path).parse_raw(pdir)
    assert raw.num_frames == 5
    assert raw.metadata['scene_world'] == f'embody3d/{capture}'
    assert raw.metadata['subject_id'] == 'ABC123'


def test_rejects_a_feature_with_the_wrong_width(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    arrays = _default_arrays(5)
    arrays['smplx_mesh_body_pose'] = arrays['smplx_mesh_body_pose'][:, :60]
    capture = 'c--20250101--0000--ABC123--pilot--MotionPrior--TEST_scene--000300-000304'
    pdir = _write_person_dir(tmp_path / 'raw', capture, 'ABC123', arrays)

    with pytest.raises(ValueError, match='smplx_mesh_body_pose'):
        Embody3DParser(model_path=model_path).parse_raw(pdir)


def test_betas_read_from_first_valid_frame_not_frame_zero(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    arrays = _default_arrays(5)
    arrays['smplx_mesh_global_orient'][0] = 0.0
    arrays['smplx_mesh_transl'][0] = 0.0

    bad_beta = np.zeros(N_BETAS)
    good_beta = np.array([1.0, 2.0, 3.0, 4.0])
    arrays['smplx_mesh_betas'][:] = good_beta
    arrays['smplx_mesh_betas'][0] = bad_beta

    capture = 'c--20250101--0000--ABC123--pilot--MotionPrior--TEST_scene--000400-000404'
    pdir = _write_person_dir(tmp_path / 'raw', capture, 'ABC123', arrays)

    raw = Embody3DParser(model_path=model_path).parse_raw(pdir)
    assert raw.metadata['betas'] == pytest.approx(good_beta.tolist())


def test_omni_roundtrip(tmp_path):
    model_path = _fake_smplx_model(tmp_path)
    capture = 'c--20250101--0000--ABC123--pilot--MotionPrior--TEST_scene--000500-000504'
    pdir = _write_person_dir(tmp_path / 'raw', capture, 'ABC123', _default_arrays(5))

    clip = Embody3DParser(model_path=model_path).parse(pdir)
    clip.save(tmp_path / 'sample.omni')
    loaded = MotionClip.load(tmp_path / 'sample.omni')

    assert loaded.num_frames == clip.num_frames
    np.testing.assert_array_equal(loaded.poses, clip.poses)


def test_replaced_body_model_invalidates_model_and_rest_skeleton_caches(tmp_path):
    model = _fake_smplx_model(tmp_path)
    parser = Embody3DParser(model_path=model)
    betas = np.zeros(N_BETAS)
    before = parser.rest_skeleton(betas).offsets().copy()
    with np.load(model) as source:
        arrays = {name: source[name] for name in source.files}
    arrays['v_template'][:, 0] *= 2
    np.savez(model, **arrays)
    after = parser.rest_skeleton(betas).offsets()
    assert not np.allclose(before, after)
    fresh = Embody3DParser(model_path=model).rest_skeleton(betas).offsets()
    np.testing.assert_allclose(after, fresh)
