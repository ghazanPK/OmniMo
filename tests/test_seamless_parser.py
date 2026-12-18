from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.parsers.datasets.seamless import (
    BODY_JOINTS,
    CAMERA_TO_WORLD,
    LEG_JOINTS,
    SPINE_JOINTS,
    TRUNK_CHAIN,
    SeamlessParser,
    participant_key,
    world_frame,
)
from omnimo.parsers.smplx_parser import SMPLX_JOINTS

N_JOINTS = 55
N_BETAS = 4
FILE_ID = 'V00_S9001_I99999991_P9991'


def _fake_smplx_model(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    v_template = rng.normal(scale=0.3, size=(N_JOINTS, 3))
    for joint, height in zip(TRUNK_CHAIN, (0.0, 0.001, 0.2, 0.3, 0.45), strict=True):
        v_template[joint] = (0.0, height, 0.0)
    kintree = np.zeros((2, N_JOINTS), dtype=np.int64)
    kintree[1, :] = np.arange(N_JOINTS)
    path = tmp_path / 'fake_smplx_model.npz'
    np.savez(path, v_template=v_template, shapedirs=np.zeros((N_JOINTS, 3, N_BETAS)),
             J_regressor=np.eye(N_JOINTS), kintree_table=kintree)
    return path


def _about_x(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _about_z(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _about_y(radians: np.ndarray) -> np.ndarray:
    """(N, 3, 3) turns about y."""
    c, s = np.cos(radians), np.sin(radians)
    out = np.zeros((len(radians), 3, 3))
    out[:, 0, 0] = out[:, 2, 2] = c
    out[:, 0, 2], out[:, 2, 0], out[:, 1, 1] = s, -s, 1.0
    return out


def _global_orient(frames: int, world: np.ndarray) -> np.ndarray:
    return np.tile(Rotation.from_matrix(CAMERA_TO_WORLD @ world).as_rotvec(), (frames, 1))


def _arrays(frames: int, seed: int = 1, pitch_deg: float = 0.0) -> dict[str, np.ndarray]:
    """One recording's six arrays: an upright trunk, small random limbs."""
    rng = np.random.default_rng(seed)
    body = rng.normal(scale=0.1, size=(frames, 21, 3))
    for name in SPINE_JOINTS:
        body[:, BODY_JOINTS.index(name)] = 0.0
    return {
        'global_orient':   _global_orient(frames, _about_x(pitch_deg)).astype(np.float32),
        'body_pose':       body.astype(np.float32),
        'left_hand_pose':  rng.normal(scale=0.1, size=(frames, 15, 3)).astype(np.float32),
        'right_hand_pose': rng.normal(scale=0.1, size=(frames, 15, 3)).astype(np.float32),
        'translation':     rng.normal(scale=5.0, size=(frames, 3)),
        'is_valid':        np.ones(frames, dtype=bool),
    }


def _write(root: Path, arrays: dict[str, np.ndarray], file_id: str = FILE_ID) -> Path:
    """Write one recording in the ingested layout; return the path parse_raw takes."""
    smplh = root / 'naturalistic' / 'dev' / 'smplh'
    for feature, array in arrays.items():
        (smplh / feature).mkdir(parents=True, exist_ok=True)
        np.save(smplh / feature / f'{file_id}.npy', array)
    return smplh / file_id


def _parse_raw(tmp_path: Path, arrays: dict[str, np.ndarray]):
    return SeamlessParser(model_path=_fake_smplx_model(tmp_path)).parse_raw(
        _write(tmp_path / 'raw', arrays))


def _local(raw, name: str) -> np.ndarray:
    return raw.local_rotations[:, SMPLX_JOINTS.index(name)].astype(np.float64)


def _identity(frames: int) -> np.ndarray:
    return np.tile(np.eye(3), (frames, 1, 1))


def test_mapping_names_real_sjs_joints(tmp_path):
    dummy = tmp_path / 'unopened.npz'
    dummy.write_bytes(b'')
    SeamlessParser(model_path=dummy)


def test_participant_key_is_vendor_plus_bare_number():
    assert participant_key('V00_S9002_I99999992_P9992A') == 'V00_P9992'
    assert participant_key('V00_S9002_I99999992_P9992') == 'V00_P9992'
    assert participant_key('V01_S9003_I99999993_P9993') == 'V01_P9993'
    assert participant_key('V03_S9003_I99999993_P9993') == 'V03_P9993'


def test_parses_a_synthetic_recording(tmp_path):
    path = _write(tmp_path / 'raw', _arrays(6))
    clip = SeamlessParser(model_path=_fake_smplx_model(tmp_path)).parse(path)

    assert clip.num_joints == 52
    assert clip.fps == 30.0
    assert clip.poses.shape == (6, 52, 3, 3)
    assert clip.metadata.dataset == 'seamless'
    assert clip.metadata.subject_id == 'V00_P9991'


def test_legs_come_out_at_rest(tmp_path):
    raw = _parse_raw(tmp_path, _arrays(6))

    for joint in LEG_JOINTS:
        np.testing.assert_allclose(_local(raw, joint), _identity(6), atol=1e-6)
    arms = _arrays(6)['body_pose'][:, BODY_JOINTS.index('L_Elbow')]
    np.testing.assert_allclose(_local(raw, 'L_Elbow'),
                               Rotation.from_rotvec(arms).as_matrix(), atol=1e-5)
    assert raw.metadata['zeroed_joints'] == list(LEG_JOINTS)


def test_a_pitched_camera_is_levelled_to_y_up(tmp_path):
    """An upright person seen by a camera pitched 15 degrees comes out upright."""
    raw = _parse_raw(tmp_path, _arrays(6, pitch_deg=15.0))

    np.testing.assert_allclose(_local(raw, 'Pelvis'), _identity(6), atol=1e-5)
    assert raw.metadata['levelling_deg'] == pytest.approx(15.0, abs=1e-3)
    assert raw.metadata['camera_roll_deg'] == pytest.approx(0.0, abs=1e-3)


def test_a_pelvis_tilt_the_spine_cancels_is_not_levelled_away(tmp_path):
    arrays = _arrays(6)
    arrays['global_orient'] = _global_orient(6, _about_x(-15.0)).astype(np.float32)
    spine1 = Rotation.from_matrix(_about_x(15.0)).as_rotvec()
    arrays['body_pose'][:, BODY_JOINTS.index('Spine1')] = spine1
    raw = _parse_raw(tmp_path, arrays)

    assert raw.metadata['levelling_deg'] == pytest.approx(0.0, abs=0.5)
    assert raw.metadata['pelvis_tilt_deg']['median'] == pytest.approx(15.0, abs=0.5)
    np.testing.assert_allclose(_local(raw, 'Pelvis'), _identity(6), atol=1e-2)
    np.testing.assert_allclose(_local(raw, 'Spine1'), _identity(6), atol=1e-2)


def test_a_sideways_video_is_stood_up_and_its_roll_recorded(tmp_path):
    arrays = _arrays(6)
    arrays['global_orient'] = _global_orient(6, _about_z(90.0)).astype(np.float32)
    raw = _parse_raw(tmp_path, arrays)

    np.testing.assert_allclose(_local(raw, 'Pelvis'), _identity(6), atol=1e-5)
    assert raw.metadata['levelling_deg'] == pytest.approx(90.0, abs=1e-3)
    assert abs(raw.metadata['camera_roll_deg']) == pytest.approx(90.0, abs=1e-3)


def test_tilt_moves_into_the_spine_without_moving_the_upper_body():
    """heading @ tilt reproduces the levelled root, and heading turns about y alone."""
    rng = np.random.default_rng(3)
    wobble = Rotation.from_rotvec(rng.normal(scale=0.1, size=(40, 3))).as_matrix()
    yaw = _about_y(rng.uniform(-1, 1, 40))
    go = Rotation.from_matrix(CAMERA_TO_WORLD @ yaw @ wobble).as_rotvec()
    up = np.array([0.0, 1.0, 0.0])

    frame = world_frame(go, np.ones(40, dtype=bool), np.tile(up, (40, 1)), up)

    np.testing.assert_allclose(frame.heading[:, :, 1], np.tile(up, (40, 1)), atol=1e-9)
    ours = frame.heading @ frame.tilt
    theirs = CAMERA_TO_WORLD @ Rotation.from_rotvec(go).as_matrix()
    np.testing.assert_allclose(np.swapaxes(ours[:1], -1, -2) @ ours,
                               np.swapaxes(theirs[:1], -1, -2) @ theirs, atol=1e-9)
    assert frame.tilt_deg.max() > 1.0


def test_upper_body_world_rotation_survives_the_split(tmp_path):
    """Spine1's world rotation in the raw rig equals the levelled original's."""
    arrays = _arrays(6)
    rng = np.random.default_rng(5)
    wobble = Rotation.from_rotvec(rng.normal(scale=0.15, size=(6, 3))).as_matrix()
    arrays['global_orient'] = Rotation.from_matrix(CAMERA_TO_WORLD @ wobble).as_rotvec()
    arrays['body_pose'][:, BODY_JOINTS.index('Spine1')] = rng.normal(scale=0.1, size=(6, 3))
    raw = _parse_raw(tmp_path, arrays)

    spine_world = _local(raw, 'Pelvis') @ _local(raw, 'Spine1')
    spine_local = arrays['body_pose'][:, BODY_JOINTS.index('Spine1')]
    original = CAMERA_TO_WORLD @ wobble @ Rotation.from_rotvec(spine_local).as_matrix()
    np.testing.assert_allclose(np.swapaxes(spine_world[:1], -1, -2) @ spine_world,
                               np.swapaxes(original[:1], -1, -2) @ original, atol=1e-5)


def test_what_the_parser_did_reaches_the_clip(tmp_path):
    """The builder records the levelling from the clip, so it must get there."""
    path = _write(tmp_path / 'raw', _arrays(6, pitch_deg=9.0))
    clip = SeamlessParser(model_path=_fake_smplx_model(tmp_path)).parse(path)
    assert clip.metadata.tags['levelling_deg'] == pytest.approx(9.0, abs=1e-3)
    assert clip.metadata.tags['zeroed_joints'] == list(LEG_JOINTS)
    assert set(clip.metadata.tags['pelvis_tilt_deg']) == {'median', 'p95'}
    assert 'camera_roll_deg' in clip.metadata.tags


def test_translation_is_ignored(tmp_path):
    first, second = _arrays(6), _arrays(6)
    second['translation'] = second['translation'] + 100.0
    model = _fake_smplx_model(tmp_path)
    a = SeamlessParser(model_path=model).parse_raw(_write(tmp_path / 'a', first))
    b = SeamlessParser(model_path=model).parse_raw(_write(tmp_path / 'b', second))
    np.testing.assert_array_equal(a.local_translations, b.local_translations)


def test_invalid_frames_do_not_steer_the_levelling(tmp_path):
    arrays = _arrays(8, pitch_deg=12.0)
    arrays['global_orient'][:3] = 0.0
    arrays['is_valid'][:3] = False
    raw = _parse_raw(tmp_path, arrays)
    assert raw.metadata['levelling_deg'] == pytest.approx(12.0, abs=1e-3)


def test_an_empty_recording_is_refused(tmp_path):
    empty = {feature: array[:0] for feature, array in _arrays(4).items()}
    with pytest.raises(ValueError, match='zero frames'):
        _parse_raw(tmp_path, empty)


def test_a_feature_of_the_wrong_length_is_refused(tmp_path):
    arrays = _arrays(6)
    arrays['left_hand_pose'] = arrays['left_hand_pose'][:5]
    with pytest.raises(ValueError, match='left_hand_pose'):
        _parse_raw(tmp_path, arrays)
