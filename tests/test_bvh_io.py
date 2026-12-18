import numpy as np
import pytest

from omnimo.core._bvh_io import write_bvh
from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.parsers._bvh import read_bvh


def _clip(num_frames: int = 7, fps: float = 30.0) -> MotionClip:
    skeleton = Skeleton.from_hierarchy([
        ('Hips',          None,            np.array([0.0, 0.0, 0.0], dtype=np.float32)),
        ('Spine',         'Hips',          np.array([0.0, 0.10, 0.0], dtype=np.float32)),
        ('LeftShoulder',  'Spine',         np.array([-0.06, 0.08, 0.0], dtype=np.float32)),
        ('LeftUpperArm',  'LeftShoulder',  np.array([-0.12, 0.0, 0.0], dtype=np.float32)),
        ('RightShoulder', 'Spine',         np.array([0.06, 0.08, 0.0], dtype=np.float32)),
        ('RightUpperArm', 'RightShoulder', np.array([0.12, 0.0, 0.0], dtype=np.float32)),
    ])

    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(0)
    poses = Rotation.from_rotvec(
        rng.normal(scale=0.4, size=(num_frames * len(skeleton), 3))
    ).as_matrix().reshape(num_frames, len(skeleton), 3, 3).astype(np.float32)

    translations = static_offsets_to_translations(skeleton.offsets(), num_frames)
    translations[:, 0] = np.stack([
        np.linspace(0.0, 0.5, num_frames),
        np.full(num_frames, 0.9),
        np.linspace(0.0, -0.3, num_frames),
    ], axis=1)

    positions, _ = forward_kinematics(poses, translations, skeleton.parent_indices())

    return MotionClip(
        skeleton=skeleton,
        poses=poses,
        positions=positions,
        fps=fps,
        metadata=MotionMetadata(source_format='test', dataset='test'),
    )


def _read_back(path):
    """Read a written file, without End Sites, indexed by joint name."""
    motion = read_bvh(path, include_end_sites=False)
    return motion, {j.name: j.index for j in motion.skeleton.joint_list}


def test_round_trip_reproduces_world_positions(tmp_path):
    clip = _clip()
    path = write_bvh(clip, tmp_path / 'rt.bvh')

    motion, index_of = _read_back(path)
    positions, _ = forward_kinematics(
        motion.local_rotations,
        motion.local_translations,
        motion.skeleton.parent_indices(),
    )

    mirror = np.diag([-1.0, 1.0, 1.0])
    for joint in clip.skeleton.joint_list:
        got = positions[:, index_of[joint.name]] @ mirror
        np.testing.assert_allclose(got, clip.positions[:, joint.index], atol=1e-4)


def test_round_trip_reproduces_local_rotations(tmp_path):
    clip = _clip()
    path = write_bvh(clip, tmp_path / 'rt.bvh')

    motion, index_of = _read_back(path)
    mirror = np.diag([-1.0, 1.0, 1.0])

    for joint in clip.skeleton.joint_list:
        got = mirror @ motion.local_rotations[:, index_of[joint.name]] @ mirror
        np.testing.assert_allclose(got, clip.poses[:, joint.index], atol=1e-4)


@pytest.mark.parametrize('order', ['ZXY', 'XYZ', 'ZYX', 'YXZ'])
def test_round_trip_holds_for_every_channel_order(tmp_path, order):
    """The Euler angles must be generated to match whatever order is declared."""
    clip = _clip()
    path = write_bvh(clip, tmp_path / f'{order}.bvh', rotation_order=order)

    motion, index_of = _read_back(path)
    assert motion.channels[0].rotation_order == order

    mirror = np.diag([-1.0, 1.0, 1.0])
    hips = clip.skeleton.joint('LeftUpperArm')
    got = mirror @ motion.local_rotations[:, index_of[hips.name]] @ mirror
    np.testing.assert_allclose(got, clip.poses[:, hips.index], atol=1e-4)


def test_export_is_right_handed(tmp_path):
    clip = _clip()
    path = write_bvh(clip, tmp_path / 'handed.bvh')

    motion, index_of = _read_back(path)
    left  = motion.skeleton.joint('LeftUpperArm').offset
    right = motion.skeleton.joint('RightUpperArm').offset

    assert left[0] > 0, 'LeftUpperArm should sit at +X in a right-handed file'
    assert right[0] < 0
    np.testing.assert_allclose(left, -right, atol=1e-6)


def test_mirroring_can_be_disabled(tmp_path):
    """A clip already in a right-handed basis must be writable unchanged."""
    clip = _clip()
    path = write_bvh(clip, tmp_path / 'raw.bvh', mirror_to_bvh_basis=False)

    motion, _ = _read_back(path)
    np.testing.assert_allclose(
        motion.skeleton.joint('LeftUpperArm').offset,
        clip.skeleton.joint('LeftUpperArm').offset,
        atol=1e-6,
    )


def test_unit_scale_scales_translations_but_not_rotations(tmp_path):
    """Centimetre output must move the skeleton, not re-pose it."""
    clip = _clip()
    metres = write_bvh(clip, tmp_path / 'm.bvh')
    centis = write_bvh(clip, tmp_path / 'cm.bvh', unit_scale=100.0)

    m_motion, m_index = _read_back(metres)
    c_motion, c_index = _read_back(centis)

    np.testing.assert_allclose(
        c_motion.skeleton.offsets(), m_motion.skeleton.offsets() * 100.0, atol=1e-3
    )
    np.testing.assert_allclose(
        c_motion.local_rotations, m_motion.local_rotations, atol=1e-6
    )
    assert m_index == c_index


def test_fps_survives_the_round_trip(tmp_path):
    clip = _clip(fps=59.94)
    motion, _ = _read_back(write_bvh(clip, tmp_path / 'fps.bvh'))
    assert motion.fps == pytest.approx(59.94, abs=1e-3)


def test_every_leaf_gets_an_end_site(tmp_path):
    clip = _clip()
    motion = read_bvh(write_bvh(clip, tmp_path / 'ends.bvh'), include_end_sites=True)

    names = set(motion.skeleton.joints)
    for leaf in ('LeftUpperArm', 'RightUpperArm'):
        assert f'{leaf}_EndSite' in names

    end = motion.skeleton.joint('LeftUpperArm_EndSite')
    assert float(np.linalg.norm(end.offset)) > 1e-6


def test_root_only_translation_is_the_default(tmp_path):
    """Standard BVH, and exact for SJS clips whose offsets are static."""
    clip = _clip()
    motion, _ = _read_back(write_bvh(clip, tmp_path / 'root.bvh'))

    animated = [c.name for c in motion.channels if c.position_columns is not None]
    assert animated == ['Hips']


def test_translation_channels_all_recovers_animated_translation(tmp_path):
    clip = _clip()
    clip.positions = clip.positions.copy()
    clip.positions[:, clip.skeleton.joint('LeftUpperArm').index] += np.array(
        [0.0, 0.03, 0.0], dtype=np.float32
    )

    root_only = _read_back(write_bvh(clip, tmp_path / 'a.bvh'))[0]
    every     = _read_back(
        write_bvh(clip, tmp_path / 'b.bvh', translation_channels='all')
    )[0]

    assert [c.name for c in every.channels if c.position_columns is not None] == [
        j.name for j in clip.skeleton.joint_list
    ]

    mirror = np.diag([-1.0, 1.0, 1.0])
    for motion, expected_match in ((every, True), (root_only, False)):
        positions, _ = forward_kinematics(
            motion.local_rotations,
            motion.local_translations,
            motion.skeleton.parent_indices(),
        )
        index = {j.name: j.index for j in motion.skeleton.joint_list}['LeftUpperArm']
        got = positions[:, index] @ mirror
        close = np.allclose(
            got, clip.positions[:, clip.skeleton.joint('LeftUpperArm').index], atol=1e-4
        )
        assert close is expected_match


def test_rejects_a_bad_rotation_order(tmp_path):
    with pytest.raises(ValueError, match='permutation'):
        write_bvh(_clip(), tmp_path / 'bad.bvh', rotation_order='ZZY')
