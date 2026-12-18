"""tests/test_clip_and_pipeline.py"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.sjs import SJS_YAML
from omnimo.core.skeleton import Skeleton
from omnimo.pipeline.transforms import (
    PRESETS,
    ROTATION_WIDTH,
    BoneLengthNormalizer,
    CoordinateTransform,
    FpsResampler,
    JointSelector,
    Pipeline,
    RepresentationConverter,
    Windower,
    _slerp_all_joints,
    resampled_length,
)


@pytest.fixture
def skel():
    return Skeleton.from_yaml(SJS_YAML)


def _random_clip(skel, num_frames, fps, seed=42, positions='random'):
    T, J = num_frames, len(skel)
    rng = np.random.default_rng(seed)
    poses = (Rotation.from_quat(rng.standard_normal((T * J, 4)))
             .as_matrix().reshape(T, J, 3, 3).astype(np.float32))

    if positions == 'fk':
        translations = static_offsets_to_translations(skel.offsets(), T)
        translations[:, skel.root.index] = np.linspace(0.0, 1.0, T)[:, None] * [1.0, 0.0, 0.0]
        pos, _ = forward_kinematics(poses, translations, skel.parent_indices())
    else:
        pos = rng.standard_normal((T, J, 3)).astype(np.float32)

    return MotionClip(
        skeleton=skel,
        poses=poses,
        positions=pos,
        fps=fps,
        metadata=MotionMetadata(source_format='synthetic', dataset='test'),
    )


@pytest.fixture
def synthetic_clip(skel):
    """120 frames at 60 fps, random rotations, random positions."""
    return _random_clip(skel, num_frames=120, fps=60.0)


def test_clip_properties(synthetic_clip):
    c = synthetic_clip
    assert c.num_frames == 120
    assert c.num_joints == 52
    assert c.fps == 60.0
    assert abs(c.duration - 2.0) < 1e-6


def test_clip_slice(synthetic_clip):
    sliced = synthetic_clip[10:40]
    assert sliced.num_frames == 30
    assert sliced.skeleton is synthetic_clip.skeleton


def test_clip_to_numpy_TJD(synthetic_clip):
    arr = synthetic_clip.to_numpy(layout='TJD')
    assert arr.shape == (120, 52, 3)


def test_clip_to_numpy_flat(synthetic_clip):
    arr = synthetic_clip.to_numpy(layout='T_flat')
    assert arr.shape == (120, 52 * 3)


def test_clip_to_rotations_sixd(synthetic_clip):
    arr = synthetic_clip.to_rotations('sixd')
    assert arr.shape == (120, 52, 6)
    assert arr.dtype == np.float32


def test_clip_to_rotations_quat(synthetic_clip):
    arr = synthetic_clip.to_rotations('quat')
    assert arr.shape == (120, 52, 4)
    norms = np.linalg.norm(arr, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_clip_to_dataframe(synthetic_clip):
    df = synthetic_clip.to_dataframe(channels='position')
    assert df.shape == (120, 52 * 3)
    assert 'Hips_Xposition' in df.columns
    assert 'LeftHand_Zposition' in df.columns


def test_clip_omni_roundtrip(synthetic_clip, tmp_path):
    p = tmp_path / 'test.omni'
    synthetic_clip.save(p)
    loaded = MotionClip.load(p)
    assert loaded.num_frames == synthetic_clip.num_frames
    assert loaded.fps == synthetic_clip.fps
    np.testing.assert_allclose(loaded.poses, synthetic_clip.poses, atol=1e-6)
    np.testing.assert_allclose(loaded.positions, synthetic_clip.positions, atol=1e-6)
    assert loaded.skeleton.root.name == synthetic_clip.skeleton.root.name


def test_joint_selector_preset(synthetic_clip):
    sel = JointSelector('upper_body')
    clips = sel.transform([synthetic_clip])
    assert len(clips) == 1
    assert clips[0].num_joints == 14
    assert 'Neck' in [j.name for j in clips[0].skeleton.joint_list]


def test_joint_selector_name_list(synthetic_clip):
    names = ['Hips', 'Spine', 'Neck', 'Head']
    sel = JointSelector(names)
    clips = sel.transform([synthetic_clip])
    assert clips[0].num_joints == 4


def test_joint_selector_hierarchy_intact(synthetic_clip):
    sel = JointSelector('upper_body')
    clip = sel.transform([synthetic_clip])[0]
    neck = clip.skeleton.joint('Neck')
    assert neck.parent.name == 'UpperChest'


def test_joint_selector_not_invertible(synthetic_clip):
    sel = JointSelector('upper_body')
    clips = sel.transform([synthetic_clip])
    with pytest.raises(NotImplementedError):
        sel.inverse_transform(clips)


def test_joint_selector_full_body_preset(synthetic_clip):
    clip = JointSelector('full_body').transform([synthetic_clip])[0]
    assert clip.num_joints == 22
    names = [j.name for j in clip.skeleton.joint_list]
    assert 'LeftToes' in names and 'RightHand' in names
    assert not any('Proximal' in n for n in names)


def test_every_yaml_preset_selects_cleanly(synthetic_clip):
    for name, joints in PRESETS.items():
        clip = JointSelector(name).transform([synthetic_clip])[0]
        assert clip.num_joints == len(joints), name


def test_coordinate_transform_root_relative(synthetic_clip):
    ct = CoordinateTransform('root_relative', root_joint='Neck')
    clips = ct.transform([synthetic_clip])
    clip = clips[0]
    neck_idx = clip.skeleton.joint('Neck').index
    np.testing.assert_allclose(clip.positions[:, neck_idx, :], 0.0, atol=1e-6)


def test_coordinate_transform_inverse(synthetic_clip):
    ct = CoordinateTransform('root_relative', root_joint='Neck')
    transformed = ct.transform([synthetic_clip])
    restored = ct.inverse_transform(transformed)
    np.testing.assert_allclose(
        restored[0].positions, synthetic_clip.positions, atol=1e-5
    )


def test_coordinate_transform_requires_root_joint():
    with pytest.raises(ValueError, match='root_joint'):
        CoordinateTransform('root_relative')


def test_bone_length_normalizer_changes_positions(synthetic_clip, skel):
    bn = BoneLengthNormalizer()
    clips = bn.fit_transform([synthetic_clip])
    assert clips[0].metadata.bone_length_normalized is True
    changed = not np.allclose(clips[0].positions, synthetic_clip.positions)
    assert changed


def test_bone_length_normalizer_metadata(synthetic_clip):
    bn = BoneLengthNormalizer()
    clip = bn.fit_transform([synthetic_clip])[0]
    assert clip.metadata.bone_length_normalized is True
    assert clip.metadata.reference_skeleton is not None


def test_fps_resampler(synthetic_clip):
    resampler = FpsResampler(target_fps=30)
    clips = resampler.transform([synthetic_clip])
    clip = clips[0]
    assert clip.fps == 30.0
    assert clip.num_frames == 60
    assert clip.metadata.fps_original == 60.0


def test_fps_resampler_noop(synthetic_clip):
    resampler = FpsResampler(target_fps=60.0)
    clips = resampler.transform([synthetic_clip])
    assert clips[0] is synthetic_clip


def test_integer_downsample_matches_slerp_exactly(synthetic_clip):
    from scipy.spatial.transform import Rotation, Slerp

    clip = synthetic_clip
    fast = FpsResampler(target_fps=30).transform([clip])[0]

    t_old = np.arange(clip.num_frames) / clip.fps
    t_new = np.arange(0, t_old[-1], 1.0 / 30.0)
    assert fast.num_frames == len(t_new)

    for j in range(clip.num_joints):
        expected = Slerp(t_old, Rotation.from_matrix(clip.poses[:, j]))(t_new).as_matrix()
        np.testing.assert_allclose(fast.poses[:, j], expected, atol=1e-6)
        for k in range(3):
            np.testing.assert_allclose(
                fast.positions[:, j, k],
                np.interp(t_new, t_old, clip.positions[:, j, k]),
                atol=1e-6,
            )


def test_non_integer_ratio_still_interpolates(synthetic_clip):
    resampled = FpsResampler(target_fps=25).transform([synthetic_clip])[0]
    assert resampled.fps == 25
    source = synthetic_clip.positions
    matches = sum(
        bool(np.any(np.all(np.isclose(source, frame, atol=1e-6), axis=(1, 2))))
        for frame in resampled.positions[:20]
    )
    assert matches < 20


def test_non_integer_ratio_matches_slerp_exactly(synthetic_clip):
    from scipy.spatial.transform import Rotation, Slerp

    clip = synthetic_clip
    target_fps = 25.0
    resampled = FpsResampler(target_fps=target_fps).transform([clip])[0]

    t_old = np.arange(clip.num_frames) / clip.fps
    T_new = resampled_length(clip.num_frames, clip.fps, target_fps)
    t_new = np.minimum(np.arange(T_new) / target_fps, t_old[-1])
    assert resampled.num_frames == T_new

    for j in range(clip.num_joints):
        expected = Slerp(t_old, Rotation.from_matrix(clip.poses[:, j]))(t_new)
        np.testing.assert_array_equal(
            resampled.poses[:, j], expected.as_matrix().astype(np.float32)
        )


def test_slerp_takes_shortest_path_on_sign_flip(skel):
    from scipy.spatial.transform import Rotation

    identity  = Rotation.identity()
    long_way  = Rotation.from_rotvec(np.array([0.0, 0.0, 2 * np.pi - 0.1]))
    assert np.dot(identity.as_quat(), long_way.as_quat()) < 0, (
        'test setup failed to build a negative-dot-product pair'
    )

    T, J = 5, len(skel)
    poses = np.tile(np.eye(3, dtype=np.float32), (T, J, 1, 1))
    keyframes = [identity, long_way, identity, long_way, identity]
    for t, rot in enumerate(keyframes):
        poses[t, 0] = rot.as_matrix()

    clip = MotionClip(
        skeleton=skel,
        poses=poses,
        positions=np.zeros((T, J, 3), dtype=np.float32),
        fps=2.0,
        metadata=MotionMetadata(source_format='synthetic', dataset='test'),
    )
    resampled = FpsResampler(target_fps=6.0).transform([clip])[0]

    angles = Rotation.from_matrix(resampled.poses[:, 0]).magnitude()
    assert np.all(angles < 0.5), f'took the long way round somewhere: {angles}'


def test_single_frame_clip_at_a_non_integer_ratio(skel):
    clip = _random_clip(skel, num_frames=1, fps=100.0)
    out = FpsResampler(target_fps=30.0).transform([clip])[0]

    assert out.num_frames == 1
    assert out.fps == 30.0
    assert out.metadata.fps_original == 100.0

    np.testing.assert_array_equal(out.poses, clip.poses)
    np.testing.assert_array_equal(out.positions, clip.positions)


@pytest.mark.parametrize('source_fps', [100.0, 200.0, 250.0, 60.0, 120.0, 30.0])
@pytest.mark.parametrize('num_frames', [0, 1, 2, 3, 5, 31])
def test_resampled_length_agrees_with_the_resampler_on_short_clips(
    skel, num_frames, source_fps,
):
    clip = _random_clip(skel, num_frames=31, fps=source_fps)[:num_frames]
    assert clip.num_frames == num_frames

    out = FpsResampler(target_fps=30.0).transform([clip])[0]
    assert out.num_frames == resampled_length(num_frames, source_fps, 30.0)


def test_slerp_helper_rejects_a_single_source_frame(skel):
    clip = _random_clip(skel, num_frames=1, fps=100.0)
    with pytest.raises(ValueError, match='at least two source frames'):
        _slerp_all_joints(clip.poses, np.array([0.0]), np.array([0.0]))


def test_windower(synthetic_clip):
    w = Windower(window_size=30, stride=30)
    windows = w.transform([synthetic_clip])
    assert len(windows) == 4
    for win in windows:
        assert win.num_frames == 30


def test_windower_overlap(synthetic_clip):
    w = Windower(window_size=60, stride=30)
    windows = w.transform([synthetic_clip])
    assert len(windows) == 3


def test_full_pipeline(synthetic_clip):
    pipeline = Pipeline([
        ('select',    JointSelector('upper_body')),
        ('coords',    CoordinateTransform('root_relative', root_joint='Neck')),
        ('bone_norm', BoneLengthNormalizer()),
        ('fps',       FpsResampler(30)),
        ('window',    Windower(30, stride=15)),
        ('repr',      RepresentationConverter('sixd', include_positions=True)),
    ])
    arrays = pipeline.fit_transform([synthetic_clip])
    assert all(a.shape == (30, 14 * 9) for a in arrays)
    assert all(a.dtype == np.float32 for a in arrays)


def test_repr_converter_must_be_last(synthetic_clip):
    """Pipeline must raise a clear error if repr is not the last step."""
    pipeline = Pipeline([
        ('repr',  RepresentationConverter('sixd')),
        ('fps',   FpsResampler(30)),
    ])
    with pytest.raises(TypeError, match='last step'):
        pipeline.fit_transform([synthetic_clip])


def test_readme_quick_start_pipeline(skel):
    clip = _random_clip(skel, num_frames=360, fps=60.0)
    pipeline = Pipeline([
        ('select',    JointSelector('upper_body')),
        ('coords',    CoordinateTransform('root_relative', root_joint='Neck')),
        ('bone_norm', BoneLengthNormalizer()),
        ('fps',       FpsResampler(target_fps=30)),
        ('window',    Windower(window_size=120, stride=60)),
        ('repr',      RepresentationConverter('sixd')),
    ])
    arrays = pipeline.fit_transform([clip])
    assert len(arrays) == 2
    assert all(a.shape == (120, 14 * 9) for a in arrays)
    assert all(a.dtype == np.float32 for a in arrays)


@pytest.mark.parametrize('layout', ['T_flat', 'TJD'])
@pytest.mark.parametrize('rotation', ['rotmat', 'quat', 'sixd', 'axis_angle', 'euler'])
def test_decode_round_trips_every_representation(skel, rotation, layout):
    clip = _random_clip(skel, num_frames=20, fps=30.0)
    conv = RepresentationConverter(rotation, include_positions=True,
                                   include_velocity=True, layout=layout)
    back = conv.decode(conv.transform([clip])[0], clip)

    np.testing.assert_allclose(back.poses, clip.poses, atol=1e-5)
    np.testing.assert_allclose(back.positions, clip.positions, atol=1e-6)
    assert back.skeleton is clip.skeleton
    assert back.fps == clip.fps
    assert back.metadata.coordinate_space == clip.metadata.coordinate_space


@pytest.mark.parametrize('root_given', [True, False])
def test_decode_without_positions_rebuilds_them_by_fk(skel, root_given):
    clip = _random_clip(skel, num_frames=20, fps=30.0, positions='fk')
    conv = RepresentationConverter('sixd', include_positions=False)
    r    = skel.root.index

    root = clip.positions[:, r] if root_given else None
    back = conv.decode(conv.transform([clip])[0], clip, root=root)

    expected = clip.positions if root_given else clip.positions - clip.positions[:, r:r + 1]
    np.testing.assert_allclose(back.positions, expected, atol=1e-5)
    np.testing.assert_allclose(back.poses, clip.poses, atol=1e-5)
    assert back.metadata.coordinate_space == 'world'


def test_decode_takes_any_clip_from_the_same_stage(skel):
    clip    = _random_clip(skel, num_frames=360, fps=60.0)
    windows = Pipeline([
        ('select', JointSelector('upper_body')),
        ('coords', CoordinateTransform('root_relative', root_joint='Neck')),
        ('fps',    FpsResampler(target_fps=30)),
        ('window', Windower(window_size=120, stride=60)),
    ]).fit_transform([clip])
    conv   = RepresentationConverter('sixd')
    arrays = conv.transform(windows)

    template = windows[1][:7]
    back     = conv.decode(arrays[0], template)

    assert back.num_frames == 120 and back.num_joints == 14
    np.testing.assert_allclose(back.poses, windows[0].poses, atol=1e-5)
    np.testing.assert_allclose(back.positions, windows[0].positions, atol=1e-6)
    assert back.metadata.root_joint == 'Neck'


@pytest.mark.parametrize('rotation', ['rotmat', 'quat', 'sixd', 'axis_angle', 'euler'])
def test_decode_projects_network_output_onto_rotations(skel, rotation):
    clip  = _random_clip(skel, num_frames=5, fps=30.0)
    conv  = RepresentationConverter(rotation, include_positions=False)
    noise = np.random.default_rng(0).standard_normal((5, 52 * ROTATION_WIDTH[rotation]))
    if rotation == 'rotmat':
        assert (np.linalg.det(noise.reshape(5, 52, 3, 3)) < 0).any()

    poses = conv.decode(noise.astype(np.float32), clip).poses
    gram  = poses.transpose(0, 1, 3, 2) @ poses
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(3), gram.shape), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(poses), 1.0, atol=1e-5)


def test_decode_rejects_an_array_of_the_wrong_width(skel):
    """The error names the expected shape, the converter and the got shape."""
    clip = _random_clip(skel, num_frames=5, fps=30.0)
    conv = RepresentationConverter('sixd')
    with pytest.raises(ValueError, match=r'\(T, 468\).*got \(5, 312\)'):
        conv.decode(np.zeros((5, 52 * 6), np.float32), clip)


def test_decode_refuses_what_it_cannot_invert(skel):
    clip = _random_clip(skel, num_frames=5, fps=30.0)
    with pytest.raises(ValueError, match='no rotations'):
        RepresentationConverter(None).decode(np.zeros((5, 52 * 3), np.float32), clip)

    conv = RepresentationConverter('sixd')
    with pytest.raises(ValueError, match='root'):
        conv.decode(conv.transform([clip])[0], clip, root=np.zeros((5, 3)))


def test_inverse_transform_points_at_decode(synthetic_clip):
    """The old message named a method that did not exist."""
    conv = RepresentationConverter('sixd')
    with pytest.raises(NotImplementedError, match=r'decode\(array, clip\)'):
        conv.inverse_transform(conv.transform([synthetic_clip]))
