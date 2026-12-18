import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')
matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402

from omnimo.core._kinematics import (  # noqa: E402
    forward_kinematics,
    static_offsets_to_translations,
)
from omnimo.core.clip import MotionClip, MotionMetadata  # noqa: E402
from omnimo.sjs import SJS_YAML  # noqa: E402
from omnimo.core.skeleton import Skeleton  # noqa: E402
from omnimo.viz.visualizer import Visualizer  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    """Every routine here leaves its figure open for the caller; tidy up."""
    yield
    plt.close('all')


@pytest.fixture
def tpose_clip() -> MotionClip:
    skel = Skeleton.from_yaml(SJS_YAML)
    T, J = 4, len(skel)
    poses = np.broadcast_to(np.eye(3, dtype=np.float32), (T, J, 3, 3)).copy()
    translations = static_offsets_to_translations(skel.offsets(), T)
    translations[:, 0, 0] = 0.1 * np.arange(T)
    positions, _ = forward_kinematics(poses, translations, skel.parent_indices())
    return MotionClip(
        skeleton=skel, poses=poses, positions=positions, fps=30.0,
        metadata=MotionMetadata(source_format='synthetic', dataset='tpose'),
    )


def _drawn_points(ax) -> np.ndarray:
    """Every bone endpoint drawn into a 3D axes, (N, 3), in drawing order."""
    return np.concatenate([np.stack(line.get_data_3d(), axis=1) for line in ax.lines])


def _assert_y_up(ax, clip: MotionClip, frame: int) -> None:
    """The drawn vertical axis must be the data's Y axis, head at the top."""
    pos = clip.positions[frame]
    drawn = _drawn_points(ax)
    head = clip.skeleton.joint('Head').index
    toes = clip.skeleton.joint('LeftToes').index
    assert drawn[:, 2].max() == pytest.approx(pos[head, 1], abs=1e-6)
    assert drawn[:, 2].min() == pytest.approx(pos[toes, 1], abs=1e-6)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ('X', 'Z', 'Y (up)')
    np.testing.assert_allclose(
        np.unique(drawn, axis=0), np.unique(pos[:, [0, 2, 1]], axis=0), atol=1e-6,
    )


def test_plot_draws_the_head_at_the_top(tpose_clip):
    ax = Visualizer.plot(tpose_clip, frame=0, show=False)
    _assert_y_up(ax, tpose_clip, 0)


def test_plot_and_mapping_check_hand_matplotlib_the_same_points(tpose_clip):
    ax_plot = Visualizer.plot(tpose_clip, frame=2, show=False)
    _, ax_sjs = Visualizer.compare_source_vs_sjs(
        tpose_clip, tpose_clip, frame=2, normalize=False, show=False,
    )
    np.testing.assert_array_equal(_drawn_points(ax_plot), _drawn_points(ax_sjs))


def test_compare_draws_both_panels_y_up(tpose_clip):
    ax_a, ax_b = Visualizer.compare(tpose_clip, tpose_clip, frame=1, show=False)
    _assert_y_up(ax_a, tpose_clip, 1)
    _assert_y_up(ax_b, tpose_clip, 1)


def test_plot_rejects_a_frame_past_the_end(tpose_clip):
    with pytest.raises(ValueError, match='out of range'):
        Visualizer.plot(tpose_clip, frame=tpose_clip.num_frames, show=False)


def test_animate_writes_a_gif_and_stays_y_up(tpose_clip, tmp_path):
    out = tmp_path / 'clip.gif'
    Visualizer.animate(tpose_clip, save=out, show=False)

    assert out.exists() and out.stat().st_size > 0
    assert out.read_bytes()[:4] == b'GIF8'

    ax = plt.gcf().axes[0]
    _assert_y_up(ax, tpose_clip, tpose_clip.num_frames - 1)


def test_animate_fails_before_rendering_when_ffmpeg_is_missing(
    tpose_clip, tmp_path, monkeypatch,
):
    from matplotlib.animation import writers

    monkeypatch.setattr(writers, 'is_available', lambda name: False)
    out = tmp_path / 'clip.mp4'
    with pytest.raises(RuntimeError, match='ffmpeg'):
        Visualizer.animate(tpose_clip, save=out, show=False)
    assert not out.exists()
    assert plt.get_fignums() == []


def test_animate_rejects_a_nonpositive_speed(tpose_clip):
    with pytest.raises(ValueError, match='speed'):
        Visualizer.animate(tpose_clip, speed=0.0, show=False)


def test_inspect_reports_joint_coverage_from_the_mapped_joints_tag(tpose_clip, capsys):
    a = tpose_clip
    b = MotionClip(
        skeleton=a.skeleton, poses=a.poses, positions=a.positions, fps=a.fps,
        metadata=MotionMetadata(source_format='synthetic', dataset='tpose'),
    )
    a.metadata.tags['mapped_joints'] = ['Hips', 'Spine', 'Head', 'LeftHand']
    b.metadata.tags['mapped_joints'] = ['Hips', 'Spine', 'Head']

    Visualizer.inspect([a, b], show=False)
    out = capsys.readouterr().out
    assert '3/52 joints driven in every clip, 4/52 in at least one (2/2 clips tagged)' in out
    never = out.split('never driven:')[1].splitlines()[0].strip().split(', ')
    assert len(never) == 48
    assert 'RightHand' in never and 'LeftHand' not in never


def test_inspect_says_unknown_without_the_tag(tpose_clip, capsys):
    Visualizer.inspect([tpose_clip], show=False)
    assert 'Joint coverage: unknown' in capsys.readouterr().out
