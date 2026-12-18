"""
omnimo/viz/visualizer.py

Visualizer — accepts a MotionClip at any pipeline stage.

All methods take a MotionClip directly.  Since every clip carries
its own Skeleton (with parent-child hierarchy), the visualizer
always knows how to draw bones correctly — regardless of whether
the clip is raw parser output, mid-pipeline, or fully processed.

The Skeleton.bones() method returns the (parent, child) pairs.
Bone drawing is simply:
    pos = _to_display(clip.positions[frame])       # (J, 3), Y-up → Z-up
    for parent_j, child_j in clip.skeleton.bones():
        ax.plot(
            [pos[parent_j.index, 0], pos[child_j.index, 0]],
            [pos[parent_j.index, 1], pos[child_j.index, 1]],
            [pos[parent_j.index, 2], pos[child_j.index, 2]],
        )

The reorder is not optional. Motion data here is Y-up and matplotlib's 3D
axes draw Z upward; plotting the raw columns lays a standing figure flat
along the Y axis. Every drawing routine in this module goes through
`_to_display` and labels its axes through `_label_axes`, so there is one
place for the convention and the labels always name the data axis drawn.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from mpl_toolkits.mplot3d.axes3d import Axes3D

    from omnimo.core.clip import MotionClip

# Shared palette. Named rather than repeated as literals so the source and
# SJS panels of a comparison cannot drift apart.
_BONE_COLOR     = '#4A9ECC'   # bones driven by real data
_JOINT_COLOR    = '#E05A2B'   # joints driven by real data
_UNMAPPED_COLOR = '#B9C2C9'   # joints/bones sitting at T-pose, no source


class Visualizer:
    """
    Static utility class.  No instantiation needed.

    All methods accept a MotionClip and use clip.skeleton.bones()
    to determine which joints to connect.

    Example
    -------
    >>> from omnimo.viz import Visualizer as Viz

    >>> # Works at any pipeline stage — same API
    >>> Viz.plot(raw_clip)                       # straight out of parser
    >>> Viz.plot(coord_transformed_clip)         # mid-pipeline
    >>> Viz.compare(clip_before, clip_after)     # before vs after, side by side
    >>> Viz.animate(clip, save='output.gif')     # save animation
    >>> Viz.inspect([clip1, clip2, clip3])        # dataset summary
    """

    # ------------------------------------------------------------------
    # Single frame plot
    # ------------------------------------------------------------------

    @staticmethod
    def plot(
        clip:        MotionClip,
        frame:       int   = 0,
        ax:          plt.Axes | None = None,
        joint_size:  float = 20.0,
        bone_color:  str   = _BONE_COLOR,
        joint_color: str   = _JOINT_COLOR,
        title:       str | None = None,
        show:        bool  = True,
    ) -> plt.Axes:
        """Plot a single frame of a MotionClip as a 3D skeleton.

        The data's Y axis is drawn vertically and the axes are labelled to
        say so (X, Z, Y up); see `_to_display`.

        Parameters
        ----------
        clip        : any MotionClip — raw, mid-pipeline, or processed.
        frame       : frame index to visualize.
        ax          : existing 3D axes to draw on.  Created if None.
        joint_size  : scatter point size for joints.
        bone_color  : color for bone lines.
        joint_color : color for joint scatter points.
        title       : axes title.  Defaults to dataset + frame index.
        show        : call plt.show() when done.

        Returns
        -------
        ax : the matplotlib 3D axes, for further customization.

        Example
        -------
        >>> Visualizer.plot(clip, frame=0)
        >>> Visualizer.plot(clip, frame=100, title='Frame 100 — after normalization')
        """
        import matplotlib.pyplot as plt

        if frame >= clip.num_frames:
            raise ValueError(
                f'Frame {frame} out of range for clip with {clip.num_frames} frames.'
            )

        if ax is None:
            fig = plt.figure(figsize=(6, 8))
            ax  = fig.add_subplot(111, projection='3d')

        _plot_skeleton(
            ax, clip, frame,
            title=title or f'{clip.metadata.dataset or "clip"}  frame {frame}',
            joint_size=joint_size, bone_color=bone_color, joint_color=joint_color,
        )

        if show:
            plt.tight_layout()
            plt.show()

        return ax

    # ------------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------------

    @staticmethod
    def animate(
        clip:   MotionClip,
        speed:  float      = 1.0,
        save:   str | Path | None = None,
        title:  str | None = None,
        show:   bool       = True,
    ) -> FuncAnimation:
        """Animate a full MotionClip sequence.

        Drawn Y-up like `plot`, with one axes box fitted to the whole clip
        rather than refitted per frame — refitting makes the character grow
        and shrink as the arms open and close, which is motion the data does
        not contain.

        Parameters
        ----------
        clip  : the clip to animate.
        speed : playback speed multiplier.  1.0 = real-time.
        save  : if provided, save the animation to this path. ``.gif`` is
            written with Pillow, which matplotlib always has; any other
            suffix (``.mp4``, ``.webm``, ...) needs the ffmpeg binary on the
            PATH, and its absence is reported before anything is rendered.
        title : figure title.
        show  : call plt.show() when done. Pass False when saving from a
            script or a headless session.

        Returns
        -------
        anim : matplotlib FuncAnimation object.

        Example
        -------
        >>> anim = Visualizer.animate(clip)
        >>> anim = Visualizer.animate(clip, save='gesture.gif', speed=0.5, show=False)
        """
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        if speed <= 0:
            raise ValueError(f'speed must be positive, got {speed}.')

        # Resolve the writer before drawing anything: an unavailable one
        # should fail here, not after the whole clip has been rendered.
        writer = None
        if save is not None:
            save = Path(save)
            writer = _movie_writer_for(save)

        fig = plt.figure(figsize=(6, 8))
        ax  = fig.add_subplot(111, projection='3d')
        ax.set_title(title or clip.metadata.dataset or 'MotionClip')
        _label_axes(ax)
        _set_equal_aspect_3d(ax, _to_display(clip.positions.reshape(-1, 3)))

        interval_ms = (1000 / clip.fps) / speed
        bones = clip.skeleton.bones()

        lines  = [
            ax.plot([], [], [], color=_BONE_COLOR, linewidth=2)[0]
            for _ in bones
        ]
        joints = ax.scatter([], [], [], s=20, c=_JOINT_COLOR)

        def _init():
            return lines + [joints]

        def _update(frame: int):
            pos = _to_display(clip.positions[frame])   # (J, 3)

            for line, (parent_j, child_j) in zip(lines, bones):
                pi, ci = parent_j.index, child_j.index
                line.set_data(
                    [pos[pi, 0], pos[ci, 0]],
                    [pos[pi, 1], pos[ci, 1]],
                )
                line.set_3d_properties([pos[pi, 2], pos[ci, 2]])

            joints._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
            return lines + [joints]

        anim = FuncAnimation(
            fig,
            _update,
            frames=clip.num_frames,
            init_func=_init,
            interval=interval_ms,
            blit=False,
        )

        if save is not None:
            save.parent.mkdir(parents=True, exist_ok=True)
            anim.save(str(save), writer=writer, fps=round(clip.fps * speed))

        if show:
            plt.tight_layout()
            plt.show()

        return anim

    # ------------------------------------------------------------------
    # Side-by-side comparison
    # ------------------------------------------------------------------

    @staticmethod
    def compare(
        clip_a:       MotionClip,
        clip_b:       MotionClip,
        frame:        int         = 0,
        label_a:      str         = 'A',
        label_b:      str         = 'B',
        show:         bool        = True,
    ) -> tuple[plt.Axes, plt.Axes]:
        """Plot two clips side by side at the same frame index.

        Useful for comparing:
        - raw clip vs normalized clip
        - before vs after coordinate transform
        - source skeleton vs retargeted SJS skeleton

        Each panel uses its own skeleton. Use matching frames for comparison.

        Example
        -------
        >>> Visualizer.compare(
        ...     raw_clip, normalized_clip,
        ...     label_a='Before normalization',
        ...     label_b='After normalization',
        ... )
        """
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 8))
        ax_a = fig.add_subplot(121, projection='3d')
        ax_b = fig.add_subplot(122, projection='3d')

        Visualizer.plot(clip_a, frame=frame, ax=ax_a, title=label_a, show=False)
        Visualizer.plot(clip_b, frame=frame, ax=ax_b, title=label_b, show=False)

        if show:
            plt.tight_layout()
            plt.show()

        return ax_a, ax_b

    # ------------------------------------------------------------------
    # Source-vs-SJS mapping check
    # ------------------------------------------------------------------

    @staticmethod
    def compare_source_vs_sjs(
        source_clip: MotionClip,
        sjs_clip:    MotionClip,
        frame:       int  = 0,
        normalize:   bool = True,
        save:        str | Path | None = None,
        show:        bool = True,
    ) -> tuple[plt.Axes, plt.Axes]:
        """Draw a dataset's own skeleton beside its SJS-mapped version.

        Compare the source and retargeted poses to identify incorrect joint
        assignments even when both clips have valid rotation matrices.

        Take both clips from a single call to
        ``BaseParser.parse_with_source()``.

        Parameters
        ----------
        source_clip : the dataset's own skeleton, from `parse_with_source`.
        sjs_clip : the retargeted 52-joint clip, from the same call.
        frame : which frame to draw. Frame 0 is often a neutral rest pose that
            hides mapping errors; pick something mid-clip when checking arms.
        normalize : scale each skeleton to unit height and centre it before
            drawing. This helps compare poses across different source units.
            Check physical scale on the unnormalized coordinates.
        save : write the figure to this path instead of only displaying it.
        show : call plt.show() when done.

        Returns
        -------
        (ax_source, ax_sjs)

        Notes
        -----
        In the SJS panel, joints the mapping could not drive are drawn in a
        muted colour. Those sit at T-pose by construction, so seeing where
        they are prevents reading "this dataset has no fingers" as "the
        finger mapping is broken".
        """
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        fig = plt.figure(figsize=(13, 7))
        ax_source = fig.add_subplot(121, projection='3d')
        ax_sjs    = fig.add_subplot(122, projection='3d')

        mapped = set(sjs_clip.metadata.tags.get('mapped_joints', []))

        source_label = (
            f'SOURCE — {source_clip.metadata.dataset or "?"}  '
            f'({len(source_clip.skeleton)} joints, root={source_clip.skeleton.root.name})'
        )
        sjs_label = (
            f'SJS — {len(mapped)}/{len(sjs_clip.skeleton)} joints driven'
        )

        _plot_skeleton(
            ax_source, source_clip, frame,
            title=source_label, normalize=normalize,
        )
        _plot_skeleton(
            ax_sjs, sjs_clip, frame,
            title=sjs_label, normalize=normalize, mapped_joints=mapped,
        )

        source_path = source_clip.metadata.source_path
        filename = Path(source_path).name if source_path else ''
        fig.suptitle(
            f'{filename}   frame {frame}',
            fontsize=12,
        )

        # A legend only earns its space on the panel that has two categories.
        ax_sjs.legend(
            handles=[
                Line2D([], [], color=_JOINT_COLOR, marker='o', linestyle='',
                       label='driven by source'),
                Line2D([], [], color=_UNMAPPED_COLOR, marker='o', linestyle='',
                       label='unmapped (T-pose)'),
            ],
            loc='upper right', fontsize=8, framealpha=0.8,
        )

        plt.tight_layout()

        if save is not None:
            save = Path(save)
            save.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save, dpi=120, bbox_inches='tight')

        if show:
            plt.show()
        else:
            plt.close(fig)

        return ax_source, ax_sjs

    # ------------------------------------------------------------------
    # Dataset inspector
    # ------------------------------------------------------------------

    @staticmethod
    def inspect(
        clips:  list[MotionClip] | Path,
        show:   bool = True,
    ) -> None:
        """Print and plot a summary of a dataset or list of clips.

        Reports:
        - Total clips and total frames
        - FPS distribution
        - Duration distribution (min / mean / max)
        - Joint coverage: how many of the skeleton's joints the source
          drives, from the parser's ``metadata.tags['mapped_joints']``
        - Bone length distribution across subjects (std per bone)

        Bone length variation measures differences in segment length.
        It cannot establish whether the clips are anonymous.

        Parameters
        ----------
        clips : list of MotionClips or a Path to a directory of .omni files.

        Example
        -------
        >>> Visualizer.inspect(clips)
        >>> Visualizer.inspect(Path('clips/'))
        """
        import matplotlib.pyplot as plt

        if isinstance(clips, Path):
            # Runtime import: MotionClip is only imported for type checking at
            # module level, to keep viz importable without pulling in core.
            from omnimo.core.clip import MotionClip

            clips = [MotionClip.load(p) for p in sorted(clips.glob('*.omni'))]

        if not clips:
            print('No clips to inspect.')
            return

        print('\n── OmniMo dataset inspection ──────────────────────────')
        print(f'  Clips         : {len(clips)}')
        print(f'  Total frames  : {sum(c.num_frames for c in clips):,}')
        print(f'  Total duration: {sum(c.duration for c in clips) / 60:.1f} min')

        fpss = [c.fps for c in clips]
        print(f'  FPS           : {set(fpss)}')

        durations = [c.duration for c in clips]
        print(
            f'  Duration      : '
            f'min={min(durations):.1f}s  '
            f'mean={np.mean(durations):.1f}s  '
            f'max={max(durations):.1f}s'
        )

        # Joint coverage — which of the skeleton's joints a source actually
        # drives. Parsers record it in metadata.tags['mapped_joints'] and it
        # survives .omni; the rest sit at T-pose. Reported against the clip's
        # current skeleton, so a JointSelector'd clip counts only what is left.
        # Clips without the tag are said to be unknown rather than guessed at
        # from the data: an undriven joint and a joint that happens to hold
        # still look identical in the arrays.
        joint_names = [j.name for j in clips[0].skeleton.joint_list]
        tagged = [c for c in clips if 'mapped_joints' in c.metadata.tags]
        if not tagged:
            print('  Joint coverage: unknown (no clip carries a mapped_joints tag)')
        else:
            driven_in_all = set(joint_names)
            driven_in_any: set[str] = set()
            for c in tagged:
                mapped = set(c.metadata.tags['mapped_joints']) & set(joint_names)
                driven_in_all &= mapped
                driven_in_any |= mapped
            never = [n for n in joint_names if n not in driven_in_any]
            print(
                f'  Joint coverage: {len(driven_in_all)}/{len(joint_names)} joints '
                f'driven in every clip, {len(driven_in_any)}/{len(joint_names)} in '
                f'at least one ({len(tagged)}/{len(clips)} clips tagged)'
            )
            if never:
                print(f'    never driven: {", ".join(never)}')

        # Bone length std per joint across clips
        if clips[0].metadata.bone_length_normalized:
            print('  Bone lengths  : normalized')
        else:
            print('  Bone length std per joint:')
            skel = clips[0].skeleton
            for parent_j, child_j in skel.bones():
                pi, ci = parent_j.index, child_j.index
                lengths = [
                    float(np.linalg.norm(
                        c.positions[:, ci, :] - c.positions[:, pi, :], axis=-1
                    ).mean())
                    for c in clips
                ]
                print(
                    f'    {child_j.name:<25} '
                    f'mean={np.mean(lengths):.3f}  '
                    f'std={np.std(lengths):.4f}'
                )

        print('────────────────────────────────────────────────────────\n')

        # Duration histogram
        if show:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].hist(durations, bins=20, color='#4A9ECC', edgecolor='white')
            axes[0].set_xlabel('Duration (s)')
            axes[0].set_ylabel('Clips')
            axes[0].set_title('Clip duration distribution')

            axes[1].hist(
                [c.num_frames for c in clips],
                bins=20, color='#E05A2B', edgecolor='white'
            )
            axes[1].set_xlabel('Frames')
            axes[1].set_title('Frame count distribution')

            plt.suptitle(f'Dataset: {clips[0].metadata.dataset or "unknown"}')
            plt.tight_layout()
            plt.show()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# SJS uses Y-up while matplotlib draws Z upward. See the module
# docstring. Static and animated routines alike reorder through `_to_display`
# and label through `_label_axes`, so the convention lives in one place.
_DISPLAY_ORDER = [0, 2, 1]      # data (X, Y, Z) → drawn (X, Z, Y)


def _to_display(pos: np.ndarray) -> np.ndarray:
    """(..., 3) Y-up positions → (..., 3) in matplotlib's Z-up drawing order."""
    return pos[..., _DISPLAY_ORDER]


def _label_axes(ax: Axes3D) -> None:
    """Label a 3D axes for data drawn through `_to_display`."""
    ax.set_xlabel('X')
    ax.set_ylabel('Z')
    ax.set_zlabel('Y (up)')


def _plot_skeleton(
    ax:            Axes3D,
    clip:          MotionClip,
    frame:         int,
    title:         str,
    normalize:     bool = False,
    mapped_joints: set[str] | None = None,
    joint_size:    float = 14.0,
    bone_color:    str = _BONE_COLOR,
    joint_color:   str = _JOINT_COLOR,
) -> None:
    """Draw one frame of one skeleton into an existing 3D axes.

    The single static drawing routine: `plot` (and so `compare`) delegate to
    it, and `compare_source_vs_sjs` uses the two things `plot` does not
    expose — height normalisation, so skeletons in different units can be
    compared at all, and per-joint colouring, so unmapped joints are visibly
    distinct from driven ones.

    Parameters
    ----------
    mapped_joints : names to draw in the normal joint colour. Any joint not
        listed is drawn muted. None means colour everything normally.
    joint_size : marker size when every joint is drawn alike. The
        driven/unmapped rendering keeps its own two sizes so the classes
        stay distinct.
    """
    pos = clip.positions[frame].astype(np.float64).copy()   # (J, 3)

    if normalize:
        # Centre on the skeleton's own bounding box, then divide by its
        # height. Height is used rather than the largest extent because a
        # figure with arms outstretched would otherwise shrink relative to
        # the same figure standing neutrally, which would read as a mapping
        # difference when it is only a pose difference.
        pos -= (pos.min(axis=0) + pos.max(axis=0)) / 2
        height = pos[:, 1].max() - pos[:, 1].min()
        if height > 1e-9:
            pos /= height

    pos = _to_display(pos)

    for parent_j, child_j in clip.skeleton.bones():
        pi, ci = parent_j.index, child_j.index
        # A bone is muted when its child joint is not driven, so an entire
        # undriven chain (a T-posed hand) recedes as a unit.
        driven = mapped_joints is None or child_j.name in mapped_joints
        ax.plot(
            [pos[pi, 0], pos[ci, 0]],
            [pos[pi, 1], pos[ci, 1]],
            [pos[pi, 2], pos[ci, 2]],
            color=bone_color if driven else _UNMAPPED_COLOR,
            linewidth=2.0 if driven else 1.0,
            solid_capstyle='round',
            zorder=3 if driven else 2,
        )

    if mapped_joints is None:
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=joint_size, c=joint_color, zorder=5)
    else:
        is_driven = np.array(
            [j.name in mapped_joints for j in clip.skeleton.joint_list]
        )
        for selected, color, size in (
            (is_driven,  joint_color,     16),
            (~is_driven, _UNMAPPED_COLOR, 10),
        ):
            if selected.any():
                subset = pos[selected]
                ax.scatter(
                    subset[:, 0], subset[:, 1], subset[:, 2],
                    s=size, c=color, zorder=5,
                )

    ax.set_title(title, fontsize=10)
    _label_axes(ax)
    _set_equal_aspect_3d(ax, pos)


def _movie_writer_for(path: Path) -> str:
    """Name the matplotlib writer for an animation file, or raise if it is missing.

    ``.gif`` goes through Pillow, a hard dependency of matplotlib and so
    always present. Everything else — ``.mp4``, ``.webm``, ``.mov`` — needs
    the ffmpeg binary on the PATH, which matplotlib does not install. Left to
    itself, ``Animation.save`` merely *warns* that ffmpeg is unavailable,
    falls back to Pillow, renders every frame, and then fails inside PIL on
    the unknown extension. Checking here turns that into an error before any
    frame is drawn.
    """
    from matplotlib.animation import writers

    if path.suffix.lower() == '.gif':
        return 'pillow'
    if not writers.is_available('ffmpeg'):
        raise RuntimeError(
            f'Saving {path.name} needs ffmpeg, which is not on the PATH '
            f'(matplotlib finds only {writers.list()}). Install ffmpeg, or save '
            f'as .gif, which needs only Pillow.'
        )
    return 'ffmpeg'


def _set_equal_aspect_3d(ax: Axes3D, pos: np.ndarray) -> None:
    """Force equal axis scaling for 3D matplotlib plots."""
    mins = pos.min(axis=0)
    maxs = pos.max(axis=0)
    center = (mins + maxs) / 2
    half_range = max((maxs - mins).max() / 2, 0.1)
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
