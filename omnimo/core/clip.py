"""
omnimo/core/clip.py

MotionClip — the universal motion container.
Every parser produces one.  Every pipeline step consumes and returns one.
The Skeleton inside it carries the joint hierarchy at all times.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    # Import-time-only. `Skeleton` would be a circular import at runtime
    # (skeleton.py is imported by everything), and pandas/torch are optional
    # extras that must not be required just to construct a MotionClip.
    # `from __future__ import annotations` keeps every annotation below a
    # lazy string, so none of these are needed until a type checker asks.
    import pandas as pd
    import torch

    from omnimo.core.skeleton import Skeleton

# ---------------------------------------------------------------------------
# MotionMetadata
# ---------------------------------------------------------------------------

@dataclass
class MotionMetadata:
    """Provenance and processing state for a clip.

    Updated in-place by pipeline transforms so you always know the
    history of a clip without inspecting the array data.
    """
    source_format:          str                   # 'bvh', 'smplx', 'json', 'csv', 'omni'
    source_path:            Path | None = None
    dataset:                str | None  = None    # 'beat', 'trinity', 'kit', ...
    subject_id:             str | None  = None
    sequence_id:            str | None  = None

    # Processing state — updated by pipeline transforms
    coordinate_space:       str         = 'world' # 'world' | 'local' | 'root_relative'
    root_joint:             str | None  = None    # set when coordinate_space='root_relative'
    bone_length_normalized: bool        = False
    reference_skeleton:     str | None  = None    # path to reference YAML if normalized
    rotation_representation: str        = 'rotmat' # 'rotmat'|'quat'|'sixd'|'axis_angle'|'euler'
    fps_original:           float | None = None   # preserved when resampled
    joints_selected:        list[str] | None = None  # set by JointSelector

    # Free-form tags for researcher use
    tags: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# MotionClip
# ---------------------------------------------------------------------------

@dataclass
class MotionClip:
    """
    Universal motion container.  All parsers produce this.  All pipeline
    transforms consume and return this.  All visualizers accept this.

    Array conventions
    -----------------
    poses     : (T, J, 3, 3)  float32  rotation matrices
    positions : (T, J, 3)     float32  world-space joint positions

    T = number of frames
    J = number of joints  (matches len(skeleton))
    Joint j lives at poses[:, j.index, :, :] and positions[:, j.index, :]

    The `skeleton` field carries the joint hierarchy and the index mapping.
    It survives every pipeline transform unchanged (or pruned by JointSelector).
    """

    skeleton:  Skeleton       # defined in core/skeleton.py
    poses:     np.ndarray       # (T, J, 3, 3) float32
    positions: np.ndarray       # (T, J, 3)    float32
    fps:       float
    metadata:  MotionMetadata

    # ------------------------------------------------------------------
    # Basic properties
    # ------------------------------------------------------------------

    @property
    def num_frames(self) -> int:
        return self.poses.shape[0]

    @property
    def num_joints(self) -> int:
        return self.poses.shape[1]

    @property
    def duration(self) -> float:
        """Clip duration in seconds."""
        return self.num_frames / self.fps

    @property
    def source_root(self) -> np.ndarray | None:
        """Pre-retarget metric roots at this clip's timestamps, if retained.

        Stored with metadata so spatial transforms retain the physical-world
        reference independently of canonical coordinates. Legacy clips return
        None; a source trajectory is never reconstructed from canonical data.
        """
        value = self.metadata.tags.get('_source_root')
        if value is None:
            return None
        root = np.asarray(value, dtype=np.float32)
        if root.shape != (self.num_frames, 3) or not np.isfinite(root).all():
            raise ValueError('source_root must contain one finite metric XYZ row per frame')
        return root

    # ------------------------------------------------------------------
    # Slicing  (clip[0:100] returns a new MotionClip, same skeleton)
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int | slice) -> MotionClip:
        """Slice along the time axis. Use .copy() before editing a view.

        Example
        -------
        >>> first_two_seconds = clip[:120]   # 60fps clip → frames 0-119
        """
        if isinstance(idx, int):
            if idx < 0:
                idx += len(self)
            if not 0 <= idx < len(self):
                raise IndexError("Frame index out of range")
            idx = slice(idx, idx + 1)
        tags = self.metadata.tags.copy()
        for key in ('_source_root', '_ref_trajectory', '_native_values'):
            if key in tags:
                tags[key] = np.asarray(tags[key])[idx]
        metadata = replace(self.metadata, tags=tags)
        return MotionClip(
            skeleton=self.skeleton,
            poses=self.poses[idx],
            positions=self.positions[idx],
            fps=self.fps,
            metadata=metadata,
        )

    def __len__(self) -> int:
        return self.num_frames

    def copy(self) -> MotionClip:
        """Return an independent clip for editing, including its rig and metadata."""
        from copy import deepcopy
        return deepcopy(self)

    # ------------------------------------------------------------------
    # Output conversions
    # ------------------------------------------------------------------

    def to_numpy(
        self,
        layout: Literal['TJD', 'T_flat'] = 'TJD',
    ) -> np.ndarray:
        """Export positions as a numpy array.

        Parameters
        ----------
        layout : 'TJD'    → (T, J, 3)   one row per frame, one column per joint
                 'T_flat' → (T, J*3)     flat: [x1,y1,z1, x2,y2,z2, ..., xn,yn,zn]

        The joint order follows skeleton.joint_list (topological, stable).
        Use skeleton.joint('Name').index to find any joint's column.
        """
        if layout == 'TJD':
            return self.positions.copy()
        elif layout == 'T_flat':
            T, J, _ = self.positions.shape
            return self.positions.reshape(T, J * 3)
        else:
            raise ValueError(f'Unknown layout: {layout!r}. Use "TJD" or "T_flat".')

    def to_rotations(
        self,
        representation: Literal['rotmat', 'quat', 'sixd', 'axis_angle'] = 'rotmat',
    ) -> np.ndarray:
        """Export rotation data in the requested representation.

        Returns
        -------
        rotmat     → (T, J, 3, 3)
        quat       → (T, J, 4)     [x, y, z, w]  scipy convention
        sixd       → (T, J, 6)     first two columns of rotation matrix (continuous)
        axis_angle → (T, J, 3)     rotation vector, magnitude = angle in radians
        """
        from omnimo.core._rotation_utils import rotmat_to
        return rotmat_to(self.poses, representation)

    def to_dataframe(
        self,
        joints:   list[str] | None = None,
        channels: Literal['position', 'rotation_euler', 'both'] = 'position',
    ) -> pd.DataFrame:
        """Export as a pandas DataFrame.

        Columns follow PyMO convention:
            JointName_Xposition, JointName_Yposition, JointName_Zposition
            JointName_Xrotation, JointName_Yrotation, JointName_Zrotation

        This preserves full compatibility with existing PyMO-based pipelines.

        Parameters
        ----------
        joints   : subset of joint names. None = all joints in skeleton.
        channels : which data to include in the DataFrame.
        """
        import pandas as pd

        from omnimo.core._rotation_utils import rotmat_to_euler

        joint_list = (
            [self.skeleton.joint(n) for n in joints]
            if joints else self.skeleton.joint_list
        )

        cols: dict[str, np.ndarray] = {}

        if channels in ('position', 'both'):
            for j in joint_list:
                pos = self.positions[:, j.index, :]  # (T, 3)
                cols[f'{j.name}_Xposition'] = pos[:, 0]
                cols[f'{j.name}_Yposition'] = pos[:, 1]
                cols[f'{j.name}_Zposition'] = pos[:, 2]

        if channels in ('rotation_euler', 'both'):
            eulers = rotmat_to_euler(self.poses, order='ZXY')  # (T, J, 3)
            for j in joint_list:
                rot = eulers[:, j.index, :]
                for axis in 'XYZ':
                    cols[f'{j.name}_{axis}rotation'] = rot[:, 'ZXY'.index(axis)]

        index = pd.to_timedelta(
            np.arange(self.num_frames) / self.fps, unit='s'
        )
        return pd.DataFrame(cols, index=index)

    def to_tensor(self, device: str = 'cpu') -> torch.Tensor:
        """Export positions as a PyTorch tensor of shape (T, J, 3).

        Requires torch to be installed.
        """
        import torch
        return torch.from_numpy(self.positions).to(device)

    # ------------------------------------------------------------------
    # .omni serialization
    # ------------------------------------------------------------------

    def save(self, path: str | Path, *, overwrite: bool = False) -> None:
        """Serialize to a .omni file (npz data + json metadata).

        The .omni format stores:
        - poses.npy       (T, J, 3, 3) float32  — lossless rotation matrices
        - positions.npy   (T, J, 3)    float32
        - skeleton.json   joint hierarchy, offsets, indices
        - metadata.json   provenance and processing state

        Provide a fresh destination. For an existing derived file, explicitly
        set overwrite=True to replace it once serialization has succeeded.
        The archive can retain source paths, identifiers and custom tags.
        Inspect metadata and source permissions before sharing an export.
        """
        from omnimo.core._omni_io import save_omni
        save_omni(self, Path(path), overwrite=overwrite)

    @classmethod
    def load(cls, path: str | Path) -> MotionClip:
        """Deserialize a .omni file produced by save()."""
        from omnimo.core._omni_io import load_omni
        return load_omni(Path(path))

    # ------------------------------------------------------------------
    # BVH export
    # ------------------------------------------------------------------

    def to_bvh(self, path: str | Path, **options: Any) -> Path:
        """Write this clip as a BVH file.

        `.omni` round-trips inside OmniMo; BVH is how a clip gets *out* — to
        Blender, MotionBuilder, Maya or Unity, and so to an actual render.

        A BVH loaded with `omnimo.load` keeps its channel declarations, source
        axes, units and End Sites by default. Use native=False to explicitly
        reformat a native file. SJS clips use these defaults:

        - **Handedness.** SJS follows Unity and is left-handed; BVH is
          right-handed. Written unmirrored the file is a perfect mirror image
          — left arm gesturing on the right — and no downstream check can
          detect it, because mirroring preserves every bone length and joint
          angle. Pass ``mirror_to_bvh_basis=False`` only for a clip already in
          a right-handed basis.
        - **Units.** SJS is metres. Blender and Unity are metre-native, so the
          default ``unit_scale=1.0`` imports at scale 1.0 as a correctly
          proportioned character. Pass ``unit_scale=100.0`` for a tool that
          assumes centimetres.

        Other options: ``rotation_order`` (default ``'ZXY'``),
        ``translation_channels`` (``'root'`` or ``'all'``), ``precision``.
        See `omnimo.core._bvh_io.write_bvh`.

        Returns
        -------
        The path written.

        Example
        -------
        >>> clip.to_bvh('out/example.bvh')
        """
        from omnimo.core._bvh_io import write_bvh
        return write_bvh(self, path, **options)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def preview(self, path: str | Path = "preview.html", **options: Any) -> Path:
        """Write a portable, offline HTML preview to a fresh path."""
        from omnimo.viewer import preview
        return preview(self, path, **options)

    def __repr__(self) -> str:
        return (
            f'MotionClip('
            f'frames={self.num_frames}, '
            f'joints={self.num_joints}, '
            f'fps={self.fps}, '
            f'duration={self.duration:.2f}s, '
            f'dataset={self.metadata.dataset!r}'
            f')'
        )
