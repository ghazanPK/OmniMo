"""
omnimo/core/_omni_io.py

.omni file serialization — internal implementation.

File format (a standard .zip containing):
    poses.npy       (T, J, 3, 3)  float32  rotation matrices
    positions.npy   (T, J, 3)     float32  world positions
    skeleton.json   joint hierarchy: names, parents, offsets, indices
    metadata.json   provenance and processing state

The format is intentionally simple — numpy + json, no custom binary format.
Any researcher can read a .omni file without OmniMo installed:
    import numpy as np, json, zipfile
    with zipfile.ZipFile('clip.omni') as z:
        poses     = np.load(z.open('poses.npy'))
        positions = np.load(z.open('positions.npy'))
        meta      = json.loads(z.read('metadata.json'))
"""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # Type-checking only: clip.py imports this module lazily from
    # MotionClip.save/load, so importing it back at runtime would be circular.
    from omnimo.core.clip import MotionClip, MotionMetadata
    from omnimo.core.skeleton import Skeleton


def save_omni(clip: MotionClip, path: Path) -> None:
    """Serialize a MotionClip to a .omni file."""
    path = path.with_suffix('.omni')
    path.parent.mkdir(parents=True, exist_ok=True)

    skeleton_dict = _skeleton_to_dict(clip.skeleton)
    metadata_dict = _metadata_to_dict(clip.metadata, clip.fps)
    metadata_dict['tags'] = {
        k: v for k, v in metadata_dict.get('tags', {}).items() if k != '_source_root'}

    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('poses.npy',     _array_to_bytes(clip.poses))
        zf.writestr('positions.npy', _array_to_bytes(clip.positions))
        if clip.source_root is not None:
            zf.writestr('source_root.npy', _array_to_bytes(clip.source_root))
        zf.writestr('skeleton.json', json.dumps(skeleton_dict, indent=2))
        zf.writestr('metadata.json', json.dumps(metadata_dict, indent=2))


def load_omni(path: Path) -> MotionClip:
    """Deserialize a .omni file to a MotionClip."""
    from omnimo.core.clip import MotionClip

    with zipfile.ZipFile(path, 'r') as zf:
        poses     = np.load(BytesIO(zf.read('poses.npy')))
        positions = np.load(BytesIO(zf.read('positions.npy')))
        skel_dict = json.loads(zf.read('skeleton.json'))
        meta_dict = json.loads(zf.read('metadata.json'))
        source_root = (np.load(BytesIO(zf.read('source_root.npy')))
                       if 'source_root.npy' in zf.namelist() else None)

    skeleton = _dict_to_skeleton(skel_dict)
    fps      = meta_dict.pop('fps')
    metadata = _dict_to_metadata(meta_dict, path)
    if source_root is not None:
        metadata.tags['_source_root'] = source_root

    return MotionClip(
        skeleton=skeleton,
        poses=poses.astype(np.float32),
        positions=positions.astype(np.float32),
        fps=fps,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def _array_to_bytes(arr: np.ndarray) -> bytes:
    buf = BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def _skeleton_to_dict(skeleton: Skeleton) -> dict:
    joints = {}
    for j in skeleton.joint_list:
        joints[j.name] = {
            'index':  j.index,
            'parent': j.parent.name if j.parent else None,
            'offset': j.offset.tolist(),
        }
    return {
        'joints':    joints,
        'root_name': skeleton.root.name,
    }


def _dict_to_skeleton(d: dict) -> Skeleton:
    import numpy as np

    from omnimo.core.skeleton import Joint, Skeleton

    raw    = d['joints']
    joints: dict[str, Joint] = {}

    for name, spec in raw.items():
        joints[name] = Joint(
            name=name,
            index=spec['index'],
            offset=np.array(spec['offset'], dtype=np.float32),
        )

    root = None
    for name, spec in raw.items():
        j = joints[name]
        pname = spec.get('parent')
        if pname is None:
            root = j
        else:
            j.parent = joints[pname]
            joints[pname].children.append(j)

    joint_list = sorted(joints.values(), key=lambda j: j.index)
    if root is None:
        raise ValueError(
            '.omni skeleton declares no parentless joint to serve as root.'
        )

    return Skeleton(
        joints=joints,
        root=root,
        joint_list=joint_list,
        source_file=Path('loaded_from_omni'),
    )


def _metadata_to_dict(meta: MotionMetadata, fps: float) -> dict:
    d = {
        'fps':                      fps,
        'source_format':            meta.source_format,
        'source_path':              str(meta.source_path) if meta.source_path else None,
        'dataset':                  meta.dataset,
        'subject_id':               meta.subject_id,
        'sequence_id':              meta.sequence_id,
        'coordinate_space':         meta.coordinate_space,
        'root_joint':               meta.root_joint,
        'bone_length_normalized':   meta.bone_length_normalized,
        'reference_skeleton':       meta.reference_skeleton,
        'rotation_representation':  meta.rotation_representation,
        'fps_original':             meta.fps_original,
        'joints_selected':          meta.joints_selected,
        'tags':                     {
            k: v for k, v in meta.tags.items()
            if not k.startswith('_')    # skip internal _ keys (numpy arrays etc.)
        },
    }
    return d


def _dict_to_metadata(d: dict, source_path: Path) -> MotionMetadata:
    from omnimo.core.clip import MotionMetadata
    return MotionMetadata(
        source_format=d.get('source_format', 'omni'),
        source_path=source_path,
        dataset=d.get('dataset'),
        subject_id=d.get('subject_id'),
        sequence_id=d.get('sequence_id'),
        coordinate_space=d.get('coordinate_space', 'world'),
        root_joint=d.get('root_joint'),
        bone_length_normalized=d.get('bone_length_normalized', False),
        reference_skeleton=d.get('reference_skeleton'),
        rotation_representation=d.get('rotation_representation', 'rotmat'),
        fps_original=d.get('fps_original'),
        joints_selected=d.get('joints_selected'),
        tags=d.get('tags', {}),
    )
