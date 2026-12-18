"""Canonical root placement from declared, static source geometry."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np

from omnimo.core.clip import MotionClip


@dataclass(frozen=True)
class RootReference:
    """Metric neutral heights and an explicitly established source floor.

    ``source_floor_y`` is in the same world basis as the source root, not a
    captured minimum. A pelvis-relative source typically declares -height;
    a world-floor source declares zero. Neither is guessed from motion.
    """

    source_height: float
    target_height: float
    source_floor_y: float | None
    reference: str
    origin: str
    scene_world: str | None = None
    person: str | None = None


def retarget_root(clip: MotionClip, reference: RootReference) -> MotionClip:
    """Scale XYZ equally, set declared floor to zero, retain physical roots.

    Bone lengths and rotations remain fixed. Only the translation of the
    entire canonical body changes. The retained source_root uses processed
    timestamps after resampling; it supports a common scene scale downstream.
    """
    values = [reference.source_height, reference.target_height]
    if reference.source_floor_y is not None:
        values.append(reference.source_floor_y)
    elif reference.origin != 'unresolved-ground':
        raise ValueError('An unavailable floor requires an explicit unresolved-ground origin')
    if (not np.isfinite(values).all() or min(values[:2]) <= 0
            or not reference.reference or not reference.origin):
        raise ValueError('Root retargeting requires positive declared heights and a known origin')
    if clip.metadata.coordinate_space != 'world':
        raise ValueError('Root retargeting requires world-space positions')
    if clip.source_root is not None or 'root_retarget_policy' in clip.metadata.tags:
        raise ValueError('Root retargeting cannot be applied twice')
    if clip.metadata.tags.get('floor_offset') is not None:
        raise ValueError('Root retargeting must precede stand_on_floor')
    source = clip.positions[:, clip.skeleton.root.index].copy()
    if not np.isfinite(source).all():
        raise ValueError('Source root contains nonfinite coordinates')
    scale = reference.target_height / reference.source_height
    offset = np.array([0., -scale * reference.source_floor_y
                       if reference.source_floor_y is not None else 0., 0.])
    canonical = (source.astype(np.float64) * scale + offset).astype(np.float32)
    positions = clip.positions + (canonical - source)[:, None, :]
    positions[:, clip.skeleton.root.index] = canonical
    metadata = copy(clip.metadata)
    metadata.tags = dict(clip.metadata.tags)
    metadata.tags['_source_root'] = source
    metadata.tags['root_retarget_policy'] = {
        'method': 'declared-neutral-height-v1',
        'scale': scale, 'offset_metres': offset.tolist(),
        'source_height_metres': reference.source_height,
        'target_height_metres': reference.target_height,
        'source_floor_y_metres': reference.source_floor_y,
        'ground_status': 'unknown' if reference.source_floor_y is None else 'declared',
        'reference': reference.reference, 'origin': reference.origin,
        'scene_world': reference.scene_world, 'person': reference.person,
        'source_root': 'metric source world in SJS basis, at processed timestamps',
    }
    return MotionClip(clip.skeleton, clip.poses, positions, clip.fps, metadata)
