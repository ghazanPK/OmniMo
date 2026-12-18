"""Neutral leg geometry in the same static frames used by retargeting."""
from __future__ import annotations

import numpy as np

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._retarget import (
    _minimal_swing,
    _offset_chain,
    calibrate_body_directions,
)


def neutral_leg_heights(
    target: Skeleton,
    source: Skeleton,
    mapping: dict[str, str],
    alignment: np.ndarray,
    basis_mirror: tuple[float, float, float],
    unit_scale: float,
    foot_endpoints: dict[str, str] | None = None,
) -> dict:
    """Declared hip-to-lowest-foot heights with the canonical body neutral.

    Source bone-local rigs can declare bent/rotated offset axes. Undoing each
    parent's static alignment places those offsets in target neutral frames;
    merely taking the minimum of the original offsets would measure a crouch
    or a coordinate convention. No motion samples enter this calculation.
    ASF callers must supply the physical direction skeleton, not outgoing
    segment labels. Absent legs and missing foot geometry are explicit holds.
    """
    if not np.isfinite(unit_scale) or unit_scale <= 0:
        raise ValueError('Neutral height requires a positive metric unit scale')
    mirror = np.asarray(basis_mirror, dtype=np.float64)
    endpoints = foot_endpoints or {}
    # Existing conversion policies may intentionally retain a source's bent
    # declared rest frames. Height needs straight neutral leg rays regardless
    # of that rotation-transfer policy, and must not mistake a bent rest pose
    # for a shorter body. This calibration is geometry-only.
    leg_frames = frozenset(side + part for side in ('Left', 'Right')
                           for part in ('UpperLeg', 'LowerLeg')
                           if side + part in mapping)
    alignment = calibrate_body_directions(
        target, source, mapping, alignment, leg_frames, basis_mirror)
    toe_endpoints = {side + 'Foot': mapping.get(side + 'Toes', endpoints.get(side + 'Foot'))
                     for side in ('Left', 'Right')}
    for foot, endpoint in toe_endpoints.items():
        if endpoint is not None and foot in mapping:
            joint = target.joint(foot)
            ray = _offset_chain(source.joint(endpoint), mapping[foot]) * mirror
            target_ray = _offset_chain(target.joint(foot.replace('Foot', 'Toes')), foot)
            if min(np.linalg.norm(ray), np.linalg.norm(target_ray)) <= 1e-12:
                raise ValueError(f'{foot}: degenerate neutral foot geometry')
            current = alignment[joint.index].astype(np.float64)
            alignment[joint.index] = _minimal_swing(current @ target_ray, ray) @ current
    source_points: dict[str, np.ndarray] = {'Hips': np.zeros(3)}
    target_points: dict[str, np.ndarray] = {'Hips': np.zeros(3)}
    if 'Hips' not in mapping:
        raise ValueError('Neutral height requires observed source hips and both legs')
    for side in ('Left', 'Right'):
        parent = 'Hips'
        for part in ('UpperLeg', 'LowerLeg', 'Foot', 'Toes'):
            name = side + part
            if name not in mapping:
                if part != 'Toes' or side + 'Foot' not in endpoints:
                    raise ValueError(f'{name}: neutral height requires declared leg geometry')
                source_node = source.joint(endpoints[side + 'Foot'])
            else:
                source_node = source.joint(mapping[name])
            ray = _offset_chain(source_node, mapping[parent]).astype(np.float64)
            neutral = alignment[target.joint(parent).index].T @ (ray * mirror * unit_scale)
            source_points[name] = source_points[parent] + neutral
            target_points[name] = target_points[parent] + _offset_chain(target.joint(name), parent)
            parent = name
    feet = [side + part for side in ('Left', 'Right') for part in ('Foot', 'Toes')]
    source_height = -min(float(source_points[n][1]) for n in feet)
    target_height = -min(float(target_points[n][1]) for n in feet)
    if (not np.isfinite([source_height, target_height]).all()
            or min(source_height, target_height) <= 0):
        raise ValueError('Declared neutral feet must lie below the hips')
    return {
        'source_height_metres': source_height,
        'target_height_metres': target_height,
        'scale': target_height / source_height,
        'source_neutral_points_metres': {n: v.tolist() for n, v in source_points.items()},
        'target_neutral_points_metres': {n: v.tolist() for n, v in target_points.items()},
        'method': 'declared-offsets-in-calibrated-neutral-frames-v1',
        'source_floor_origin': 'not inferred from neutral geometry',
    }
