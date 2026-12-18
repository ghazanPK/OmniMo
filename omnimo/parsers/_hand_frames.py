"""Declared hand geometry: canonical knuckles, source phalanx directions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from omnimo.core.skeleton import Joint, Skeleton
from omnimo.parsers._retarget import _minimal_swing, _offset_chain, calibrate_palm_frames

FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
PARTS = ('Proximal', 'Intermediate', 'Distal')


@dataclass(frozen=True)
class FingerEndpoint:
    """A static source endpoint direction, never an extra observed channel."""

    direction: np.ndarray
    reference: str


def _terminal_direction(joint: Joint) -> FingerEndpoint:
    """Use an actual child/End Site, refusing an absent or ambiguous endpoint."""
    candidates: list[tuple[str, np.ndarray]] = []

    def visit(node: Joint) -> None:
        for child in node.children:
            ray = _offset_chain(child, joint.name).astype(np.float64)
            if np.linalg.norm(ray) > 1e-12:
                candidates.append((child.name, ray))
            else:
                visit(child)

    visit(joint)
    if not candidates:
        raise ValueError(f'{joint.name}: finger direction requires a declared distal endpoint')
    name, direction = candidates[0]
    unit = direction / np.linalg.norm(direction)
    for _, other in candidates[1:]:
        if np.linalg.norm(other / np.linalg.norm(other) - unit) > 1e-6:
            raise ValueError(f'{joint.name}: ambiguous distal endpoint directions')
    return FingerEndpoint(direction, 'source-child:' + name)


def calibrate_hand_directions(
    skeleton: Skeleton,
    source: Skeleton,
    mapping: dict[str, str],
    alignment: np.ndarray,
    hands: frozenset[str],
    basis_mirror: tuple[float, float, float],
    endpoints: dict[str, FingerEndpoint] | None = None,
) -> tuple[np.ndarray, dict[str, dict]]:
    """Fit static palm and each phalanx direction without fitting knuckle shape.

    All corrections are constant rotations from declared source rest geometry.
    Thus the existing world-space transfer retains captured temporal rotations,
    including true axial motion. No median pose or observed twist is estimated.
    SJS leaf directions extend its last rest segment; source leaf directions
    require actual declared children or explicit model endpoint geometry.
    """
    if hands - {'LeftHand', 'RightHand'}:
        raise ValueError('Hand direction policy supports LeftHand and RightHand only')
    endpoints = endpoints or {}
    active: set[str] = set()
    for hand in hands:
        side = hand.removesuffix('Hand')
        available = [side + f + p for f in FINGERS for p in PARTS
                     if side + f + p in mapping]
        if not available:
            continue
        required = [hand, side + 'IndexProximal', side + 'MiddleProximal',
                    side + 'LittleProximal']
        if any(name not in mapping for name in required):
            raise ValueError(f'{hand}: observed finger calibration requires palm landmarks')
        active.add(hand)
    result = calibrate_palm_frames(
        skeleton, source, mapping, alignment, frozenset(active), basis_mirror)
    references: dict[str, dict] = {}
    mirror = np.asarray(basis_mirror, dtype=np.float64)
    for hand in sorted(active):
        side = hand.removesuffix('Hand')
        for finger in FINGERS:
            for part_index, part in enumerate(PARTS):
                name = side + finger + part
                if name not in mapping:
                    continue
                joint = skeleton.joint(name)
                original = source.joint(mapping[name])
                if part_index < 2:
                    child_name = side + finger + PARTS[part_index + 1]
                    if child_name not in mapping:
                        raise ValueError(f'{name}: no mapped outgoing phalanx endpoint')
                    target = _offset_chain(skeleton.joint(child_name), name).astype(np.float64)
                    endpoint = FingerEndpoint(
                        _offset_chain(source.joint(mapping[child_name]), original.name),
                        'mapped-joint:' + mapping[child_name])
                else:
                    target = joint.offset.astype(np.float64)
                    endpoint = endpoints.get(name) or _terminal_direction(original)
                direction = np.asarray(endpoint.direction, dtype=np.float64) * mirror
                if (not np.isfinite(direction).all() or not np.isfinite(target).all()
                        or min(np.linalg.norm(direction), np.linalg.norm(target)) <= 1e-12):
                    raise ValueError(f'{name}: invalid declared finger direction')
                current = result[joint.index].astype(np.float64)
                result[joint.index] = (
                    _minimal_swing(current @ target, direction) @ current).astype(np.float32)
                references[name] = {
                    'source_joint': original.name,
                    'source_endpoint': endpoint.reference,
                    'source_rest_direction_mirrored':
                        (direction / np.linalg.norm(direction)).tolist(),
                    'canonical_leaf_extension': part == 'Distal',
                }
    return result, references
