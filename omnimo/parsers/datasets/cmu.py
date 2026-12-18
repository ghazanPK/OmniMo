"""CMU ASF/AMC parser. Supply verified per-trial timing via rate_table."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from omnimo.parsers._retarget import LEG_DIRECTION_JOINTS
from omnimo.parsers.asfamc_parser import AsfAmcParser, AsfSkeleton, _euler_matrix
from omnimo.parsers.base import RawMotion

DIRECT_CLOCK = 'original C3D clock with exact AMC frame-count match'
ALIAS_CLOCK = 'byte-identical AMC alias with verified C3D clock'


class UnknownCMURate(ValueError):
    """A trial has no verified clock; never silently assume 120Hz."""


@lru_cache(maxsize=8)
def _load_rates(path: Path, size: int, mtime_ns: int) -> dict:
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema') != 1 or not isinstance(data.get('takes'), dict):
        raise ValueError(f'{path}: invalid CMU timing table')
    return data


class CMUParser(AsfAmcParser):
    """Parser for the CMU Graphics Lab Motion Capture Database (ASF/AMC)."""

    DATASET_NAME = 'cmu'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'world-floor'
    HAS_HANDS: ClassVar[bool] = False
    FPS: ClassVar[float] = 0.0  # AMC has no clock, CMU mixes60/120Hz.
    BODY_DIRECTION_JOINTS = LEG_DIRECTION_JOINTS  # ASF pivot geometry.
    DECLARED_ARM_FRAMES: ClassVar[bool] = True

    def _declared_arm_axes(self, asf: AsfSkeleton) -> dict[str, tuple[float, float, float]]:
        """Read the actual single-DOF radius axes, never a captured-angle fit."""
        mirror = np.diag(self.SOURCE_BASIS_MIRROR)
        axes = {}
        radii = {'lradius', 'rradius'}
        required = radii | {'lhumerus', 'rhumerus'}
        if not radii <= set(asf.bones) or not required <= set(asf.skeleton.joints):
            raise ValueError('CMU declared arm frames require radius rx under each humerus')
        for side, letter in (('Left', 'l'), ('Right', 'r')):
            name, parent = letter + 'radius', letter + 'humerus'
            bone = asf.bones[name]
            joint = asf.skeleton.joint(name)
            if bone.dof != ('rx',) or joint.parent is None or joint.parent.name != parent:
                raise ValueError(f'{name}: declared arm frames require a radius rx under {parent}')
            # A reflected angular axis is an axial vector, det(M)*M*v.
            declared = _euler_matrix(bone.axis_deg, bone.axis_order) @ np.array([1., 0., 0.])
            axis = np.linalg.det(mirror) * mirror @ declared
            for part in ('UpperArm', 'LowerArm'):
                axes[side + part] = (float(axis[0]), float(axis[1]), float(axis[2]))
        return axes

    def _anatomical_hinge_axes(
        self, raw: RawMotion, source_path: Path,
    ) -> dict[str, tuple[float, float, float]]:
        if not self.DECLARED_ARM_FRAMES:
            return super()._anatomical_hinge_axes(raw, source_path)
        return self._declared_arm_axes(self._asf_for(source_path))

    def __init__(self, *args, fps: float | None = None,
                 rate_table: str | Path | None = None, **kwargs) -> None:
        self.rate_table = Path(rate_table) if rate_table is not None else None
        if fps is not None and (not np.isfinite(fps) or fps <= 0):
            raise ValueError('fps override must be finite and positive')
        self._fps_override = float(fps) if fps is not None else None
        super().__init__(*args, **kwargs)

    def source_timing(self, path: str | Path) -> dict:
        """Independent clock evidence, or an explicit recorded research override."""
        if self._fps_override is not None:
            return {'fps': self._fps_override, 'frames': None,
                    'method': 'explicit research fps override'}
        path = Path(path)
        if self.rate_table is None or not self.rate_table.is_file():
            raise UnknownCMURate(
                'AMC has no clock. Pass rate_table= with a verified local timing table '
                'or fps= for a known rate on an individual recording.'
            )
        stat = self.rate_table.stat()
        data = _load_rates(self.rate_table.resolve(), stat.st_size, stat.st_mtime_ns)
        entry = data['takes'].get(path.stem)
        if entry is None or (isinstance(entry, dict) and entry.get('fps') is None):
            reason = entry.get('reason') if isinstance(entry, dict) else 'unknown trial ID'
            raise UnknownCMURate(f'{path.name}: no verified source clock ({reason}); '
                                 'an explicit fps override is for research use only')
        if not isinstance(entry, dict):
            raise ValueError(f'{self.rate_table}: timing entries must be objects')
        fps, frames = entry.get('fps'), entry.get('frames')
        if (not isinstance(fps, (int, float)) or not np.isfinite(fps) or fps <= 0
                or not isinstance(frames, int) or frames < 1):
            raise ValueError(f'{self.rate_table}: invalid timing entry for {path.stem}')
        if entry.get('method') == ALIAS_CLOCK:
            self._verify_alias_clock(path, entry, data['takes'])
        return deepcopy(entry)

    def _verify_alias_clock(self, path: Path, entry: dict, takes: dict) -> None:
        """An alias clock applies only to the exact audited AMC/ASF pair."""
        proof = entry.get('alias_evidence', {})
        if not isinstance(proof, dict):
            raise ValueError(f'{path}: invalid alias clock evidence')
        refs = proof.get('verified_clocks')
        original = proof.get('original_refusal', {})
        if (not isinstance(refs, dict) or not refs or path.stem in refs
                or not isinstance(original, dict)
                or original.get('fps') is not None
                or not original.get('method', '').startswith('refused:')):
            raise ValueError(f'{path}: invalid alias clock evidence')
        for stem, recorded in refs.items():
            direct = takes.get(stem)
            if (not isinstance(direct, dict) or direct != recorded
                    or direct.get('method') != DIRECT_CLOCK
                    or (direct.get('fps'), direct.get('frames'))
                    != (entry['fps'], entry['frames'])):
                raise ValueError(f'{path}: alias requires unchanged direct C3D clocks')
        for source, key in ((path, 'amc_sha256'),
                            (self.resolve_skeleton_path(path), 'asf_sha256')):
            with source.open('rb') as handle:
                actual = hashlib.file_digest(handle, 'sha256').hexdigest()
            if actual != proof.get(key):
                raise ValueError(f'{path}: alias clock {key} mismatch')

    def source_fps(self, path: Path) -> float:
        return float(self.source_timing(path)['fps'])

    def _cache_dependencies(self, source: Path) -> dict[str, Path]:
        dependencies = super()._cache_dependencies(source)
        if self._fps_override is None:
            self.source_timing(source)  # Validate alias bytes even before a cache hit.
            if self.rate_table is not None:
                dependencies['cmu_rate_table'] = self.rate_table
        return dependencies

    def _cache_options(self) -> dict[str, Any]:
        return {**super()._cache_options(), 'source_fps_override': self._fps_override,
                'declared_arm_frames': self.DECLARED_ARM_FRAMES}

    def parse_raw(self, path: Path) -> RawMotion:
        path = Path(path)
        timing = self.source_timing(path)
        raw = super().parse_raw(path)
        if timing['frames'] is not None and raw.num_frames != timing['frames']:
            raise ValueError(f'{path}: timing evidence has {timing["frames"]} frames, '
                             f'AMC has {raw.num_frames}; no clock inferred')
        raw.metadata['source_timing'] = timing
        return raw

    SJS_MAPPING: ClassVar[dict[str, str]] = {
        'root':       'Hips',

        # ── Spine -- thorax is the branch, matching SJS's UpperChest shape ──
        'lowerback':  'Spine',
        'upperback':  'Chest',
        'thorax':     'UpperChest',
        # upperneck is intentionally absent; see the module docstring.
        'lowerneck':  'Neck',
        'head':       'Head',

        # ── Left arm -- lwrist (forearm twist) intentionally absent ────────
        'lclavicle':  'LeftShoulder',
        'lhumerus':   'LeftUpperArm',
        'lradius':    'LeftLowerArm',
        'lhand':      'LeftHand',

        # ── Right arm ────────────────────────────────────────────────────
        'rclavicle':  'RightShoulder',
        'rhumerus':   'RightUpperArm',
        'rradius':    'RightLowerArm',
        'rhand':      'RightHand',

        # ── Left leg -- lhipjoint (rigid connector) intentionally absent ──
        'lfemur':     'LeftUpperLeg',
        'ltibia':     'LeftLowerLeg',
        'lfoot':      'LeftFoot',
        'ltoes':      'LeftToes',

        # ── Right leg ────────────────────────────────────────────────────
        'rfemur':     'RightUpperLeg',
        'rtibia':     'RightLowerLeg',
        'rfoot':      'RightFoot',
        'rtoes':      'RightToes',
    }
