"""Read processed motion trees with memory-mapped arrays and local annotations.

Each dataset.json describes groups with motion.npz and meta.json. A Take
exposes local frame indices and uses explicit masks for excluded intervals.
Materialize clips only when needed for forward kinematics or export.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
import zipfile
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core._rotation_utils import sixd_to_rotmat
from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.datasets.build import (
    config_hashes,
    datasets_root,
    expand_root,
    resolve_path,
)
from omnimo.datasets.windows import WindowIndex

NeedCutPolicy = Literal['exclude', 'keep']

# The group identity key differs per corpus and the directory name is the id in
# every one of them, so this list only decides what `Group.kind` reports. A tree
# whose groups carry none of these still reads; kind is then None.
GROUP_KINDS = ('speaker', 'participant', 'release', 'performer', 'label')

_REPO_CONFIGS = Path(__file__).resolve().parent / 'recipes'


class ProvenanceWarning(UserWarning):
    """The tree on disk was not built by the library that is reading it."""


# ---------------------------------------------------------------------------
# Memory-mapping a member of an uncompressed .npz
# ---------------------------------------------------------------------------

def _member_data_offset(path: Path, info: zipfile.ZipInfo) -> int:
    """Byte offset of a stored member's payload inside the zip.

    The central directory records where the member's *local* header starts, not
    where its data does, and the local header carries its own name and extra
    fields whose lengths need not match the central ones — writers pad the extra
    field for alignment, numpy's included. So the local header has to be read
    rather than assumed, which is the fiddly part of this whole module.
    """
    with open(path, 'rb') as handle:
        handle.seek(info.header_offset)
        head = handle.read(30)

    if head[:4] != b'PK\x03\x04':
        raise ValueError(
            f'{path}: no local file header at offset {info.header_offset} for '
            f'member {info.filename!r}. The archive is damaged or was rewritten '
            f'by a tool that moved members without updating the directory.'
        )

    name_len  = int.from_bytes(head[26:28], 'little')
    extra_len = int.from_bytes(head[28:30], 'little')
    return info.header_offset + 30 + name_len + extra_len


def mmap_member(path: Path, member: str) -> np.memmap:
    """Map one array of an uncompressed `.npz` without reading it.

    Parameters
    ----------
    path : the `.npz`, written by `np.savez` (**not** `np.savez_compressed`).
    member : array name, with or without the `.npy` suffix.

    Returns
    -------
    A read-only `np.memmap` of the member's shape and dtype. Slicing it returns
    views, so `group.rotations[a:b]` costs nothing until the values are used.

    Raises
    ------
    ValueError
        If the member is compressed, is a pickled object array, or uses a `.npy`
        header version this does not handle. Each names the builder rather than
        the reader, because each is a property of how the file was written.
    """
    member = member if member.endswith('.npy') else f'{member}.npy'

    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)

    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(
            f'{path.name}:{member} is compressed, so it cannot be mapped in '
            f'place. The builder must write with np.savez, not '
            f'np.savez_compressed — uncompressed members are what make random '
            f'access possible.'
        )

    start = _member_data_offset(path, info)
    with open(path, 'rb') as handle:
        handle.seek(start)
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError(
                f'{path.name}:{member} has .npy header version {version}, which '
                f'this reader does not handle. Load it with np.load instead.'
            )
        data_start = handle.tell()

    if dtype.hasobject:
        raise ValueError(
            f'{path.name}:{member} is an object array and would need unpickling, '
            f'which cannot be memory-mapped. A processed tree should hold plain '
            f'numeric arrays only.'
        )

    return np.memmap(
        path, mode='r', dtype=dtype, shape=shape, offset=data_start,
        order='F' if fortran else 'C',
    )


# ---------------------------------------------------------------------------
# Frame-space helpers
# ---------------------------------------------------------------------------

def _shift(spans: list[dict], delta: int) -> list[dict]:
    """Copy annotation dicts with their frame indices moved by `delta`."""
    out = []
    for span in spans:
        moved = dict(span)
        if 'frame_start' in moved:
            moved['frame_start'] = int(moved['frame_start']) + delta
        if 'frame_end' in moved:
            moved['frame_end'] = int(moved['frame_end']) + delta
        out.append(moved)
    return out


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and coalesce overlapping or touching half-open spans."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _complement(spans: list[tuple[int, int]], length: int) -> list[tuple[int, int]]:
    """The maximal runs of `[0, length)` left over once `spans` are removed.

    Empty runs are dropped, so a take entirely covered by cut spans yields an
    empty list rather than a list of zero-length segments.
    """
    kept: list[tuple[int, int]] = []
    cursor = 0
    for start, end in _merge(spans):
        start, end = max(0, start), min(length, end)
        if start > cursor:
            kept.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < length:
        kept.append((cursor, length))
    return kept


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _natural_key(name: str) -> list:
    """Sort '2' before '10' — BEAT's groups are numeric strings."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', name)]


# ---------------------------------------------------------------------------
# Take
# ---------------------------------------------------------------------------

class Take:
    """One record of a corpus — the unit the corpus itself names.

    Every frame index reachable from a Take is **take-local**, matching
    `take.rotations`, so `take.words[0]['frame_start']` indexes `take.clip()`
    directly. The absolute position of the take inside its group is
    `take.frame_start`, and `group.words` is the same annotations already
    shifted there.
    """

    def __init__(self, group: Group, index: int, entry: dict) -> None:
        self.group = group
        self.index = index          # position within group.takes
        self.entry = entry          # the meta.json record, verbatim

    # -- identity ------------------------------------------------------

    @property
    def id(self) -> str:
        """Stable name within the group.

        BEAT and BEAT2 name takes by stem; TWH numbers them within a session
        and needs both parts to be unique; the rest carry a bare take number.
        """
        entry = self.entry
        if entry.get('sequence_id'):
            return str(entry['sequence_id'])
        if entry.get('session') is not None and entry.get('take') is not None:
            return f'{entry["session"]}_{entry["take"]}'
        if entry.get('take') is not None:
            return str(entry['take'])
        if entry.get('capture'):
            return str(entry['capture'])
        source = entry.get('source')
        if isinstance(source, dict) and source.get('file'):
            return f'file:{source["file"]}'
        return f'{self.group.id}#{self.index}'

    @property
    def split(self) -> str | None:
        """The corpus's own train/test assignment, where it ships one."""
        value = self.entry.get('split')
        return None if value is None else str(value)

    @property
    def capture_identity(self) -> dict | None:
        """Verified capture equivalence, or None when no declaration exists.

        This identifies repeated releases for leakage and weighting, not a
        physical person. The dataset pins the sidecar and the sidecar pins the
        exact group metadata; callers receive an independent copy.
        """
        record = self.group._capture_identities.get(self.id)
        if record is None:
            return None
        return {**deepcopy(record),
                'table_sha256': self.group.dataset._capture_identity['table_sha256']}

    # -- geometry ------------------------------------------------------

    @property
    def frame_start(self) -> int:
        """Absolute index of this take's first frame within the group."""
        return int(self.entry['frame_start'])

    @property
    def frame_end(self) -> int:
        return int(self.entry['frame_end'])

    @property
    def num_frames(self) -> int:
        return self.frame_end - self.frame_start

    @property
    def fps(self) -> float:
        return self.group.fps

    @property
    def duration(self) -> float:
        return self.num_frames / self.fps

    @property
    def root_motion(self) -> dict | None:
        """Recorded root observation/origin flags; None means unknown, not observed.

        Return an independent copy so window consumers cannot mutate the
        dataset's supervision declaration. Observation profiles are a separate
        source of corpus/group defaults; this property never guesses them.
        """
        value = self.entry.get('root_motion')
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError(f'{self.id}: root_motion must be an object or null')
        return deepcopy(value)

    @property
    def observation_profile(self) -> dict | None:
        """Copied corpus/group/take declaration; missing means unknown.

        Families and joint overrides merge by named entry. A named entry is
        replaced as a whole, so missing origin never inherits captured status
        accidentally. Other profile fields use the most specific record.
        Optional observation.json declarations override group metadata and
        take metadata at their respective levels without changing array/meta
        fingerprints. Reopen the Dataset after editing a sidecar.
        """
        merged: dict | None = None
        sidecar = self.group._observation
        take_profile = sidecar.get('takes', {}).get(self.id)
        for source in (self.group.dataset.summary, self.group.meta, sidecar, self.entry,
                       {'observation_profile': take_profile}):
            profile = source.get('observation_profile')
            if profile is None:
                continue
            if not isinstance(profile, dict):
                raise ValueError(f'{self.id}: observation_profile must be an object or null')
            if merged is None:
                merged = {}
            for key, value in profile.items():
                if key in ('families', 'joints_override'):
                    if not isinstance(value, dict):
                        raise ValueError(f'{self.id}: observation_profile.{key} must be an object')
                    merged.setdefault(key, {}).update(deepcopy(value))
                else:
                    merged[key] = deepcopy(value)
        return merged

    # -- arrays (views on the group's memory map) ----------------------

    @property
    def rotations(self) -> np.ndarray:
        """(T, J, 6) float32 — 6-D local rotations. A view; nothing is read."""
        return self.group.rotations[self.frame_start:self.frame_end]

    @property
    def root(self) -> np.ndarray:
        """(T, 3) float32 — world-space root trajectory in metres."""
        return self.group.root[self.frame_start:self.frame_end]

    @property
    def source_root(self) -> np.ndarray | None:
        """Pre-retarget physical roots at processed FPS; unavailable for old trees."""
        value = self.group.source_root
        return None if value is None else value[self.frame_start:self.frame_end]

    # -- annotations, take-local ---------------------------------------

    @property
    def words(self) -> list[dict]:
        """Word-level timing where the corpus or ASR provides it, else []."""
        return list(self.entry.get('words') or [])

    @property
    def need_cut(self) -> list[tuple[int, int]]:
        """Spans the corpus flagged for cutting, take-local and half-open."""
        mask = self.entry.get('mask') or {}
        return [(int(a), int(b)) for a, b in (mask.get('need_cut') or [])]

    @property
    def keep_mask(self) -> np.ndarray:
        """(T,) bool — False inside a `need_cut` span."""
        mask = np.ones(self.num_frames, dtype=bool)
        for start, end in self.need_cut:
            mask[max(0, start):max(0, end)] = False
        return mask

    def segments(self, need_cut: NeedCutPolicy | None = None) -> list[tuple[int, int]]:
        """Take-local `[start, end)` runs safe to window over.

        With the default policy the `need_cut` spans are removed and what is
        left is the maximal runs between them; with `'keep'` the whole take is
        returned as one segment. This is the exclusion mechanism: it never
        renumbers a frame, so every annotation index stays valid against it.
        """
        policy = need_cut or self.group.dataset.need_cut
        if policy == 'keep' or not self.need_cut:
            return [(0, self.num_frames)]
        return _complement(self.need_cut, self.num_frames)

    # -- other modalities ----------------------------------------------

    @property
    def audio_relpath(self) -> str | None:
        """Audio path as recorded — relative to the **raw** corpus, not the tree.

        The processed tree does not ship audio and does not record where the raw
        corpus lives, so this is only resolvable with a `raw_root`. Worse, the
        base differs per corpus: BEAT stored it relative to the parent of
        `roots.raw`, TWH relative to `roots.raw` itself. Recording the base at
        build time is the durable fix; until then the caller supplies it.
        """
        audio = (self.entry.get('modalities') or {}).get('audio') or {}
        path = audio.get('path')
        return str(path) if path else None

    @property
    def audio(self) -> Path | None:
        """`raw_root / audio_relpath`, or None if either is unknown.

        Not checked for existence — use `Dataset.check_audio()` to find out
        whether a `raw_root` resolves for this corpus.
        """
        rel = self.audio_relpath
        if rel is None or self.group.dataset.raw_root is None:
            return None
        return self.group.dataset.raw_root / rel

    # -- materialise ---------------------------------------------------

    def clip(self, start: int = 0, stop: int | None = None) -> MotionClip:
        """Rebuild this take, or a slice of it, as a `MotionClip`.

        This is where the work happens: 6-D rotations become matrices and
        forward kinematics runs over the group's rest offsets, exactly as the
        README's hand-rolled recipe does. Everything above is lazy; this is not.

        `start` and `stop` are **take-local**, like every other index reachable
        from a Take, and slicing before FK is exact rather than approximate:
        forward kinematics is independent per frame given rotations and a root,
        so the answer is identical either way. It matters because the cost is
        not — windowing a 18,000-frame BEAT conversation by rebuilding the whole
        take per window is the difference between a usable `__getitem__` and an
        unusable one.
        """
        group = self.group
        stop  = self.num_frames if stop is None else stop
        if not 0 <= start < stop <= self.num_frames:
            raise ValueError(
                f'{self.id}: [{start}, {stop}) is not a slice of a '
                f'{self.num_frames}-frame take.'
            )
        frames = stop - start

        a = self.frame_start + start
        b = self.frame_start + stop
        rot = sixd_to_rotmat(np.asarray(group.rotations[a:b]))     # (W, J, 3, 3)

        translations = static_offsets_to_translations(group.offsets, frames)
        translations[:, group.root_index] = group.root[a:b]        # global trajectory

        positions, _ = forward_kinematics(
            rot.astype(np.float32), translations, group.parents
        )

        return MotionClip(
            skeleton=group.skeleton,
            poses=rot,
            positions=positions,
            fps=group.fps,
            metadata=MotionMetadata(
                source_format=group.meta.get('source_format', 'processed'),
                source_path=group.path / 'motion.npz',
                dataset=group.meta.get('dataset'),
                subject_id=group.id,
                sequence_id=self.id,
                coordinate_space='world',
                tags={
                    'group': group.id,
                    'frame_start': self.frame_start,
                    'frame_end': self.frame_end,
                    'split': self.split,
                    # Take-local bounds of this clip. 0..num_frames for a whole
                    # take; a window records where in the take it came from, so
                    # a prediction can be traced back to a moment in a file.
                    'clip_start': start,
                    'clip_stop': stop,
                    'root_motion': self.root_motion,
                    'observation_profile': self.observation_profile,
                    'capture_identity': self.capture_identity,
                    **({'_source_root': self.group.source_root[a:b],
                        'root_retarget_policy': self.entry.get('root_retarget_policy')}
                       if self.group.source_root is not None else {}),
                },
            ),
        )

    def __len__(self) -> int:
        return self.num_frames

    def __repr__(self) -> str:
        return (f'Take({self.id!r}, group={self.group.id!r}, '
                f'frames={self.num_frames}, {self.duration:.1f}s)')


# ---------------------------------------------------------------------------
# Group
# ---------------------------------------------------------------------------

class Group:
    """One directory of the tree — every take of one speaker, participant,
    release, performer or gesture label, concatenated.

    Frame indices reachable from a Group are **global**: `group.words` indexes
    `group.rotations`. Ask a `Take` for the same annotations take-local.
    """

    def __init__(self, dataset: Dataset, path: Path) -> None:
        self.dataset = dataset
        self.path = path
        self.id = path.name
        meta_contents = (path / 'meta.json').read_bytes()
        self.meta: dict[str, Any] = json.loads(meta_contents.decode('utf-8'))
        observation_path = path / 'observation.json'
        self._observation: dict[str, Any] = (
            json.loads(observation_path.read_text(encoding='utf-8'))
            if observation_path.exists() else {})
        if not isinstance(self._observation, dict):
            raise ValueError(f'{observation_path}: observation sidecar must be an object')
        if self._observation:
            if self._observation.get('schema') != 1:
                raise ValueError(f'{observation_path}: unsupported observation schema')
            if not isinstance(self._observation.get('takes', {}), dict):
                raise ValueError(f'{observation_path}: takes must be keyed by stable take ID')
        self._motion = path / 'motion.npz'
        self._cache: dict[str, Any] = {}
        self.takes: list[Take] = [
            Take(self, i, entry) for i, entry in enumerate(self.meta.get('takes') or [])
        ]
        identity = dataset._capture_identity.get('groups', {}).get(self.id)
        self._capture_identities: dict[str, Any] = {}
        if identity is not None:
            metadata_sha = hashlib.sha256(meta_contents).hexdigest()
            if (not isinstance(identity, dict)
                    or identity.get('metadata_sha256') != metadata_sha):
                raise ValueError(f'{path}: capture identity metadata SHA mismatch')
            records = identity.get('takes')
            ids = [take.id for take in self.takes]
            if not isinstance(records, dict) or len(set(ids)) != len(ids):
                raise ValueError(f'{path}: capture identities require unique stable take IDs')
            if set(records) - set(ids):
                raise ValueError(f'{path}: capture identity names an unknown take')
            for record in records.values():
                if not isinstance(record, dict):
                    raise ValueError(f'{path}: capture identity record must be an object')
                required = ('source_family', 'canonical_capture', 'original_stem',
                            'method', 'evidence_scope')
                if any(not isinstance(record.get(k), str) or not record[k] for k in required):
                    raise ValueError(f'{path}: capture identity is missing required fields')
                stems = record.get('alias_class_stems')
                if (not isinstance(stems, list) or not stems
                        or any(not isinstance(s, str) or not s for s in stems)
                        or len(set(stems)) != len(stems)
                        or record['canonical_capture'] not in stems
                        or record['original_stem'] not in stems
                        or not _is_sha256(record.get('alias_amc_sha256'))):
                    raise ValueError(f'{path}: invalid capture alias class or source SHA')
            self._capture_identities = records
        if self._observation.get('takes'):
            ids = [take.id for take in self.takes]
            if len(set(ids)) != len(ids):
                raise ValueError(f'{observation_path}: ambiguous duplicate take IDs')

    # -- identity ------------------------------------------------------

    @property
    def kind(self) -> str | None:
        """Which kind of thing this group is — 'speaker', 'release', ..."""
        return next((k for k in GROUP_KINDS if k in self.meta), None)

    @property
    def info(self) -> dict:
        """What the corpus records about the group, normalised to a dict.

        SeG stores a bare label string where the others store a dict, so a
        consumer that reads `group.info` gets the same type from all six.
        """
        value = self.meta.get(self.kind) if self.kind else None
        if isinstance(value, dict):
            return value
        return {} if value is None else {'id': value}

    @property
    def fps(self) -> float:
        return float(self.meta['fps'])

    @property
    def joints(self) -> list[str]:
        return list(self.meta['joints'])

    @property
    def num_frames(self) -> int:
        return int(self.meta['total_frames'])

    @property
    def excluded(self) -> list[dict]:
        """Records the build dropped, with the reason. Never silent."""
        return list(self.meta.get('excluded') or [])

    # -- arrays --------------------------------------------------------

    def __getstate__(self) -> dict:
        """Drop the cache before pickling — this is what makes DataLoader work.

        `_cache` holds `np.memmap`s, and a memmap is an ndarray subclass: pickle
        does not refuse it, it *serialises the data*, so sending a Group to a
        worker would copy 500 MB per group per worker rather than fail visibly.
        Spawn-based workers (the default on Windows) pickle the dataset; fork
        does not, which is exactly the kind of difference that works here and
        breaks on the consumer's machine.

        Everything in the cache is lazily rebuildable from the file, so each
        worker simply re-maps on first touch.
        """
        return {**self.__dict__, '_cache': {}}

    def _member(self, name: str, mapped: bool) -> np.ndarray:
        if name not in self._cache:
            if mapped:
                self._cache[name] = mmap_member(self._motion, name)
            else:
                with np.load(self._motion) as archive:
                    self._cache[name] = archive[name]
        return self._cache[name]

    @property
    def rotations(self) -> np.ndarray:
        """(T, J, 6) float32, memory-mapped — the whole group, unread."""
        return self._member('rotations', mapped=True)

    @property
    def root(self) -> np.ndarray:
        """(T, 3) float32, memory-mapped — world root trajectory in metres."""
        return self._member('root', mapped=True)

    @property
    def source_root(self) -> np.ndarray | None:
        """Retained metric source world in SJS basis, or None for legacy arrays."""
        if 'has_source_root' not in self._cache:
            with np.load(self._motion) as archive:
                self._cache['has_source_root'] = 'source_root' in archive.files
        if not self._cache['has_source_root']:
            return None
        value = self._member('source_root', mapped=True)
        if value.shape != (self.num_frames, 3):
            raise ValueError(f'{self.path}: source_root has invalid shape {value.shape}')
        return value

    @property
    def parents(self) -> np.ndarray:
        """(J,) int32 parent indices, root = -1. Small; read eagerly."""
        return self._member('parents', mapped=False)

    @property
    def offsets(self) -> np.ndarray:
        """(J, 3) float32 rest offsets. Small; read eagerly."""
        return self._member('offsets', mapped=False)

    @property
    def shape(self) -> dict[str, np.ndarray] | None:
        """Per-session body shape, from `shape.npz` — `None` if this group has
        none.

        `betas (n_sessions, 300) float32` and `sessions (n_sessions,) str`,
        parallel arrays. Only Embody 3D writes this file so far (see the
        module docstring); every other corpus's groups simply return `None`
        here. Loaded whole rather than mapped — a few KB per group, nowhere
        near motion.npz's scale.
        """
        if 'shape' not in self._cache:
            path = self.path / 'shape.npz'
            if not path.exists():
                self._cache['shape'] = None
            else:
                with np.load(path) as archive:
                    self._cache['shape'] = {
                        'betas': archive['betas'], 'sessions': archive['sessions'],
                    }
        return self._cache['shape']

    @property
    def root_index(self) -> int:
        """Column of the root joint — read from `parents`, not assumed to be 0."""
        if 'root_index' not in self._cache:
            roots = np.flatnonzero(np.asarray(self.parents) < 0)
            if len(roots) != 1:
                raise ValueError(
                    f'{self.path}: skeleton has {len(roots)} roots, expected 1. '
                    f'The parents array in motion.npz is not a single tree.'
                )
            self._cache['root_index'] = int(roots[0])
        return self._cache['root_index']

    @property
    def skeleton(self) -> Skeleton:
        """The SJS hierarchy this group's arrays are indexed by."""
        if 'skeleton' not in self._cache:
            names   = self.joints
            parents = np.asarray(self.parents)
            offsets = np.asarray(self.offsets)
            specs = [
                (name, None if parents[i] < 0 else names[parents[i]], offsets[i])
                for i, name in enumerate(names)
            ]
            self._cache['skeleton'] = Skeleton.from_hierarchy(
                specs, source_file=self.path / 'motion.npz'
            )
        return self._cache['skeleton']

    # -- annotations, global -------------------------------------------

    @property
    def words(self) -> list[dict]:
        """Every take's words, shifted to index `group.rotations`."""
        return [w for take in self.takes
                for w in _shift(take.words, take.frame_start)]

    @property
    def need_cut(self) -> list[tuple[int, int]]:
        """Every take's cut spans, shifted to index `group.rotations`."""
        return [(a + take.frame_start, b + take.frame_start)
                for take in self.takes for a, b in take.need_cut]

    # -- access --------------------------------------------------------

    def take(self, take_id: str) -> Take:
        matches = [take for take in self.takes if take.id == take_id]
        if len(matches) > 1:
            raise ValueError(
                f'Ambiguous take {take_id!r} in group {self.id!r}: '
                f'{len(matches)} records share this ID; upgrade source-qualified identities.')
        if matches:
            return matches[0]
        raise KeyError(
            f'No take {take_id!r} in group {self.id!r}. '
            f'It has {len(self.takes)} takes, e.g. '
            f'{[t.id for t in self.takes[:3]]}.'
        )

    def __iter__(self) -> Iterator[Take]:
        return iter(self.takes)

    def __len__(self) -> int:
        return len(self.takes)

    def __repr__(self) -> str:
        kind = self.kind or 'group'
        return (f'Group({kind}={self.id!r}, takes={len(self.takes)}, '
                f'frames={self.num_frames:,}, {self.num_frames / self.fps / 3600:.2f}h)')


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class Dataset:
    """A processed tree, read back.

    Rows are **takes** — the corpus's own unit. Windowing is a transform, not a
    property of the corpus, so it belongs to `Windower` and not here.

    Iterating yields `Take` objects, which are lazy. `clips()` is the explicit
    generator of `MotionClip`, because forward kinematics over 500 MB of
    rotations is not something an innocent-looking `for` loop should do by
    surprise.
    """

    def __init__(
        self,
        path:     Path,
        *,
        split:    str | None = None,
        groups:   list[str] | None = None,
        need_cut: NeedCutPolicy = 'exclude',
        raw_root: Path | None = None,
        config:   dict | None = None,
        config_path: Path | None = None,
        check_provenance: bool = True,
    ) -> None:
        self.path = path
        self.need_cut = need_cut
        self.raw_root = Path(raw_root) if raw_root else None
        self.config = config
        self.config_path = config_path

        summary_path = path / 'dataset.json'
        if not summary_path.exists():
            raise FileNotFoundError(
                f'{path} is not a processed tree: no dataset.json. A tree holds '
                f'dataset.json plus one directory per group, each with '
                f'motion.npz and meta.json.'
            )
        self.summary: dict[str, Any] = json.loads(
            summary_path.read_text(encoding='utf-8')
        )

        self._capture_identity: dict[str, Any] = {}
        declaration = self.summary.get('capture_identity')
        if declaration is not None:
            if (not isinstance(declaration, dict)
                    or not isinstance(declaration.get('path'), str)
                    or not _is_sha256(declaration.get('sha256'))):
                raise ValueError(f'{path}: invalid capture identity declaration')
            sidecar_path = path / declaration['path']
            if sidecar_path.resolve().parent != path.resolve():
                raise ValueError(f'{path}: capture identity sidecar must be inside the dataset')
            contents = sidecar_path.read_bytes()
            if hashlib.sha256(contents).hexdigest() != declaration['sha256']:
                raise ValueError(f'{sidecar_path}: capture identity sidecar SHA mismatch')
            sidecar = json.loads(contents)
            if (not isinstance(sidecar, dict) or sidecar.get('schema') != 1
                    or not _is_sha256(sidecar.get('table_sha256'))
                    or not isinstance(sidecar.get('groups'), dict)):
                raise ValueError(f'{sidecar_path}: invalid capture identity schema')
            self._capture_identity = sidecar

        self.groups = self._discover(groups)
        if not self.groups:
            # The whole-corpus form of the same question `_discover` answers
            # per group: an empty tree that recorded failures is a build that
            # ran and lost everything, not a path that was never built.
            wholly_failed = self.summary.get('failed_groups') or {}
            raise FileNotFoundError(
                f'{path} holds dataset.json but no readable group directory'
                + (f' matching {groups!r}' if groups else '')
                + '. A group is a directory containing motion.npz and meta.json.'
                + (f' Every one of its {len(wholly_failed)} group(s) failed to '
                   f'build — see failed_groups in dataset.json.'
                   if wholly_failed else '')
            )

        self.split = split
        if split is not None:
            self._apply_split(split)

        if check_provenance:
            self._check_provenance()

    # -- construction --------------------------------------------------

    def _discover(self, wanted: list[str] | None) -> list[Group]:
        keep = {str(g) for g in wanted} if wanted else None
        paths = sorted(
            (p for p in self.path.iterdir()
             if p.is_dir()
             and (p / 'motion.npz').exists()
             and (p / 'meta.json').exists()
             and (keep is None or p.name in keep)),
            key=lambda p: _natural_key(p.name),
        )
        if keep is not None:
            missing = keep - {p.name for p in paths}
            if missing:
                present = sorted(
                    (p.name for p in self.path.iterdir() if p.is_dir()),
                    key=_natural_key,
                )
                # A group whose every take failed is missing for a reason the
                # tree knows, and "no such group" sends the caller looking for
                # a typo instead.
                failed = self.summary.get('failed_groups') or {}
                detail = ''.join(
                    f' {name} is in the corpus but has no group: every one of '
                    f'its takes failed to build '
                    f'({len(failed[name].get("errors") or [])} errors, first: '
                    f'{(failed[name].get("errors") or ["-"])[0]!r}).'
                    for name in sorted(missing & set(failed))
                )
                raise KeyError(
                    f'{self.path}: no such group(s) {sorted(missing)}.'
                    f'{detail} Available: {present}'
                )
        return [Group(self, p) for p in paths]

    def _apply_split(self, split: str) -> None:
        """Apply a declared split. Datasets from different releases may share captures."""
        declared = (self.config or {}).get('splits') or {}
        if isinstance(declared, dict) and declared:
            wanted = {str(g) for g in (declared.get(split) or [])}
            if not wanted:
                raise KeyError(
                    f'{self.name}: config declares splits '
                    f'{sorted(declared)} but not {split!r}.'
                )
            self.groups = [g for g in self.groups if g.id in wanted]
            if not self.groups:
                raise KeyError(
                    f'{self.name}: split {split!r} declares groups {sorted(wanted)}, '
                    f'none of which are in this tree.'
                )
            return

        per_take = any(t.split is not None for g in self.groups for t in g.takes)
        if per_take:
            for group in self.groups:
                group.takes = [t for t in group.takes if t.split == split]
            self.groups = [g for g in self.groups if g.takes]
            if not self.groups:
                values = sorted({t.split for g in self._discover(None)
                                 for t in g.takes if t.split})
                raise KeyError(
                    f'{self.name}: no take is assigned to split {split!r}. '
                    f'The tree uses {values}.'
                )
            return

        raise KeyError(
            f'{self.name}: nothing declares a split. Takes carry no `split` '
            f'field and the config declares no `splits:` block, so `split=` '
            f'cannot mean anything stable. Declare it in configs/{self.name}.yaml '
            f'as `splits: {{train: [group ids], test: [...]}}` — the config is a '
            f'tracked contract, and a split invented at load time is not '
            f'reproducible.'
        )

    def _check_provenance(self) -> None:
        """Warn when build provenance differs from the installed library."""
        from omnimo.provenance import build_stamp

        stamp = self.summary.get('built_by') or {}
        theirs = stamp.get('code_sha256')
        mine   = build_stamp()['code_sha256']

        if theirs is None:
            warnings.warn(
                f'{self.path}: dataset.json carries no built_by.code_sha256, so '
                f'the code that produced it cannot be identified. Rebuild to record provenance.',
                ProvenanceWarning, stacklevel=3,
            )
        elif stamp.get('mixed'):
            warnings.warn(
                f'{self.path}: groups were not all built by the same code '
                f'({stamp.get("code_sha256")}). A resumed build spans a code '
                f'change; rebuild with --force to make the tree uniform.',
                ProvenanceWarning, stacklevel=3,
            )
        elif theirs != mine:
            warnings.warn(
                f'{self.path} was built by different code than is installed:\n'
                f'  tree     code_sha256={theirs} omnimo_version='
                f'{stamp.get("omnimo_version")} commit={stamp.get("git_commit")}\n'
                f'  library  code_sha256={mine}\n'
                f'The arrays may not be what this library would produce today — '
                f'0.2.2-english once named two trees whose rotations differ below '
                f'the wrist. Rebuild, or pass check_provenance=False if the '
                f'difference is known and irrelevant.',
                ProvenanceWarning, stacklevel=3,
            )

        recorded = self.summary.get('config_sha256')
        if self.config_path is not None and recorded:
            # `config_hashes` is the writer's own canonicalisation rather than a
            # second copy of it -- `config_sha256`, which wrote `recorded` in the
            # first place, records one of exactly these.
            if recorded not in config_hashes(self.config_path):
                warnings.warn(
                    f'{self.config_path} has changed since {self.path} was built '
                    f'(recorded {recorded[:12]}). The tree describes the older '
                    f'contract.',
                    ProvenanceWarning, stacklevel=3,
                )

    # -- identity ------------------------------------------------------

    @property
    def name(self) -> str:
        return str(self.summary.get('dataset', self.path.name))

    @property
    def version(self) -> str | None:
        value = self.summary.get('version')
        return None if value is None else str(value)

    @property
    def built_by(self) -> dict:
        return dict(self.summary.get('built_by') or {})

    @property
    def failed_groups(self) -> dict[str, dict]:
        """Return failures recorded for groups without readable output."""
        return dict(self.summary.get('failed_groups') or {})

    @property
    def takes(self) -> list[Take]:
        return [take for group in self.groups for take in group.takes]

    @property
    def num_frames(self) -> int:
        return sum(take.num_frames for take in self.takes)

    @property
    def hours(self) -> float:
        return sum(take.duration for take in self.takes) / 3600

    # -- access --------------------------------------------------------

    def group(self, group_id: str) -> Group:
        for group in self.groups:
            if group.id == str(group_id):
                return group
        raise KeyError(
            f'No group {group_id!r} in {self.name}. '
            f'It has {len(self.groups)}: {[g.id for g in self.groups[:8]]}...'
        )

    def clips(self) -> Iterator[MotionClip]:
        """Yield one materialized MotionClip per take."""
        for take in self.takes:
            yield take.clip()

    def segment_clips(self) -> Iterator[MotionClip]:
        """One `MotionClip` per kept segment, rather than per take.

        The safe input to the eager path. `Windower` slices a clip from end to
        end and knows nothing about `need_cut`, so windowing take clips walks
        straight through spans the corpus disowns. Windowing *segment* clips
        cannot, because the segments are what is left once they are removed.

        >>> Pipeline([..., ('window', Windower(64, 8))]).fit_transform(
        ...     list(ds.segment_clips()))
        """
        for take in self.takes:
            for start, stop in take.segments():
                yield take.clip(start, stop)

    def windows(self, window: int, stride: int = 1, partial: bool = False) -> WindowIndex:
        """Index every fixed-length window this dataset can yield.

        Built from segments, so no window crosses a take boundary or a
        `need_cut` span. Reads no motion — only the take table already in
        memory. See `omnimo.datasets.windows`.
        """
        return WindowIndex(self, window, stride=stride, partial=partial)

    def to_torch(
        self,
        window:      int,
        stride:      int = 1,
        *,
        partial:     bool = False,
        pipeline:    Any = None,
        standardize: Any = None,
        include:     tuple[str, ...] = ('rotations', 'root'),
    ) -> Any:
        """A `torch.utils.data.Dataset` over this dataset's windows.

        torch is imported here rather than at module scope: it is an optional
        extra, and nobody should need two gigabytes of wheels to parse a BVH.

        See `omnimo.datasets.torch_dataset.MotionWindows` for the parameters —
        this is a convenience so the common case reads as one line:

        >>> td = ds.to_torch(window=64, stride=8)
        >>> torch.utils.data.DataLoader(td, batch_size=32, num_workers=4)
        """
        from omnimo.datasets.torch_dataset import MotionWindows

        return MotionWindows(
            self.windows(window, stride, partial),
            pipeline=pipeline,
            standardize=standardize,
            include=include,
        )

    def fit_standardizer(
        self,
        window:   int,
        stride:   int | None = None,
        *,
        pipeline: Any = None,
        field:    str = 'rotations',
        limit:    int | None = 20_000,
    ) -> Any:
        """Fit per-channel statistics over **this** dataset, and record it.

        Call it on the split you train on. `Standardizer` is the one transform
        in the library that learns from data, so it is the one that can leak a
        test set into a training run, and this is the method that makes doing it
        right the short path:

        >>> stats = load_dataset('beat', split='train').fit_standardizer(64)
        >>> train = load_dataset('beat', split='train').to_torch(64, 8, standardize=stats)
        >>> val   = load_dataset('beat', split='val').to_torch(64, 8, standardize=stats)

        Parameters
        ----------
        window, stride : the geometry to sample. `stride` defaults to `window`,
            i.e. non-overlapping coverage — overlapping windows would weight the
            overlapped frames more heavily for no benefit.
        pipeline : fit in the space the model sees. Without one the statistics
            describe the raw `field`.
        field : which raw field, when there is no pipeline.
        limit : cap on windows used, evenly spread across the corpus rather
            than sampled at random, so the result is deterministic and covers
            every group. None uses all of them. The number actually used is
            recorded in `fitted_on`.

        The returned `Standardizer` carries `fitted_on` — dataset, split, group
        ids, window geometry, windows used and frames seen — because "which
        statistics are these?" is the question that gets asked six months later.
        """
        from omnimo.pipeline.transforms import Standardizer

        index = self.windows(window, stride if stride is not None else window)
        if len(index) == 0:
            raise ValueError(
                f'{self.name}: no window of {window} frames fits in any segment '
                f'({index.skipped_segments} segments were too short).'
            )

        step = 1 if limit is None else max(1, len(index) // limit)
        chosen = range(0, len(index), step)

        def arrays():
            for i in chosen:
                if pipeline is None:
                    yield (index.rotations(i) if field == 'rotations'
                           else index.root(i))
                else:
                    yield pipeline.transform([index.clip(i)])[0]

        stats = Standardizer()
        stats.fitted_on = {
            'dataset': self.name,
            'split':   self.split,
            'groups':  [g.id for g in self.groups],
            'window':  window,
            'stride':  stride if stride is not None else window,
            'windows': len(chosen),
            'of_windows': len(index),
            'field':   None if pipeline is not None else field,
        }
        return stats.fit(arrays())

    def check_audio(self) -> tuple[int, int]:
        """`(found, missing)` over every take's audio path.

        The processed tree does not ship audio and does not record where the raw
        corpus lives, so a `raw_root` has to be supplied and its correct base
        differs per corpus. This is how a consumer finds out whether theirs
        resolves, rather than discovering it a thousand takes into a training run.
        """
        found = missing = 0
        for take in self.takes:
            path = take.audio
            if path is None:
                missing += 1
            elif path.exists():
                found += 1
            else:
                missing += 1
        return found, missing

    def __iter__(self) -> Iterator[Take]:
        return iter(self.takes)

    def __len__(self) -> int:
        return len(self.takes)

    def __repr__(self) -> str:
        return (f'Dataset({self.name!r}, version={self.version!r}, '
                f'groups={len(self.groups)}, takes={len(self)}, '
                f'{self.hours:.2f}h)')


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def _config_dir() -> Path:
    return Path(os.environ.get('OMNIMO_CONFIGS') or _REPO_CONFIGS)


def _read_config(name: str) -> tuple[dict | None, Path | None]:
    """Load a named config and expand its dataset root when available."""
    path = _config_dir() / f'{name}.yaml'
    if not path.exists():
        return None, None
    with open(path, encoding='utf-8') as handle:
        config = yaml.safe_load(handle)
    try:
        return expand_root(config, datasets_root()), path
    except FileNotFoundError:
        # No root declared on this machine. Not fatal here: the caller may have
        # given an explicit path, or `OMNIMO_PROCESSED_ROOT` may answer. Return
        # the config unexpanded so `_resolve` reports what it tried.
        return config, path


def _resolve(name: str) -> tuple[Path, dict | None, Path | None]:
    """Corpus name → tree path, in a fixed and reportable order."""
    tried: list[str] = []

    env_root = os.environ.get('OMNIMO_PROCESSED_ROOT')
    if env_root:
        candidate = Path(env_root) / name
        if candidate.exists():
            config, config_path = _read_config(name)
            return candidate, config, config_path
        tried.append(f'{candidate}  (OMNIMO_PROCESSED_ROOT)')

    config, config_path = _read_config(name)
    if config and config.get('output'):
        # Try equivalent absolute paths under WSL or Windows.
        candidate = resolve_path(str(config['output']))
        if candidate.exists():
            return candidate, config, config_path
        tried.append(f'{candidate}  ({config_path})')
    elif config_path is None:
        tried.append(f'no {_config_dir() / f"{name}.yaml"}')

    raise FileNotFoundError(
        f'No processed tree for {name!r}. Tried:\n  '
        + '\n  '.join(tried or ['nothing — neither a config nor an env var names one'])
        + '\n\nEither point OMNIMO_PROCESSED_ROOT at the parent of the trees, '
          'or pass the processed tree directly to load_dataset().'
    )


def build_dataset(
    name:    str,
    groups:  list[str] | None = None,
    *,
    workers: int | None = None,
    out:     str | Path | None = None,
    force:   bool = False,
    raw: str | Path | None = None,
    **options,
) -> Path:
    """Build into an explicitly chosen directory using installed recipes."""
    from omnimo.convert import convert
    if force:
        raise ValueError("Choose a fresh output directory for a rebuild.")
    if raw is None:
        config, _ = _read_config(name)
        raw = (config or {}).get("roots", {}).get("raw")
    return Path(convert(name, raw, out, groups=groups, workers=workers or 1, **options)["path"])


def load_dataset(
    name_or_path: str | Path,
    *,
    split:    str | None = None,
    groups:   list[str] | None = None,
    need_cut: NeedCutPolicy = 'exclude',
    raw_root: str | Path | None = None,
    build:    bool = False,
    out: str | Path | None = None,
    raw: str | Path | None = None,
    workers:  int | None = None,
    check_provenance: bool = True,
    **build_options,
) -> Dataset:
    """Open a processed tree by path or name, optionally filtering groups or split.

    Use raw_root to resolve stored relative audio paths. By default the reader
    excludes masked spans from segments and checks provenance. The opt-in build
    path requires a matching local recipe and builder.
    """
    path = Path(name_or_path)
    if build_options and not build:
        raise TypeError("Additional build options require build=True.")
    if build:
        path = build_dataset(str(name_or_path), groups=groups, workers=workers, out=out,
                             raw=raw, **build_options)
    if path.is_dir():
        summary_path = path / "dataset.json"
        identity = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        name = identity.get("dataset", path.name)
        if not isinstance(name, str) or Path(name).name != name or "/" in name or chr(92) in name:
            raise ValueError("Invalid dataset identity. Check dataset.json.")
        config, config_path = _read_config(name)
    else:
        if path.is_absolute() or len(path.parts) != 1:
            raise FileNotFoundError("Missing processed directory. Check the path to dataset.json.")
        path, config, config_path = _resolve(str(name_or_path))

    return Dataset(
        path,
        split=split,
        groups=groups,
        need_cut=need_cut,
        raw_root=Path(raw_root) if raw_root else None,
        config=config,
        config_path=config_path,
        check_provenance=check_provenance,
    )
