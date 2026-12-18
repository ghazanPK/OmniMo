"""Build processed motion trees from local data and declared recipes.

Group metadata records timing, provenance and exclusions. Resumable builds
summarize groups on disk, including failure markers. Published outputs are
protected when loading a config for a build.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
import zipfile
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from omnimo.core._rotation_utils import rotmat_to
from omnimo.provenance import build_stamp, stamp_from_group_metas

if TYPE_CHECKING:
    from omnimo.core.clip import MotionClip

# One sentence, in every corpus's meta.json, describing what the arrays are and
# where the annotation indices live. It used to be copied per builder and had
# already drifted into two wordings.
MOTION_FORMAT = {
    'rotations': 'sixd',
    'root':      'world_metres',
    'dtype':     'float32',
    'note':      'positions regenerate by FK over offsets; annotation frames '
                 'are take-local, add take.frame_start',
}

# A failure marker preserves errors without making a group look complete.
FAILED_MARKER = 'failed.json'

# Windows-absolute roots, and their WSL spellings. Hashing is canonicalised
# through this so the same config hashes the same under either.
_PATH_FORMS = ((b'/mnt/e/', b'E:/'), (b'/mnt/c/', b'C:/'), (b'/mnt/d/', b'D:/'))

# Builder filenames and the subset flag each one supports.
BUILDERS = {
    'beat':       {'builder': 'build_beat.py',       'groups': '--speakers'},
    'beat2':      {'builder': 'build_beat2.py',      'groups': '--speakers'},
    'twh':        {'builder': 'build_twh.py',        'groups': '--participants'},
    'trinity':    {'builder': 'build_trinity.py',    'groups': '--releases'},
    'seg':        {'builder': 'build_seg.py',        'groups': '--labels'},
    'zeggs':      {'builder': 'build_zeggs.py',      'groups': '--styles'},
    'lafan1':     {'builder': 'build_lafan1.py',     'groups': '--subjects'},
    'bandai':     {'builder': 'build_bandai.py',     'groups': '--styles'},
    'mpi_embm':   {'builder': 'build_mpi_embm.py',   'groups': '--actors'},
    'kit_mmm':    {'builder': 'build_kit_mmm.py',    'groups': '--subjects'},
    '100style':   {'builder': 'build_100style.py',   'groups': '--styles'},
    'cmu':        {'builder': 'build_cmu.py',        'groups': '--subjects'},
    'embody3d':   {'builder': 'build_embody3d.py',   'groups': '--participants'},
    'amass':      {'builder': 'build_amass.py',      'groups': '--datasets'},
    'seamless':   {'builder': 'build_seamless.py',   'groups': '--participants'},
    'finedance':  {'builder': 'build_finedance.py',  'groups': '--genres'},
    'audio2photoreal': {'builder': 'build_audio2photoreal.py',
                        'groups':  '--persons'},
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def config_bytes(raw: bytes) -> bytes:
    """Canonicalize equivalent Windows and WSL paths before hashing."""
    for wsl, tracked in _PATH_FORMS:
        raw = raw.replace(wsl, tracked)
    return raw


def config_sha256(path: Path) -> str:
    """The hash a build records for `path`. One canonical answer."""
    return hashlib.sha256(config_bytes(Path(path).read_bytes())).hexdigest()


def config_hashes(path: Path) -> frozenset[str]:
    """Accept equivalent path encodings and LF or CRLF line endings."""
    raw = Path(path).read_bytes()
    lf = raw.replace(b'\r\n', b'\n')
    return frozenset(hashlib.sha256(config_bytes(form)).hexdigest()
                     for form in (lf, lf.replace(b'\n', b'\r\n')))


def resolve_path(declared: str | Path) -> Path:
    """Resolve a declared absolute input path, trying equivalent WSL and Windows forms."""
    path = Path(declared)
    if path.exists():
        return path

    text = str(declared)
    for wsl, tracked in _PATH_FORMS:
        native, windows = wsl.decode(), tracked.decode()
        if text.startswith(windows):
            moved = Path(native + text[len(windows):])
            if moved.exists():
                return moved
        elif text.startswith(native):
            moved = Path(windows + text[len(native):])
            if moved.exists():
                return moved
    return path


def _is_declared_path(text: str) -> bool:
    """Whether `text` is one of the path forms `_PATH_FORMS` knows how to move."""
    return any(text.startswith(form.decode())
               for pair in _PATH_FORMS for form in pair)


# Config keys whose path is allowed not to exist yet -- a builder creates it
# (`mkdir(parents=True, exist_ok=True)`) rather than reading from it, unlike
# every `roots.*` entry and `smplx_model`, which must already be there for a
# build to mean anything. See `resolve_creatable_path`.
_CREATABLE_KEYS = ('output', 'scratch')


def resolve_creatable_path(declared: str) -> Path:
    """Resolve an absolute output or scratch path even before its directory exists."""
    if Path(declared).is_absolute():
        return Path(declared)

    text = str(declared)
    for wsl, tracked in _PATH_FORMS:
        native, windows = wsl.decode(), tracked.decode()
        if text.startswith(windows):
            return Path(native + text[len(windows):])
        if text.startswith(native):
            return Path(windows + text[len(native):])

    raise ValueError(
        f'{declared!r} is not absolute on this OS and matches none of the '
        f'path forms _PATH_FORMS knows how to translate. Either declare it '
        f'as an OS-absolute path, or add its drive form to _PATH_FORMS.'
    )


# The token a config writes instead of naming a drive. Expanded by
# `datasets_root()` at load time, so the tracked recipe says *what* it needs and
# the machine says *where* it is.
ROOT_TOKEN = '${DATASETS}'

# Where the root comes from, in order. A local file rather than a tracked one:
# it is machine state, like the venv, and tracking it would put the thing this
# change exists to remove back into the recipe.
ROOT_ENV = 'OMNIMO_DATASETS'
ROOT_FILE = '.omnimo_datasets'          # in the repo root, gitignored


def datasets_root(repo: Path | None = None) -> str | None:
    """Resolve OMNIMO_DATASETS or the local .omnimo_datasets marker, in that order."""
    from_env = os.environ.get(ROOT_ENV)
    if from_env:
        return from_env.strip().rstrip('/\\')

    repo = repo or Path(__file__).resolve().parent.parent.parent
    marker = repo / ROOT_FILE
    try:
        if marker.is_file():
            for line in marker.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if line and not line.startswith('#'):
                    return line.rstrip('/\\')
    except OSError:
        pass
    return None


def expand_root(value: Any, root: str | None) -> Any:
    """Expand the DATASETS placeholder recursively and reject an undefined root."""
    if isinstance(value, dict):
        return {k: expand_root(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_root(v, root) for v in value]
    if isinstance(value, str) and ROOT_TOKEN in value:
        if not root:
            raise FileNotFoundError(
                f'config uses {ROOT_TOKEN} but this machine has not said where '
                f'that is. Set ${ROOT_ENV}, or write the path into '
                f'{ROOT_FILE} in the repo root. A config may also declare an '
                f'absolute path directly instead.'
            )
        return value.replace(ROOT_TOKEN, root)
    return value


def require_existing_roots(config: dict) -> None:
    """Require every declared input root and any configured SMPL-X model to exist."""
    missing = []
    for name, declared in (config.get('roots') or {}).items():
        if not Path(declared).exists():
            missing.append(f'roots.{name}: {declared}')
    model = config.get('smplx_model')
    if model and not Path(model).exists():
        missing.append(f'smplx_model: {model}')

    if missing:
        raise FileNotFoundError(
            f'{config.get("name", "config")}: declared path(s) not on this '
            f'machine:\n  ' + '\n  '.join(missing)
            + f'\nIf the corpora have moved, point {ROOT_ENV} or {ROOT_FILE} '
              f'at the new root; the configs themselves are location-free.'
        )


def resolve_config_paths(value: Any) -> Any:
    """Resolve every path a config declares, wherever in it that path lives.

    `roots` is a dict of named roots, `output` / `smplx_model` / `scratch` are
    bare strings at the top level, and the next corpus's config will hold its
    own path fields in its own shape. Walking by what a string *looks like*
    (one of the drive-letter or `/mnt/` forms `_PATH_FORMS` already knows)
    rather than by which key holds it means a tenth config, or a tenth path
    field, needs no edit here.
    """
    if isinstance(value, dict):
        return {key: resolve_config_paths(v) for key, v in value.items()}
    if isinstance(value, str) and _is_declared_path(value):
        return str(resolve_path(value))
    return value


def load_config(path: Path, builder: str, out: Path | None = None,
                require_roots: bool = True, *, for_build: bool = False) -> dict:
    """Read a config, resolve paths and attach recipe and code stamps.

    Set for_build=True when writing to protect published destinations.
    Use out for a separate staging path. Set require_roots=False for a
    read-only recipe inspection when source files are unavailable.
    """
    import yaml

    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    root = datasets_root()
    inputs = json.loads(os.environ.get("OMNIMO_BUILD_INPUTS", "{}")) if for_build else {}
    if for_build and out is None:
        raise ValueError("Specify --out outside raw and processed trees.")
    if for_build and "smplx_model" in config:
        config["smplx_model"] = inputs.get("model") or os.getenv("OMNIMO_SMPLX_MODEL") or config["smplx_model"]
    if inputs:
        roots = config.setdefault("roots", {})
        for key in roots:
            if key in inputs:
                roots[key] = inputs[key]
        if config["name"] == "beat":
            roots["sem"] = roots["raw"]
        if "transcripts" in roots and "transcripts" not in inputs:
            roots["transcripts"] = os.environ["OMNIMO_SCRATCH"]
        for key in ("rate_table", "crosswalk", "capture_aliases", "index"):
            if key in inputs:
                config[key] = inputs[key]
        if "model_binding" in config and "model_digest" in inputs:
            digest = Path(inputs["model_digest"]).read_text(encoding="ascii").strip()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Expected a lowercase SHA-256 in --model-digest.")
            config["model_binding"]["sha256"] = digest
        if "scratch" in config:
            config["scratch"] = os.environ["OMNIMO_SCRATCH"]
        if not root:
            config["output"] = str(Path(os.environ["OMNIMO_SCRATCH"]) / "processed" / config["name"])
    config = expand_root(config, root)
    config = resolve_config_paths(config)
    # Output and scratch paths may not exist yet.
    for key in _CREATABLE_KEYS:
        if key in config:
            config[key] = str(resolve_creatable_path(config[key]))
    if for_build:
        destination = (out if out is not None else Path(config['output'])).resolve()
        recipes = Path(__file__).resolve().parent / 'recipes'
        protected = set()
        published = {Path(config['output']).resolve()} if config.get('published_output') else set()
        for recipe in recipes.glob('*.yaml'):
            declared = yaml.safe_load(recipe.read_text(encoding='utf-8'))
            if declared.get('published_output'):
                protected.add(Path(*Path(declared['output']).parts[-2:]))
                if root:
                    published.add(resolve_creatable_path(expand_root(declared['output'], root)).resolve())
        for release in (destination, *destination.parents):
            if release in published or Path(*release.parts[-2:]) in protected:
                raise FileExistsError(
                    f'Build output {destination} is inside published tree {release}. '
                    'Use --out with a separate staging path.'
                )
    if out is not None:
        config['output'] = str(out)
    if require_roots:
        require_existing_roots(config)
    config['__path__']  = str(path)
    config['__stamp__'] = build_stamp(builder)
    return config


def describe_code(config: dict) -> str:
    """Summarize the recorded code identity and checkout status."""
    stamp = config['__stamp__']
    if stamp['git_dirty'] is None:
        dirty = ', dirty unknown'
    elif stamp['git_dirty']:
        dirty = ', dirty'
    else:
        dirty = ''
    return f'{stamp["code_sha256"][:12]} ({stamp["git_commit"] or "no git"}{dirty})'


# ---------------------------------------------------------------------------
# One group
# ---------------------------------------------------------------------------

@dataclass
class GroupResult:
    """Per-group counts, exclusions, errors and optional benchmark results."""
    group:     str
    frames:    int = 0
    takes:     int = 0
    bytes_out: int = 0
    bench:     Any = None
    errors:    list[str] = field(default_factory=list)
    excluded:  int = 0
    # Counters only one corpus keeps -- TWH's `no_fingers`, for instance. A
    # named field per corpus would make this dataclass the union of six, which
    # is what having one shape was meant to avoid.
    extra:     dict[str, int] = field(default_factory=dict)


class GroupBuffer:
    """Concatenate a group's takes into one pair of arrays, then write them.

    Preallocated from the screened frame count and trimmed at the end, because
    a take can fail mid-build and the buffer must not keep its zeros. The
    skeleton is captured from the first clip: every take of a group is in SJS
    and shares it, and taking it from the data rather than from a config means
    it cannot disagree with the arrays beside it.

    Example
    -------
    >>> buffer = GroupBuffer(total_frames=sum(t.frames_out for t in takes), fps=30)
    >>> for take in takes:
    ...     start, end = buffer.append(parse(take))
    ...     entries.append({'take': take.id, 'frame_start': start, 'frame_end': end})
    >>> result = buffer.write(out_dir, meta={'speaker': {...},
    ...                                                 'takes': entries}, config=config)
    """

    def __init__(self, total_frames: int, fps: float) -> None:
        self.fps    = float(fps)
        self.total  = int(total_frames)
        self.cursor = 0

        # Allocated on the first clip, when the joint count is known. A config
        # could declare it, but then a mapping change would need the config
        # edited in step with the code, and the two would eventually disagree.
        self.rotations: np.ndarray | None = None
        self.root = np.zeros((self.total, 3), dtype=np.float32)
        self.joints:  list[str] | None = None
        self.parents: np.ndarray | None = None
        self.offsets: np.ndarray | None = None
        self._hand_direction_policies: dict[tuple[int, int], dict] = {}
        self.source_root: np.ndarray | None = None
        self._root_policies: dict[tuple[int, int], dict] = {}

    @property
    def is_empty(self) -> bool:
        """True when every take failed, so there is nothing to write."""
        return self.rotations is None or self.cursor == 0

    def append(self, clip: MotionClip) -> tuple[int, int]:
        """Add one take. Returns its `(frame_start, frame_end)` in the group.

        Those bounds are the group-absolute ones a take entry records, and the
        annotation indices inside that entry stay take-local — `frame_start` is
        what converts between the two.
        """
        sixd = rotmat_to(clip.poses, 'sixd').astype(np.float32)

        # A 6-D row is the first two columns of a rotation matrix, so every
        # element lies in [-1, 1] by construction. Anything outside it means
        # the poses are not rotations, and the take is built from damaged
        # input.
        # A finite but invalid rotation can still exceed these bounds.
        # Raised rather than logged, because every builder already wraps a take
        # in its own try/except: this lands as that take's recorded error with
        # a reason, and the other takes of the group still build.
        worst = float(np.abs(sixd).max()) if sixd.size else 0.0
        if not (worst <= 1.0 + 1e-3):          # NaN fails this, unlike `>`
            raise ValueError(
                f'rotations are not rotations: the largest 6-D element is '
                f'{worst:.4g}, which must be <= 1. This take is built from '
                f'damaged source arrays.'
            )

        if self.rotations is None:
            self.joints  = [j.name for j in clip.skeleton.joint_list]
            self.parents = clip.skeleton.parent_indices().astype(np.int32)
            self.offsets = clip.skeleton.offsets().astype(np.float32)
            self.rotations = np.zeros(
                (self.total, sixd.shape[1], 6), dtype=np.float32
            )

        start = self.cursor
        end   = start + clip.num_frames
        if end > self.total:
            raise ValueError(
                f'group overflows its screened length: {end} frames written '
                f'into a buffer of {self.total}. The screen and the parse '
                f'disagree about this take, which misaligns every annotation '
                f'after it.'
            )

        hand_policy = clip.metadata.tags.get('hand_direction_policy')
        if hand_policy is not None and not isinstance(hand_policy, dict):
            raise ValueError('hand_direction_policy must be a structured declaration')
        source_root = clip.source_root
        root_policy = clip.metadata.tags.get('root_retarget_policy')
        if (source_root is None) != (root_policy is None):
            raise ValueError('source_root and root_retarget_policy must be retained together')
        if root_policy is not None and not isinstance(root_policy, dict):
            raise ValueError('root_retarget_policy must be a structured declaration')
        if start and (source_root is None) != (self.source_root is None):
            raise ValueError('A group cannot mix retained and unavailable source roots')
        if source_root is not None:
            assert isinstance(root_policy, dict)
            if self.source_root is None:
                self.source_root = np.empty((self.total, 3), dtype=np.float32)
            self.source_root[start:end] = source_root
            self._root_policies[(start, end)] = deepcopy(root_policy)
        self.rotations[start:end] = sixd
        self.root[start:end] = clip.positions[:, clip.skeleton.root.index]
        self.cursor = end
        if hand_policy:
            self._hand_direction_policies[(start, end)] = deepcopy(hand_policy)
        return start, end

    def write(
        self,
        out_dir: Path,
        meta:    dict,
        config:  dict,
        bench:   Any = None,
    ) -> tuple[int, dict]:
        """Write `motion.npz` and `meta.json`. Returns `(bytes, meta written)`.

        `meta` supplies whatever this corpus records — its group identity key,
        its take table, its own notes. The keys every tree shares are filled in
        here so they cannot drift, and `meta`'s values win if it sets one
        deliberately.

        `np.savez`, never `savez_compressed`: uncompressed members are what let
        `omnimo.datasets.tree` map a 3.3 GB group in place instead of reading
        it. That is a contract between this function and the reader, not an
        implementation detail.
        """
        if self.is_empty:
            raise ValueError(f'{out_dir}: nothing to write, every take failed.')

        # add() fills these four together on its first clip, and is_empty has
        # just ruled out the case where it never ran.
        assert self.rotations is not None and self.joints is not None
        assert self.parents is not None and self.offsets is not None

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        rotations = self.rotations[:self.cursor]
        root      = self.root[:self.cursor]

        payload = {
            'dataset':       config['name'],
            'version':       config['version'],
            'built_by':      config['__stamp__'],
            'fps':           self.fps,
            'joints':        self.joints,
            'total_frames':  int(self.cursor),
            'motion_format': MOTION_FORMAT,
            **meta,
        }
        if self._hand_direction_policies:
            entries = deepcopy(payload.get('takes', []))
            bound: set[tuple[int, int]] = set()
            for entry in entries:
                bounds = (int(entry['frame_start']), int(entry['frame_end']))
                policy = self._hand_direction_policies.get(bounds)
                if policy is not None:
                    previous = entry.get('hand_direction_policy')
                    if previous is not None and previous != policy:
                        raise ValueError('take hand direction declaration conflicts with its clip')
                    entry['hand_direction_policy'] = deepcopy(policy)
                    bound.add(bounds)
            if bound != set(self._hand_direction_policies):
                raise ValueError('hand direction declarations require exact take/frame bindings')
            payload['takes'] = entries
        if self._root_policies:
            entries = deepcopy(payload.get('takes', []))
            bound = set()
            for entry in entries:
                bounds = (int(entry['frame_start']), int(entry['frame_end']))
                policy = self._root_policies.get(bounds)
                if policy is not None:
                    previous = entry.get('root_retarget_policy')
                    if previous is not None and previous != policy:
                        raise ValueError('take root declaration conflicts with its clip')
                    entry['root_retarget_policy'] = deepcopy(policy)
                    bound.add(bounds)
            if bound != set(self._root_policies):
                raise ValueError('root declarations require exact take/frame bindings')
            payload['takes'] = entries
        motion_path = out_dir / 'motion.npz'
        meta_path = out_dir / 'meta.json'
        # Stage both files on the destination filesystem before replacing either.
        # A failed np.savez must not truncate a previously usable group.
        # Each rename is atomic; the pair is not a two-file transaction.
        with tempfile.TemporaryDirectory(prefix='.write-', dir=out_dir) as staging:
            staged_motion = Path(staging) / 'motion.npz'
            staged_meta = Path(staging) / 'meta.json'
            with _bench(bench, 'write_motion', frames=self.cursor):
                extra_arrays: dict[str, Any] = (
                    {'source_root': self.source_root[:self.cursor]}
                    if self.source_root is not None else {})
                np.savez(
                    staged_motion,
                    rotations=rotations,        # (T, J, 6) float32 — 6-D, lossless
                    root=root,                  # (T, 3)    float32 — world metres
                    joints=np.array(self.joints),
                    parents=self.parents,
                    offsets=self.offsets,
                    fps=np.float32(self.fps),
                    **extra_arrays,
                )
            with _bench(bench, 'write_meta'):
                staged_meta.write_text(
                    json.dumps(payload, separators=(',', ':')), encoding='utf-8'
                )
            staged_motion.replace(motion_path)
            staged_meta.replace(meta_path)

        # This group failed wholly on an earlier run and has now built, so its
        # failure record is no longer true. Cleared here rather than in each
        # builder so that no builder can forget, and after both files are on
        # disk rather than before, so a write that dies half way leaves the
        # marker standing -- the group is still not built.
        (out_dir / FAILED_MARKER).unlink(missing_ok=True)

        return (motion_path.stat().st_size + meta_path.stat().st_size), payload


def failed_group(
    out_dir:  Path,
    group:    str,
    errors:   list[str],
    config:   dict,
    excluded: list[dict] | None = None,
    bench:    Any = None,
) -> GroupResult:
    """Write a failed-group marker when no take succeeded.

    The marker records errors without marking the group complete. Later
    builds can retry the group and summaries retain prior failures.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    errors = list(errors)
    excluded = list(excluded or [])
    record = {
        'dataset':   config['name'],
        'version':   config['version'],
        'group':     str(group),
        'built_by':  config['__stamp__'],
        'failed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'note':      'every take of this group failed, so it has no motion.npz '
                     'and no meta.json. These are the failures that would have '
                     'been recorded there.',
        'errors':    errors,
        'excluded':  excluded,
    }
    path = out_dir / FAILED_MARKER
    with _bench(bench, 'write_failed'):
        path.write_text(json.dumps(record, indent=2), encoding='utf-8')

    return GroupResult(str(group), bytes_out=path.stat().st_size, bench=bench,
                       errors=errors, excluded=len(excluded))


# ---------------------------------------------------------------------------
# Standing a corpus on the floor
# ---------------------------------------------------------------------------
# Some releases express the root translation relative to the hips rather than
# to a floor, so the character hangs from the origin with its feet at negative
# y. This is not a parsing error and nothing downstream can detect it: the pose
# is correct, the bone lengths are correct, and only the global placement is
# wrong. It shows up the moment two corpora are compared, or a character is put
# on a ground plane.
#
# The offset is taken from the **rest skeleton**, not from the motion: a rest
# pose stands with its lowest joint on the floor, and every frame is shifted by
# that one constant. Using the motion instead — "put the lowest foot of the
# take at zero" — would silently remove genuine vertical movement and would
# differ take to take, so a speaker's takes would no longer share a frame.


def _rest_positions(skeleton) -> np.ndarray:
    """(J, 3) rest-pose joint positions, accumulated down the hierarchy.

    `Skeleton.offsets()` is per joint *relative to its parent*; this walks
    those into absolute positions. Joints are in topological order, so one
    forward pass is enough.

    Private, and deliberately: `omnimo/parsers/_orientation.py` has a function
    of the same name that pins the root at the origin instead of giving it its
    own offset. That is right for asking about a rig's *shape* and wrong here —
    a rig declaring its hips at y=0.9 already stands, and must not be lifted
    again. Two importable functions with one name and different root semantics
    is a trap; this one stays an implementation detail of `rest_floor_offset`.
    """
    offsets = skeleton.offsets().astype(np.float64)
    parents = skeleton.parent_indices()
    rest = np.zeros_like(offsets)
    for j in range(len(offsets)):
        p = parents[j]
        rest[j] = offsets[j] if p < 0 else rest[p] + offsets[j]
    return rest


def rest_floor_offset(skeleton) -> float:
    """How far the rest pose hangs below the floor, in metres.

    Returns the depth of the lowest rest joint below y=0, so *adding* it to
    every position stands the rest pose on the floor. Zero when the skeleton
    already rests at or above it, which makes this safe to apply blindly.
    """
    lowest = float(_rest_positions(skeleton)[:, 1].min())
    return -lowest if lowest < 0.0 else 0.0


FLOOR_TAG = 'floor_offset'


def stand_on_floor(clip, offset: float | None = None) -> float:
    """Shift writable world-space clip positions in place and return the offset in metres.

    Apply only once, before saving, when no declared root retarget policy exists.
    """
    tags = clip.metadata.tags
    if 'root_retarget_policy' in tags:
        raise ValueError('Declared root retargeting already establishes the floor')
    if FLOOR_TAG in tags:
        raise ValueError(
            f'clip has already been floored by {tags[FLOOR_TAG]:.4f} m; '
            f'applying {"the rest offset" if offset is None else offset} again '
            f'would lift it by two body heights'
        )
    if offset is None:
        offset = rest_floor_offset(clip.skeleton)
    if offset:
        clip.positions[:, :, 1] += offset
    tags[FLOOR_TAG] = float(offset)
    return offset


# ---------------------------------------------------------------------------
# Annotations that more than one corpus shares
# ---------------------------------------------------------------------------
# Screening, contract validation and most annotation readers are per corpus and
# stay in `scripts/`, because they differ in kind. These two do not: BEAT's
# emotion csv is now read by two builders, since BEAT2 covers the same
# performances and ships no emotion labels of its own. CONTRIBUTING says to
# promote on the second corpus, and this is it.

def interval_options(config: dict) -> dict:
    """The `intervals:` block as keyword arguments for `seconds_to_frames`."""
    spec = config['intervals']
    return {'rounding': spec['rounding'], 'min_length': int(spec['min_length']),
            'clamp': bool(spec['clamp'])}


def read_emotion(path: Path, config: dict, frames: int, fps: float) -> dict:
    """BEAT's take-level emotion row, validated against the config vocabulary.

    One row per file — `label,start,end,duration,id` with times in **seconds**,
    checked over 400 takes and never more than one row. Seconds are the reason
    this transfers between encodings at all: BEAT v1 is 120 fps BVH resampled to
    30 and BEAT2 is native 30, but they are one performance on one clock, so the
    same row converts correctly against either take's own frame count. `clamp`
    absorbs the frame or two by which the two encodings of a take can differ.
    """
    import csv

    from omnimo.datasets.intervals import seconds_to_frames

    with open(path, encoding='utf-8', errors='replace') as handle:
        rows = [r for r in csv.reader(handle) if r]
    if not rows:
        raise ValueError(f'{path.name}: empty emotion file')

    label = rows[0][0].strip()
    known = config['emotions'].get(label)
    if known is None:
        raise ValueError(
            f'{path.name}: emotion {label!r} is not in the config vocabulary. '
            f'Known: {sorted(config["emotions"])}'
        )
    span = seconds_to_frames(
        float(rows[0][1]), float(rows[0][2]), fps, frames, **interval_options(config)
    )
    return {
        'label': label, 'name': known['name'], 'class_id': known['id'],
        'frame_start': span[0] if span else 0,
        'frame_end': span[1] if span else frames,
    }


def _relative_to_transcripts(config: dict, path: Path) -> str:
    """Return the sidecar path relative to the declared transcript root."""
    root = (config.get('roots') or {}).get('transcripts')
    try:
        shown = str(path.relative_to(root)) if root else str(path)
    except ValueError:
        shown = str(path)
    return shown.replace('\\', '/')


def read_whisper_words(
    config:        dict,
    path:          Path | None,
    frames:        int,
    fps:           float,
    audio_seconds: float | None = None,
    unavailable:   str = 'no transcripts root configured',
    offset:        float | None = None,
    extra:         dict | None = None,
) -> tuple[list[dict], dict]:
    """Convert ASR word times into take-local frame spans and return (words, status).

    The offset overrides the configured clock correction. The duration gap
    check rejects mismatched audio when durations are available.
    """
    from omnimo.datasets.intervals import convert_spans

    spec = config['modalities']['transcript']
    status: dict = {'path': None, 'words': 0, 'source': spec.get('source'),
                    'model': spec.get('model'), 'reason': None}
    if path is None:
        status['reason'] = unavailable
        return [], status
    if not path.exists():
        status['reason'] = 'no transcript for this record'
        return [], status

    data = json.loads(path.read_text(encoding='utf-8'))
    gap = (abs(float(data.get('audio_seconds', 0.0)) - audio_seconds)
           if audio_seconds else 0.0)
    limit = float(spec.get('max_duration_gap_s', 1.0))
    if audio_seconds and gap > limit:
        status['reason'] = (f'audio and motion differ by {gap:.1f}s, beyond '
                            f'{limit:.0f}s; the streams do not correspond')
        return [], status

    shift = float(spec.get('offset_s', 0.0)) if offset is None else float(offset)
    spans = [(w['start'] + shift, w['end'] + shift,
              {'text': w['word'], 'probability': w.get('probability')})
             for w in data.get('words', [])
             if w.get('end') is not None and w['end'] >= w['start']]

    converted, dropped = convert_spans(spans, fps, frames,
                                       **interval_options(config))
    status.update({
        'path': _relative_to_transcripts(config, path),
        'words': len(converted),
        'source_words': len(spans),
        'out_of_range': dropped,
        'language': data.get('language'),
        # The sidecar's own stamp wins over the config's. The config declares
        # what should have produced these words; the sidecar records what did,
        # and a take whose text came from a different model has to say so
        # rather than inherit the declaration. `batch_size` rides along because
        # batching changes the transcript, not just the wall clock.
        'model': data.get('model') or spec.get('model'),
        'batch_size': data.get('batch_size'),
        **(extra or {}),
    })
    return converted, status


# ---------------------------------------------------------------------------
# The tree
# ---------------------------------------------------------------------------

def declared_groups(config: dict, key: str) -> int:
    """Read the full group count from expected, independent of subset selection."""
    expected = config.get('expected') or {}
    if key not in expected:
        raise KeyError(
            f'{config.get("name", "config")}: no expected.{key} to say how many '
            f'groups a complete tree holds, so dataset.json cannot honestly '
            f'report whether this one is partial'
        )
    return int(expected[key])


def summarise_tree(
    out_root:  Path,
    config:    dict,
    group_key: str,
    per_group: Any = None,
    expected:    int | None = None,
    extras:      dict | None = None,
    resummarise: bool = False,
) -> dict:
    """Summarize all groups on disk, including completed groups from prior runs.

    Count failed groups separately and mark a tree partial when fewer than
    the expected number of groups are present. Check individual take counts
    separately to assess coverage within a group.
    """
    out_root = Path(out_root)
    groups: dict[str, dict] = {}
    metas:  list[dict] = []

    for meta_path in sorted(out_root.glob('*/meta.json'), key=_natural):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        metas.append(meta)
        name = meta_path.parent.name
        size = sum(f.stat().st_size
                   for f in meta_path.parent.iterdir() if f.is_file())
        row = {
            'takes':    len(meta.get('takes') or []),
            'frames':   int(meta.get('total_frames', 0)),
            'excluded': len(meta.get('excluded') or []),
            'errors':   len(meta.get('errors') or []),
            'bytes':    size,
        }
        if per_group is not None:
            row = {**per_group(name, meta), **row}
        groups[name] = row

    # Resumed builds include failures from earlier runs.
    failed: dict[str, dict] = {}
    for marker in sorted(out_root.glob(f'*/{FAILED_MARKER}'), key=_natural):
        if marker.parent.name in groups:
            continue        # the group has since built; the marker is stale
        record = json.loads(marker.read_text(encoding='utf-8'))
        failed[marker.parent.name] = {
            'errors':    record.get('errors') or [],
            'excluded':  record.get('excluded') or [],
            'failed_at': record.get('failed_at'),
        }

    failed_errors   = sum(len(f['errors']) for f in failed.values())
    failed_excluded = sum(len(f['excluded']) for f in failed.values())

    frames = sum(row['frames'] for row in groups.values())
    fps    = float(config['target_fps'])
    now    = datetime.now(timezone.utc).isoformat(timespec='seconds')

    prior: dict = {}
    rewrite: dict = {}
    if resummarise:
        prior_path = out_root / 'dataset.json'
        if prior_path.exists():
            prior = json.loads(prior_path.read_text(encoding='utf-8'))
        rewrite = {
            'resummarised_at': now,
            'resummarised_by': config['__stamp__'],
            'summarised_from': 'output tree',
        }

    written = sum(row["takes"] for row in groups.values())
    target = config.get("expected", {}).get("takes")
    incomplete = bool(failed or not written or any(row["errors"] for row in groups.values()))
    return {
        "schema_version": 1,
        "coverage": {"expected_groups": expected, "written_groups": len(groups),
                     "expected_takes": target, "written_takes": written},
        'dataset':       config['name'],
        'version':       config['version'],
        'built_at':      prior.get('built_at') or now,
        **rewrite,
        'config_sha256': config_sha256(config['__path__']),
        'built_by':      (stamp_from_group_metas(metas)
                          or prior.get('built_by') or config['__stamp__']),
        'partial':       incomplete or (expected is not None and len(groups) != expected)
                         or (isinstance(target, int) and written != target),
        'target_fps':    fps,
        group_key:       groups,
        # Always present, even empty, so that a tree written by code that
        # records failures is distinguishable from one written before it did.
        'failed_groups': failed,
        'totals': {
            group_key:   len(groups),
            'takes':     sum(r['takes'] for r in groups.values()),
            'frames':    frames,
            'hours':     round(frames / fps / 3600, 2),
            'bytes_out': sum(r['bytes'] for r in groups.values()),
            # Include errors and exclusions from wholly failed groups.
            'excluded':  (sum(r['excluded'] for r in groups.values())
                          + failed_excluded),
            'errors':    (sum(r['errors'] for r in groups.values())
                          + failed_errors),
            'failed_groups':       len(failed),
            'failed_group_errors': failed_errors,
        },
        **(extras or {}),
    }


def pending_groups(
    by_group: dict[Any, list],
    out_root: Path,
    force: bool,
) -> dict[Any, list]:
    """Return groups that need building. Use force to rebuild completed groups."""
    for key in by_group:
        name = str(key)
        if not name or name in (".", "..") or any(c in name for c in ("/", chr(92), ":")):
            raise ValueError("Unsafe group name. Check source labels.")
    return {
        name: group for name, group in by_group.items()
        if force or not _completed_group(out_root / str(name))
    }


def _completed_group(path: Path) -> bool:
    """Cheap resume gate, not a payload/CRC audit of multi-GB arrays."""
    motion = path / 'motion.npz'
    if not motion.exists():
        return False
    try:
        with zipfile.ZipFile(motion) as archive:
            required = {'rotations.npy', 'root.npy', 'joints.npy',
                        'parents.npy', 'offsets.npy', 'fps.npy'}
            missing = required - set(archive.namelist())
            if missing:
                raise ValueError(f'archive missing members: {sorted(missing)}')
        meta = json.loads((path / 'meta.json').read_text(encoding='utf-8'))
        if not isinstance(meta, dict):
            raise ValueError('meta.json must contain an object')
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        warnings.warn(f'{path}: incomplete group will be rebuilt: {exc}',
                      stacklevel=3)
        return False
    return True


def account(written: int, errors: int, screened: int, partial: bool) -> None:
    """Fail when the takes written plus the takes lost do not equal the takes seen.

    Nothing is dropped silently. A gap here means a record vanished without a
    reason being recorded for it, which is a bug rather than a clean dataset.
    """
    if partial:
        return
    if written + errors != screened:
        raise ValueError(
            f'accounting does not close: {written} written + {errors} failed '
            f'!= {screened} screened. Every excluded record must appear in a '
            f'meta.json with its reason.'
        )


# ---------------------------------------------------------------------------
# Running a builder
# ---------------------------------------------------------------------------

def runnable_config(config_path: Path, workdir: Path) -> Path:
    """Return the original config or a temporary copy with translated paths."""
    import yaml

    config_path = Path(config_path)
    raw = config_path.read_bytes()
    declared = yaml.safe_load(raw.decode('utf-8'))

    roots = [str(v) for v in (declared.get('roots') or {}).values()]
    if not roots or any(Path(r).exists() for r in roots):
        return config_path

    translated = raw
    for wsl, tracked in _PATH_FORMS:
        translated = translated.replace(tracked, wsl)
    if translated == raw:
        return config_path

    moved = yaml.safe_load(translated.decode('utf-8'))
    if not any(Path(str(r)).exists() for r in (moved.get('roots') or {}).values()):
        return config_path                      # translation did not help either

    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / config_path.name
    out.write_bytes(translated)
    return out


def _natural(path: Path) -> tuple:
    """Sort group directories so '2' precedes '10'."""
    name = path.parent.name
    return (0, int(name), '') if name.isdigit() else (1, 0, name)


class _bench:
    """Use a builder's Benchmark if it passed one, otherwise do nothing."""

    def __init__(self, bench: Any, label: str, **fields: Any) -> None:
        self._ctx = None if bench is None else bench(label, **fields)

    def __enter__(self):
        return None if self._ctx is None else self._ctx.__enter__()

    def __exit__(self, *exc):
        return None if self._ctx is None else self._ctx.__exit__(*exc)
