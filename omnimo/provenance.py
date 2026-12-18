"""Record the sources used to produce a processed tree.

The source hash includes local edits. The Git revision and tracked-file
status provide additional context when the library runs from a checkout.
"""
from __future__ import annotations

import hashlib
import subprocess
from functools import cache
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
_REPO = _PACKAGE.parent

# Hash all Python and YAML resources under the package root.
_HASHED_SUFFIXES = ('.py', '.yaml', '.json')


def _source_bytes(path: Path) -> bytes:
    """Normalize line endings so equivalent checkouts have matching hashes."""
    return path.read_bytes().replace(b'\r\n', b'\n')


def _hash_tree(root: Path) -> str:
    """SHA-256 over every source file under `root`, path and content."""
    digest = hashlib.sha256()
    files = sorted(
        p for p in root.rglob('*')
        if p.is_file() and p.suffix in _HASHED_SUFFIXES
    )
    for path in files:
        # Use a platform-independent path relative to the package.
        rel = path.relative_to(root).as_posix()
        digest.update(rel.encode('utf-8'))
        digest.update(b'\0')
        digest.update(_source_bytes(path))
        digest.update(b'\0')
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    """Run git in the repo, or return None if that is not possible."""
    if not (_REPO / ".git").is_dir() or not (_REPO / "pyproject.toml").is_file():
        return None
    try:
        out = subprocess.run(
            ('git', '--no-optional-locks', '-C', str(_REPO), *args),
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):       # no git, no repo, hung
        return None
    return out.stdout.strip() if out.returncode == 0 else None


@cache
def _library_stamp() -> tuple[str, str | None, bool | None]:
    """The three values that do not depend on which builder is running."""
    commit = _git('rev-parse', '--short', 'HEAD')
    # Inspect tracked files across the repository, including builder changes.
    # Skip untracked files to bound the time spent scanning a large checkout.
    status = _git('status', '--porcelain', '--untracked-files=no')
    dirty = None if status is None else bool(status)
    return _hash_tree(_PACKAGE), commit, dirty


def build_stamp(builder: str | Path | None = None) -> dict:
    """Describe the code running right now, for writing into an artefact.

    Pass `builder=__file__` from a build script: the library and the script
    that drives it both determine the output, and hashing them separately says
    which of the two moved.

    Returns a plain dict so it can be dropped into JSON, or into a config dict
    handed to worker processes -- compute it once in `main()` rather than once
    per worker, or a file edited mid-build would leave groups disagreeing.
    """
    from omnimo import __version__

    code_sha256, commit, dirty = _library_stamp()
    stamp = {
        'omnimo_version': __version__,
        'git_commit': commit,
        'git_dirty': dirty,
        'code_sha256': code_sha256,
    }
    if builder is not None:
        path = Path(builder).resolve()
        stamp['builder'] = path.name
        stamp['builder_sha256'] = hashlib.sha256(_source_bytes(path)).hexdigest()
    return stamp


def stamp_from_group_metas(metas: list[dict]) -> dict | None:
    """The stamp a tree already carries, read back from its groups.

    Keep the original build identity when resummarizing an existing tree.
    Resumed builds can contain groups produced by different versions.
    Return None if the input groups have no provenance records.
    """
    stamps = [m.get('built_by') for m in metas]
    known = [s for s in stamps if s]
    if not known:
        return None
    if len(known) == len(stamps) and all(s == known[0] for s in known):
        return known[0]
    return {
        'mixed': True,
        'note': 'groups were not all built by the same code',
        'code_sha256': sorted({(s or {}).get('code_sha256') for s in stamps},
                              key=lambda v: (v is None, v)),
    }
