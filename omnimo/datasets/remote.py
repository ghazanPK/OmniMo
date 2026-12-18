"""Compare local source files against a public Hugging Face listing.

Supply an existing manifest to audit offline. No credentials are discovered
from environment variables or local token files.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HF_API = "https://huggingface.co/api"

# The tree endpoint pages at 1000 entries and advertises the next page in a
# `Link:` header, RFC 5988 style. One repo here is 11,674 files, so paging is
# not optional.
_LINK_NEXT = re.compile(r'<([^>]+)>;\s*rel="next"')


def is_corpus_path(path: str) -> bool:
    """Is this path corpus content, rather than plumbing beside it?

    Applied to **both** sides of the diff, because a filter applied to one side
    manufactures a difference — and once more in `audit_raw`, where a manifest
    supplied through `remote=` meets the local side without having passed
    through `repo_manifest` at all. Locally, `hf download --local-dir` keeps resume
    state in `.cache/`, which would otherwise show up as thousands of files the
    publisher does not ship. Remotely, every HF repo carries a `.gitattributes`
    for its LFS rules, so a corpus audited at the repo root (`hf_prefix: ""`)
    would report one permanently missing file — a gate that can never pass is
    worse than no gate.
    """
    return not any(part.startswith(".") for part in path.split("/"))


def _get(url: str, token: str | None) -> tuple[object, str | None]:
    """One GET. Returns (parsed body, next page URL or None)."""
    req = urllib.request.Request(url, headers={"User-Agent": "omnimo"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        link = resp.headers.get("Link", "") or ""
    m = _LINK_NEXT.search(link)
    return body, (m.group(1) if m else None)


def repo_manifest(
    repo_id: str,
    repo_type: str = "dataset",
    revision: str = "main",
    token: str | None = None,
) -> dict[str, int]:
    """Every file in a Hugging Face repo -> its size in bytes.

    Directories are dropped; only leaves are returned, keyed by their path
    relative to the repo root.
    """
    kind = {"dataset": "datasets", "model": "models", "space": "spaces"}[repo_type]
    url: str | None = (
        f"{HF_API}/{kind}/{repo_id}/tree/{revision}?recursive=true&limit=1000"
    )

    files: dict[str, int] = {}
    while url:
        try:
            body, url = _get(url, token)
        except urllib.error.HTTPError as e:
            raise RuntimeError(
                f"{repo_id}: HTTP {e.code} listing {revision}. "
                f"{'A token is needed for gated repos.' if e.code in (401, 403) else ''}"
            ) from e
        if not isinstance(body, list):
            raise RuntimeError(f"{repo_id}: unexpected listing body {str(body)[:200]}")
        for entry in body:
            if not (isinstance(entry, dict) and entry.get("type") == "file"):
                continue
            path = entry["path"]
            if is_corpus_path(path):
                files[path] = int(entry.get("size") or 0)
    return files


def local_manifest(root: str | Path) -> dict[str, int]:
    """Every file under `root` -> its size in bytes, keyed relative to `root`.

    Filtered by `is_corpus_path`, the same rule `repo_manifest` applies.
    """
    root = Path(root)
    out: dict[str, int] = {}
    if not root.exists():
        return out
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if is_corpus_path(rel):
            out[rel] = p.stat().st_size
    return out


@dataclass
class RawAudit:
    """What a remote corpus ships, against what this machine holds."""

    repo_id: str
    prefix: str
    root: Path
    missing: dict[str, int] = field(default_factory=dict)   # path -> bytes
    mismatched: dict[str, tuple[int, int]] = field(default_factory=dict)  # -> (local, remote)
    present: int = 0
    expected: int = 0
    # Every remote path under the prefix, kept so `by_directory` can report a
    # missing count against the directory's true size rather than against the
    # subset that happens to be absent.
    remote_paths: list[str] = field(default_factory=list, repr=False)

    @property
    def complete(self) -> bool:
        return not self.missing and not self.mismatched

    @property
    def missing_bytes(self) -> int:
        return sum(self.missing.values())

    def by_directory(self) -> dict[str, tuple[int, int, int]]:
        """Group missing files by top-level directory."""
        miss: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for path, size in self.missing.items():
            head = path.split("/")[0] if "/" in path else "(root)"
            miss[head][0] += 1
            miss[head][1] += size
        totals: dict[str, int] = defaultdict(int)
        for path in self.remote_paths:
            head = path.split("/")[0] if "/" in path else "(root)"
            totals[head] += 1
        return {k: (v[0], v[1], totals[k]) for k, v in sorted(miss.items())}

    def report(self) -> str:
        lines = [
            f"{self.repo_id}  {self.prefix or '(whole repo)'}",
            f"  local root : {self.root}",
            f"  files      : {self.present} of {self.expected} present",
        ]
        if self.complete:
            lines.append("  COMPLETE")
            return "\n".join(lines)

        lines.append(f"  MISSING    : {len(self.missing)} files, "
                     f"{self.missing_bytes / 1e9:.2f} GB")
        for name, (n, b, total) in self.by_directory().items():
            lines.append(f"     {name:22s} {n:6d} of {total:6d} missing  "
                         f"{b / 1e9:7.2f} GB")
        if self.mismatched:
            lines.append(f"  WRONG SIZE : {len(self.mismatched)} files "
                         f"(truncated or partially written)")
            for path, (loc, rem) in list(self.mismatched.items())[:5]:
                lines.append(f"     {path}  local {loc} vs remote {rem}")
        return "\n".join(lines)


def audit_raw(
    repo_id: str,
    prefix: str,
    root: str | Path,
    repo_type: str = "dataset",
    revision: str = "main",
    token: str | None = None,
    check_sizes: bool = True,
    remote: dict[str, int] | None = None,
) -> RawAudit:
    """Compare a remote subtree against a local directory.

    Pass remote to use a supplied manifest without making any network requests.
    """
    root = Path(root)
    if remote is None:
        remote = repo_manifest(repo_id, repo_type, revision, token)
    local = local_manifest(root)

    # Asked again here, and about the path *below* the prefix. Again, because a
    # manifest supplied through `remote=` has not been through `repo_manifest`
    # and the diff is the one place every path passes. Below the prefix,
    # because the local side asks about paths relative to `root` — a corpus
    # that happens to live under a dot-directory is still a corpus.
    wanted: dict[str, int] = {}
    for path, size in remote.items():
        if not path.startswith(prefix):
            continue
        rel = path[len(prefix):]
        if not is_corpus_path(rel):
            continue
        wanted[rel] = size
    if not wanted:
        raise RuntimeError(
            f"{repo_id}: prefix {prefix!r} matched none of its {len(remote)} files"
        )

    audit = RawAudit(repo_id=repo_id, prefix=prefix, root=root, expected=len(wanted))
    audit.remote_paths = list(wanted)
    for rel, size in wanted.items():
        have = local.get(rel)
        if have is None:
            audit.missing[rel] = size
        else:
            audit.present += 1
            # A remote size of 0 means the listing did not carry one; do not
            # invent a mismatch from a missing fact.
            if check_sizes and size and have != size:
                audit.mismatched[rel] = (have, size)
    return audit
