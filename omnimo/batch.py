"""Deterministic local file batches, independent of dataset recipes."""
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
import hashlib
import json

from . import MotionClip, load
from .convert import protect


def files(folder: str | Path) -> list[Path]:
    root = Path(folder).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError("Choose a directory containing BVH or .omni clips.")
    paths = sorted(p for p in root.rglob("*")
                   if p.suffix.lower() in (".bvh",".omni") and p.is_file()
                   and not p.name.startswith("._") and "__MACOSX" not in p.parts)
    if any(p.is_symlink() or not p.resolve().is_relative_to(root) for p in paths):
        raise ValueError("Remove input links before processing.")
    if not paths:
        raise ValueError("No motion files found. Check the folder and file extensions.")
    return paths


def windows(folder: str | Path, window: int, stride: int = 1) -> Iterator[MotionClip]:
    """Yield complete windows, one source file in memory, never spanning files."""
    if min(window,stride)<1:
        raise ValueError("Window length and stride must be positive.")
    for path in files(folder):
        clip = load(path)
        for start in range(0,len(clip)-window+1,stride):
            yield clip[start:start+window]


def previews(folder: str | Path, out: str | Path, *, resume: bool = False,
             progress: Callable[[int,int],Any] | None = None) -> dict:
    """Write numbered previews. Return False from progress to stop between clips."""
    paths = files(folder)
    dest = protect(folder,out)
    if dest.exists() and not resume:
        raise FileExistsError("Choose a new directory or resume the same batch.")
    dest.mkdir(parents=True,exist_ok=resume)
    result: dict[str, Any] = {"written":0,"skipped":0,"total":len(paths),"cancelled":False,"path":str(dest)}
    for i,path in enumerate(paths):
        if progress and progress(i,len(paths)) is False:
            result["cancelled"]=True
            break
        page = dest/f"{i:06}.html"
        stamp = page.with_suffix(".json")
        with path.open("rb") as f:
            digest = hashlib.file_digest(f,"sha256").hexdigest()
        if resume and page.is_file() and stamp.is_file() and not (page.is_symlink() or stamp.is_symlink()):
            state = json.loads(stamp.read_text())
            if state==[digest,hashlib.sha256(page.read_bytes()).hexdigest()]:
                result["skipped"]+=1
                continue
        if page.exists() or stamp.exists() or page.is_symlink() or stamp.is_symlink():
            raise FileExistsError("Batch changed or incomplete. Use a new destination.")
        load(path).preview(page)
        with stamp.open("x") as f:
            json.dump([digest,hashlib.sha256(page.read_bytes()).hexdigest()],f)
        result["written"]+=1
    return result
