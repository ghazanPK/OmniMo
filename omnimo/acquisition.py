"""Opt-in, publisher-pinned public archives. Importing and planning are offline."""

import hashlib
import http.client
import ntpath
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PureWindowsPath

from .catalog import CATALOG

# Publisher file table at https://zenodo.org/records/8127870 (raw BVH only).
_HOST = "zenodo.org"
_PATH = "/records/8127870/files/100STYLE.zip?download=1"
_MD5 = "3cf627852fd8192024c04a8d0ef49583"
_LIMIT = 1_700_000_000
_CHUNK = 1024 * 1024


class AcquisitionError(ValueError):
    """A diagnostic safe to return to an MCP client."""


def plan(name: str, dest: str | Path, *, extract=False, resume=False) -> dict:
    """Describe planned IO without probing the destination or the network."""
    spec = CATALOG[name]
    enabled = name == "100style" and spec["fetch"]
    data = {
        "id": name,
        "enabled": enabled,
        "destination": str(dest),
        "source": spec["source"],
        "requests": [],
        "extract": extract,
        "resume": resume,
    }
    if not enabled:
        return {**data, "manual": spec, "reason": "No pinned public archive for this adapter."}
    return {
        **data,
        "requests": [f"https://{_HOST}{_PATH}"],
        "record": spec["archive"],
        "file": "100STYLE.zip",
        "approximate_bytes": 1_500_000_000,
        "max_bytes": _LIMIT,
        "publisher_md5": _MD5,
        "max_extracted_bytes": 12_000_000_000 if extract else 0,
        "attribution": "Ian Mason, Sebastian Starke and Taku Komura (100STYLE)",
        "note": "Review publisher terms. Frame_Cuts.csv may need separate manual retrieval.",
    }


def _check_path(path: Path):
    for p in (*reversed(path.parents), path):
        if p.is_symlink() or p.is_junction():
            raise AcquisitionError("Use a destination without links or junctions.")


def _stream(part: Path, offset: int):
    # Direct TLS connection only. No redirects, login, cookies or proxy discovery.
    conn = http.client.HTTPSConnection(_HOST, timeout=60)
    try:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        conn.request("GET", _PATH, headers=headers)
        response = conn.getresponse()
        if response.status != (206 if offset else 200):
            raise AcquisitionError("Publisher refused the request or range. Check the record.")
        length = response.getheader("Content-Length", "")
        total = None
        if length:
            if not length.isdecimal() or not 0 < int(length) <= _LIMIT - offset:
                raise AcquisitionError("Unexpected archive length.")
            total = offset + int(length)
        if offset:
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.getheader("Content-Range", "")
            )
            if not match:
                raise AcquisitionError("Missing publisher range.")
            first, last, size = map(int, match.groups())
            if (
                first != offset
                or last != size - 1
                or not offset < size <= _LIMIT
                or total not in (None, size)
            ):
                raise AcquisitionError("Publisher returned an inconsistent range.")
            total = size
        if shutil.disk_usage(part.parent).free < (total or _LIMIT) - offset:
            raise AcquisitionError("Insufficient free space for the archive.")
        # A publisher error page or empty reply must not block a fresh retry.
        prefix = b"" if offset else response.read(4)
        if not offset and prefix != b"PK\x03\x04":
            raise AcquisitionError("Expected a ZIP archive. Check the publisher record.")
        with part.open("r+b" if offset else "xb") as out:
            if out.seek(0, 2) != offset:
                raise AcquisitionError("Partial file changed. Choose a fresh destination.")
            out.write(prefix)
            while total is None or out.tell() < total:
                block = response.read(min(_CHUNK, (total or _LIMIT + 1) - out.tell()))
                if not block:
                    if total is None:
                        break
                    raise AcquisitionError("Incomplete download. Retry with resume enabled.")
                if len(block) + out.tell() > _LIMIT:
                    raise AcquisitionError("Archive exceeds the size limit.")
                out.write(block)
    except (http.client.HTTPException, TimeoutError, ConnectionError) as exc:
        raise AcquisitionError(
            "Transfer interrupted. Check the publisher and partial file."
        ) from exc
    finally:
        conn.close()


def _unpack(archive: Path, target: Path) -> Path:
    """Copy only BVH and frame cuts into a fresh directory after preflight."""
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        if len(members) > 5000:
            raise AcquisitionError("Archive contains too many entries.")
        names: set[str] = set()
        selected = []
        roots = set()
        total = 0
        for item in members:
            name = item.orig_filename
            parts = name.removesuffix("/").split("/")
            mode = stat.S_IFMT(item.external_attr >> 16)
            if (
                len(parts) > 8
                or any(
                    part in ("", ".", "..")
                    or part.endswith((" ", "."))
                    or re.search(r'[<>:"/\\|?*\x00-\x1f]', part)
                    or (
                        ntpath.isreserved(part)
                        if hasattr(ntpath, "isreserved")
                        else PureWindowsPath(part).is_reserved()
                    )
                    for part in parts
                )
                or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
                or name.casefold() in names
                or item.flag_bits & 1
            ):
                raise AcquisitionError("Unsafe archive entry.")
            names.add(name.casefold())
            if item.is_dir() or any(s.startswith(".") or s == "__MACOSX" for s in parts):
                continue
            if name.lower().endswith(".bvh") and len(parts) >= 2:
                roots.add(Path(*parts[:-2]))
            elif parts[-1] != "Frame_Cuts.csv":
                continue
            total += item.file_size
            if item.file_size > 512_000_000 or total > 12_000_000_000:
                raise AcquisitionError("Archive exceeds extraction limits.")
            selected.append((item, Path(*parts)))
        if len(roots) != 1 or shutil.disk_usage(target.parent).free < total:
            raise AcquisitionError("Check archive layout and available disk space.")
        for item, rel in selected:
            dest = target / rel
            dest.parent.mkdir(exist_ok=True, parents=True)
            with z.open(item) as source, dest.open("xb") as out:
                shutil.copyfileobj(source, out, _CHUNK)
        return target / roots.pop()


def fetch(name: str, dest: str | Path, *, extract=False, resume=False) -> dict:
    """Fetch an explicitly selected archive into a new folder. Never build a tree."""
    info = plan(name, dest, extract=extract, resume=resume)
    if not info["enabled"]:
        raise AcquisitionError(
            f"Acquisition disabled. See omnimo datasets info {name} for manual access."
        )
    path = Path(dest)
    if ".." in path.parts or not path.name:
        raise AcquisitionError("Use a fresh destination without parent traversal.")
    _check_path(path)
    if path.exists():
        raise FileExistsError("Destination exists. Choose a new folder.")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.100STYLE.zip.part")
    _check_path(part)
    offset = 0
    if part.exists():
        if not resume:
            raise FileExistsError("Partial download exists. Resume or choose a new destination.")
        if not part.is_file() or part.stat().st_nlink != 1:
            raise AcquisitionError("Invalid partial file.")
        offset = part.stat().st_size
        if not 0 < offset <= _LIMIT:
            raise AcquisitionError("Check partial size or use a new destination.")
        with part.open("rb") as existing:
            if not b"PK\x03\x04".startswith(existing.read(4)):
                raise AcquisitionError("Partial file is not a ZIP. Choose a fresh destination.")

    def matches():
        with part.open("rb") as f:
            # Match the publisher's integrity metadata over TLS.
            return (
                hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
                == _MD5
            )

    if not offset or not matches():
        _stream(part, offset)
        if not matches():
            raise AcquisitionError(
                "Archive checksum mismatch. Discard the partial and check the record."
            )

    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "download"
        stage.mkdir()
        if extract:
            try:
                raw = _unpack(part, stage / "extracted")
            except zipfile.BadZipFile as exc:
                raise AcquisitionError("Invalid ZIP or CRC. Check the publisher archive.") from exc
            info["raw_root"] = str(path / raw.relative_to(stage))
            info["cuts_present"] = (raw / "Frame_Cuts.csv").is_file()
        if path.exists() or path.is_symlink():
            raise FileExistsError("Destination changed. Choose another folder.")
        archive = stage / info["file"]
        part.rename(archive)
        try:
            stage.rename(path)
        except OSError:
            archive.rename(part)
            raise
    return {**info, "verified": True, "bytes": (path / info["file"]).stat().st_size}
