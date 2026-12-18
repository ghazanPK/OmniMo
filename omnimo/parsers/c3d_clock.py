"""Read verified Intel C3D POINT clocks; this is not a marker-data decoder."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class C3DClock:
    fps: float
    frames: int
    source_path: str
    header_sha256: str
    parameters_sha256: str
    method: str = "POINT:RATE/FRAMES with matching header copies"


def _point_parameters(data: bytes) -> dict[str, tuple[int, bytes]]:
    """Parse bounded standard parameter records; keep only the POINT scalars."""
    groups: dict[int, str] = {}
    entries: list[tuple[int, str, int, bytes]] = []
    cursor = 4
    while cursor + 2 <= len(data):
        length, group = struct.unpack_from("bb", data, cursor)
        if not length or not group:
            break
        pointer = cursor + 2 + abs(length)
        if pointer + 2 > len(data):
            raise ValueError("Truncated C3D parameter name")
        name = data[cursor + 2 : pointer].decode("ascii").upper()
        jump = struct.unpack_from("<h", data, pointer)[0]
        end = pointer + jump if jump else len(data)
        if jump < 0 or end > len(data) or end < pointer + 2:
            raise ValueError("Invalid C3D parameter record offset")
        payload = pointer + 2
        if group < 0:
            if -group in groups:
                raise ValueError("Duplicate C3D parameter group")
            groups[-group] = name
        else:
            if payload + 2 > end:
                raise ValueError("Truncated C3D parameter type")
            kind, ndims = struct.unpack_from("bB", data, payload)
            start = payload + 2 + ndims
            if kind not in (-1, 1, 2, 4) or start > end:
                raise ValueError("Unsupported C3D parameter type/dimensions")
            count = math.prod(data[payload + 2 : start])
            stop = start + count * abs(kind)
            if stop > end:
                raise ValueError("Truncated C3D parameter values")
            if name in ("RATE", "FRAMES", "LONG_FRAMES"):
                entries.append((group, name, kind, data[start:stop]))
        if not jump:
            break
        cursor = end
    result = {}
    for group, name, kind, value in entries:
        if groups.get(group) == "POINT":
            if name in result:
                raise ValueError("Duplicate C3D POINT clock parameter")
            result[name] = (kind, value)
    return result


def read_c3d_clock(path: str | Path) -> C3DClock:
    """Require authoritative POINT scalars and consistent header copies.

    Only Intel processor 84 is supported here (the complete audited KIT-ML
    source). DEC/MIPS and extended frame-count schemes fail explicitly.
    Header first/last alone describe a raw-field range, not a general frame
    count. No marker payload is decoded or declared healthy by this function.
    """
    path = Path(path)
    with path.open("rb") as handle:
        header = handle.read(512)
        if len(header) != 512 or header[1] != 80 or header[0] < 2:
            raise ValueError("Invalid or truncated C3D header")
        handle.seek((header[0] - 1) * 512)
        prefix = handle.read(4)
        if len(prefix) != 4 or not prefix[2]:
            raise ValueError("Invalid C3D parameter section")
        if prefix[3] != 84:
            raise ValueError(f"Unsupported C3D processor {prefix[3]}; expected Intel 84")
        handle.seek((header[0] - 1) * 512)
        data = handle.read(prefix[2] * 512)
    if len(data) != prefix[2] * 512:
        raise ValueError("Truncated C3D parameter section")
    values = _point_parameters(data)
    if "FRAMES" not in values or "RATE" not in values or "LONG_FRAMES" in values:
        raise ValueError(
            "C3D needs standard POINT:FRAMES and POINT:RATE; extended clocks unsupported"
        )
    kind, value = values["FRAMES"]
    if kind == 2 and len(value) == 2:
        frames_value = float(struct.unpack("<H", value)[0])
    elif kind == 4 and len(value) == 4:
        frames_value = float(struct.unpack("<f", value)[0])
    else:
        raise ValueError("C3D POINT:FRAMES must be a scalar integer or float")
    kind, value = values["RATE"]
    if kind != 4 or len(value) != 4:
        raise ValueError("C3D POINT:RATE must be a scalar float")
    fps = float(struct.unpack("<f", value)[0])
    if (
        not math.isfinite(frames_value)
        or not frames_value.is_integer()
        or not 0 < frames_value < 65535
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("Invalid C3D POINT clock values")
    frames = int(frames_value)
    first, last = struct.unpack_from("<HH", header, 6)
    header_fps = struct.unpack_from("<f", header, 20)[0]
    if last < first or last - first + 1 != frames:
        raise ValueError("C3D POINT:FRAMES disagrees with header raw-field range")
    if not math.isclose(fps, header_fps, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("C3D POINT:RATE disagrees with header rate")
    return C3DClock(
        fps,
        frames,
        str(path.resolve()),
        hashlib.sha256(header).hexdigest(),
        hashlib.sha256(data).hexdigest(),
    )
