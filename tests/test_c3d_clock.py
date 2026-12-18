import struct

import pytest

from omnimo.parsers.c3d_clock import read_c3d_clock


def write_clock(path, frames=9, fps=120.0, header_frames=None, header_fps=None, processor=84):
    def record(name, group, payload):
        encoded = name.encode("ascii")
        return (
            struct.pack("bb", len(encoded), group)
            + encoded
            + struct.pack("<h", 2 + len(payload))
            + payload
        )

    header = bytearray(512)
    header[0:2] = bytes([2, 80])
    struct.pack_into("<HH", header, 6, 1, frames if header_frames is None else header_frames)
    struct.pack_into("<f", header, 20, fps if header_fps is None else header_fps)
    params = bytes([0, 0, 1, processor]) + record("POINT", -1, b"\0")
    params += record("FRAMES", 1, bytes([2, 0]) + struct.pack("<H", frames) + b"\0")
    params += record("RATE", 1, bytes([4, 0]) + struct.pack("<f", fps) + b"\0") + b"\0\0"
    path.write_bytes(header + params.ljust(512, b"\0"))


def test_authoritative_point_clock_and_fingerprints(tmp_path):
    path = tmp_path / "capture.c3d"
    write_clock(path)
    clock = read_c3d_clock(path)
    assert clock.fps == 120 and clock.frames == 9
    assert len(clock.header_sha256) == len(clock.parameters_sha256) == 64
    assert clock.source_path == str(path.resolve())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"header_frames": 10}, "FRAMES disagrees"),
        ({"header_fps": 60.0}, "RATE disagrees"),
        ({"processor": 85}, "processor"),
        ({"fps": float("nan")}, "clock values"),
        ({"frames": 0}, "clock values"),
    ],
)
def test_unverified_c3d_clock_refused(tmp_path, kwargs, message):
    path = tmp_path / "capture.c3d"
    write_clock(path, **kwargs)
    with pytest.raises(ValueError, match=message):
        read_c3d_clock(path)


def test_truncated_parameters_refused(tmp_path):
    path = tmp_path / "capture.c3d"
    write_clock(path)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        read_c3d_clock(path)
