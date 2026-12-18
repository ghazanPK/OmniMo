"""Read WAV format and duration from a RIFF header without decoding samples."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

# RIFF format tags seen in practice. Kept as data rather than a check, because
# nothing here decodes samples — the tag is reported, not enforced.
_FORMAT_TAGS = {1: 'pcm', 3: 'float', 6: 'a-law', 7: 'mu-law', 0xFFFE: 'extensible'}

# The fmt/data chunks sit within the first few hundred bytes of any normal
# WAV; 8 KB covers files carrying LIST/INFO metadata ahead of the audio.
_HEADER_BYTES = 8192


@dataclass(frozen=True)
class WavInfo:
    sample_rate:  int
    channels:     int
    bit_depth:    int
    format:       str
    num_samples:  int
    duration:     float

    @property
    def is_empty(self) -> bool:
        """True if the data chunk declares zero bytes."""
        return self.num_samples == 0


def wav_info(path: str | Path) -> WavInfo:
    """Read a WAV header. Does not decode audio.

    Raises
    ------
    ValueError
        If the RIFF structure is missing, which for this corpus means the
        file is truncated rather than a different format.
    """
    path = Path(path)
    with open(path, 'rb') as f:
        head = f.read(_HEADER_BYTES)

    fmt_at = head.find(b'fmt ')
    data_at = head.find(b'data')
    if fmt_at < 0 or data_at < 0:
        raise ValueError(f'{path.name}: no RIFF fmt/data chunk in the first '
                         f'{_HEADER_BYTES} bytes — truncated or not a WAV.')

    tag, channels, rate, _, _, bits = struct.unpack('<HHIIHH', head[fmt_at + 8:fmt_at + 24])
    data_bytes = struct.unpack('<I', head[data_at + 4:data_at + 8])[0]

    frame_bytes = channels * max(bits, 1) // 8
    num_samples = data_bytes // frame_bytes if frame_bytes else 0

    return WavInfo(
        sample_rate=rate,
        channels=channels,
        bit_depth=bits,
        format=_FORMAT_TAGS.get(tag, f'tag{tag}'),
        num_samples=num_samples,
        duration=num_samples / rate if rate else 0.0,
    )
