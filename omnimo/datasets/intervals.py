"""Convert clock intervals to half-open frame spans with explicit rounding."""

from __future__ import annotations

import math
from typing import Literal

Rounding = Literal['round', 'outward']


def seconds_to_frames(
    start:      float,
    end:        float,
    fps:        float,
    num_frames: int,
    rounding:   Rounding = 'round',
    min_length: int = 1,
    clamp:      bool = True,
) -> tuple[int, int] | None:
    """Convert a `[start, end)` span in seconds to a half-open frame range.

    Parameters
    ----------
    start, end : span in seconds, relative to the start of the take.
    fps : frame rate of the motion the indices will address.
    num_frames : length of that motion, used for clamping.
    rounding, min_length, clamp : see the module docstring.

    Returns
    -------
    `(frame_start, frame_end)` with `0 <= frame_start < frame_end <= num_frames`,
    or None when the span lies entirely outside the motion and cannot be
    represented. Callers are expected to count the Nones rather than ignore
    them — a systematic pattern of them means the two clocks disagree.

    Example
    -------
    >>> seconds_to_frames(1.58, 1.81, fps=30, num_frames=1710)
    (47, 54)
    """
    if end < start:
        start, end = end, start

    if rounding == 'round':
        frame_start = int(round(start * fps))
        frame_end   = int(round(end * fps))
    elif rounding == 'outward':
        frame_start = int(math.floor(start * fps))
        frame_end   = int(math.ceil(end * fps))
    else:
        raise ValueError(f"rounding must be 'round' or 'outward', got {rounding!r}")

    if num_frames <= 0:
        return None

    if clamp:
        frame_start = max(0, min(frame_start, num_frames))
        frame_end   = max(0, min(frame_end, num_frames))
    elif frame_start < 0 or frame_end > num_frames:
        return None

    # Widen a sub-frame span rather than let it collapse. Prefer to grow
    # forward; if that would run past the end, grow backward instead, so a
    # label on the final frame survives.
    if frame_end - frame_start < min_length:
        frame_end = frame_start + min_length
        if frame_end > num_frames:
            frame_end = num_frames
            frame_start = max(0, frame_end - min_length)

    if frame_end <= frame_start:
        return None
    return frame_start, frame_end


def convert_spans(
    spans:      list[tuple[float, float, dict]],
    fps:        float,
    num_frames: int,
    **options,
) -> tuple[list[dict], int]:
    """Convert many spans at once, carrying each one's payload through.

    Parameters
    ----------
    spans : `(start_seconds, end_seconds, payload)` triples. The payload is
        copied into the result with `frame_start` / `frame_end` added, so
        callers keep whatever fields the annotation had.
    fps, num_frames, options : passed to `seconds_to_frames`.

    Returns
    -------
    `(converted, dropped)` — the spans that landed inside the motion, and a
    count of those that did not. The count is returned rather than logged so
    the builder can record it per take and fail a run that loses too much.
    """
    converted: list[dict] = []
    dropped = 0

    for start, end, payload in spans:
        frames = seconds_to_frames(start, end, fps, num_frames, **options)
        if frames is None:
            dropped += 1
            continue
        converted.append({**payload, 'frame_start': frames[0], 'frame_end': frames[1]})

    return converted, dropped
