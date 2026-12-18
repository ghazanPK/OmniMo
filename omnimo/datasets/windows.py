"""Index fixed-length motion windows without loading the motion arrays.

Boundaries respect selected takes, splits and excluded spans. Windows use
take-local, half-open frame indices for direct access to mapped arrays.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:                                   # avoid a circular import
    from omnimo.core.clip import MotionClip
    from omnimo.datasets.tree import Dataset, Take


class WindowIndex:
    """Every fixed-length window a dataset can yield, as three int32 arrays.

    A row is `(group_idx, take_idx, start)` where `start` is **take-local** —
    the same space as `take.rotations` and `take.words`, so a window's frame
    numbers mean the same thing as every annotation it might carry.

    Parameters
    ----------
    dataset : the `Dataset` to index. Held by reference; the index is a view of
        the tree's structure, not a copy of it.
    window : frames per window.
    stride : frames between consecutive window starts.
    partial : keep a trailing window shorter than `window` where a segment does
        not divide evenly. Off by default, because a short tensor in a batch is
        a crash at collate time rather than a warning.

    Example
    -------
    >>> index = WindowIndex(ds, window=64, stride=8)
    >>> len(index)
    759_612
    >>> take, start, stop = index[0]
    >>> take.rotations[start:stop].shape
    (64, 52, 6)
    """

    def __init__(
        self,
        dataset: Dataset,
        window:  int,
        stride:  int = 1,
        partial: bool = False,
    ) -> None:
        if window < 1:
            raise ValueError(f'window must be >= 1, got {window}')
        if stride < 1:
            raise ValueError(f'stride must be >= 1, got {stride}')

        self.dataset = dataset
        self.window  = window
        self.stride  = stride
        self.partial = partial

        groups, takes, starts, stops = [], [], [], []
        skipped_segments = 0

        for g, group in enumerate(dataset.groups):
            for t, take in enumerate(group.takes):
                for seg_start, seg_end in take.segments():
                    begins = _window_starts(
                        seg_start, seg_end, window, stride, partial
                    )
                    if len(begins) == 0:
                        skipped_segments += 1
                        continue
                    groups.append(np.full(len(begins), g, dtype=np.int32))
                    takes.append(np.full(len(begins), t, dtype=np.int32))
                    starts.append(begins)
                    stops.append(np.minimum(begins + window, seg_end))

        self.group_idx = _concat(groups)
        self.take_idx  = _concat(takes)
        self.start     = _concat(starts)
        self.stop      = _concat(stops)

        # Reported, never silent: a corpus of 30-frame gestures windowed at 64
        # yields nothing at all, and "0 windows" with no reason is the kind of
        # result people spend an afternoon on.
        self.skipped_segments = skipped_segments

    # -- access --------------------------------------------------------

    def __len__(self) -> int:
        return len(self.start)

    def __getitem__(self, i: int) -> tuple[Take, int, int]:
        """`(take, start, stop)` — take-local, half-open, ready to slice."""
        take = self.dataset.groups[self.group_idx[i]].takes[self.take_idx[i]]
        return take, int(self.start[i]), int(self.stop[i])

    def __iter__(self) -> Iterator[tuple[Take, int, int]]:
        for i in range(len(self)):
            yield self[i]

    # -- arrays --------------------------------------------------------

    def rotations(self, i: int) -> np.ndarray:
        """(W, J, 6) float32 — a view on the group's memory map."""
        take, a, b = self[i]
        return take.rotations[a:b]

    def root(self, i: int) -> np.ndarray:
        """(W, 3) float32 world metres — a view on the group's memory map."""
        take, a, b = self[i]
        return take.root[a:b]

    def clip(self, i: int) -> MotionClip:
        """Build a MotionClip by applying forward kinematics to this window only."""
        take, a, b = self[i]
        return take.clip(a, b)

    # -- reporting -----------------------------------------------------

    def counts_per_group(self) -> dict[str, int]:
        """Return the number of indexed windows per group for sampling diagnostics."""
        counts = np.bincount(self.group_idx, minlength=len(self.dataset.groups))
        return {group.id: int(n)
                for group, n in zip(self.dataset.groups, counts)}

    @property
    def frames(self) -> int:
        """Total frames covered, counting overlap once per window."""
        return int((self.stop - self.start).sum())

    def __repr__(self) -> str:
        return (f'WindowIndex({len(self):,} windows, window={self.window}, '
                f'stride={self.stride}, over {self.dataset!r})')


def _window_starts(
    seg_start: int,
    seg_end:   int,
    window:    int,
    stride:    int,
    partial:   bool,
) -> np.ndarray:
    """Generate frame starts using integer arithmetic to avoid rounding drift."""
    length = seg_end - seg_start
    if length <= 0:
        return np.empty(0, dtype=np.int32)

    if length >= window:
        count = (length - window) // stride + 1
    elif partial:
        count = 1
    else:
        return np.empty(0, dtype=np.int32)

    return (seg_start + np.arange(count, dtype=np.int32) * stride).astype(np.int32)


def _concat(parts: list[np.ndarray]) -> np.ndarray:
    return (np.concatenate(parts) if parts
            else np.empty(0, dtype=np.int32))
