"""Optional PyTorch adapter for memory-mapped motion windows.

Torch is loaded on demand. Supply fitted transformations when sharing
training statistics across splits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from omnimo.datasets.windows import WindowIndex

# The fields a window can carry without a pipeline, and where each comes from.
# Both are views on the group's memory map until the tensor is made.
_SOURCES = {
    'rotations': lambda index, i: index.rotations(i),   # (W, J, 6) float32
    'root':      lambda index, i: index.root(i),        # (W, 3)    float32 metres
}


class MotionWindows:
    """A `torch.utils.data.Dataset` of fixed-length windows over a corpus.

    Parameters
    ----------
    index : a `WindowIndex`, which already encodes the split, the groups and
        the rule that no window crosses a take boundary or a `need_cut` span.
    pipeline : an `omnimo.pipeline.Pipeline` applied per window. Pass it
        already fitted — `transform` is called, never `fit_transform`, because
        fitting inside `__getitem__` would refit once per sample and, in a
        DataLoader with workers, fit each worker to a different subset.
    standardize : a fitted `Standardizer`, applied to the pipeline's array
        output. Passed in rather than fitted here so that reusing the training
        split's statistics on validation is the default path and leakage is the
        effortful one.
    include : which raw fields to return when no pipeline is given.

    Example
    -------
    >>> ds = load_dataset('beat', split='train')
    >>> td = ds.to_torch(window=64, stride=8)
    >>> loader = DataLoader(td, batch_size=32, shuffle=True, num_workers=4)
    >>> batch = next(iter(loader))
    >>> batch['rotations'].shape
    torch.Size([32, 64, 52, 6])
    """

    def __init__(
        self,
        index:       WindowIndex,
        *,
        pipeline:    Any = None,
        standardize: Any = None,
        include:     tuple[str, ...] = ('rotations', 'root'),
    ) -> None:
        # Imported for its side effect: fail here, with torch's own clear
        # message, rather than three layers down inside a DataLoader.
        import torch.utils.data  # noqa: F401

        unknown = set(include) - set(_SOURCES)
        if unknown:
            raise ValueError(
                f'Unknown field(s) {sorted(unknown)}. `include` may name any of '
                f'{sorted(_SOURCES)}; anything else is what `pipeline` is for.'
            )

        self.index       = index
        self.pipeline    = pipeline
        self.standardize = standardize
        self.include     = include

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        take, start, stop = self.index[i]

        if self.pipeline is None:
            sample = {name: _SOURCES[name](self.index, i) for name in self.include}
        else:
            # transform, not fit_transform — see the class docstring.
            array = self.pipeline.transform([self.index.clip(i)])[0]
            if self.standardize is not None:
                array = self.standardize.transform([array])[0]
            sample = {'motion': array}

        tensors = {name: _as_tensor(value) for name, value in sample.items()}

        # Provenance travels with the sample, so a bad prediction can be traced
        # back to a moment in a named file rather than to a row number.
        tensors['group'] = take.group.id
        tensors['take']  = take.id
        tensors['start'] = start
        tensors['stop']  = stop
        return tensors

    def __repr__(self) -> str:
        return (f'MotionWindows({len(self):,} windows, '
                f'window={self.index.window}, stride={self.index.stride}, '
                f'pipeline={"yes" if self.pipeline else "none"})')


def _as_tensor(value: np.ndarray) -> Any:
    """float32 tensor holding its own copy of the window.

    The copy is the point and it has to be unconditional. The source is a slice
    of a read-only memory map, and `torch.from_numpy` wraps the buffer it is
    given rather than duplicating it — so a tensor made from the mapping keeps a
    reference into it for its whole life, across the worker boundary where the
    mapping is not the same file object, and torch warns that the result is
    non-writable because the mapping is.

    `np.ascontiguousarray` was the first thing here and is not enough: on an
    already-contiguous float32 slice, which is the common case, it returns the
    input untouched. `np.array` copies by default.
    """
    import torch

    return torch.from_numpy(np.array(value, dtype=np.float32, order='C'))
