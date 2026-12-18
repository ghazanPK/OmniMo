from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from omnimo.datasets.tree import Dataset, load_dataset
from omnimo.pipeline.transforms import Pipeline, RepresentationConverter
from omnimo.provenance import build_stamp
from tests.test_tree import write_tree

torch = pytest.importorskip('torch', reason='torch is an optional extra')


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return load_dataset(write_tree(tmp_path, stamp=build_stamp()))


def test_yields_named_tensors(ds: Dataset) -> None:
    sample = ds.to_torch(window=4, stride=1)[0]

    assert sample['rotations'].shape == (4, 3, 6)
    assert sample['root'].shape == (4, 3)
    assert sample['rotations'].dtype == torch.float32
    assert sample['group'] == '1'
    assert sample['take'] == 'a_0'
    assert (sample['start'], sample['stop']) == (5, 9)


def test_length_matches_the_index(ds: Dataset) -> None:
    assert len(ds.to_torch(window=4, stride=1)) == len(ds.windows(4, 1))


def test_values_match_the_numpy_path(ds: Dataset) -> None:
    """The adapter must not become a second implementation."""
    index = ds.windows(window=4, stride=1)
    sample = ds.to_torch(window=4, stride=1)[3]
    assert np.array_equal(sample['rotations'].numpy(),
                          np.asarray(index.rotations(3)))


def test_through_a_pipeline(ds: Dataset) -> None:
    pipeline = Pipeline([('repr', RepresentationConverter('sixd', layout='T_flat'))])
    sample = ds.to_torch(window=4, stride=1, pipeline=pipeline)[0]
    assert sample['motion'].shape == (4, 3 * 6 + 3 * 3)


def test_applies_standardisation(ds: Dataset) -> None:
    pipeline = Pipeline([('repr', RepresentationConverter('sixd', layout='T_flat'))])
    stats = ds.fit_standardizer(window=4, stride=4, pipeline=pipeline)

    plain  = ds.to_torch(window=4, stride=1, pipeline=pipeline)[0]['motion']
    normed = ds.to_torch(window=4, stride=1, pipeline=pipeline,
                         standardize=stats)[0]['motion']

    assert not torch.allclose(plain, normed)
    expected = (plain.numpy() - stats.mean_) / np.maximum(stats.std_, stats.eps)
    assert np.allclose(normed.numpy(), expected, atol=1e-5)


def test_rejects_an_unknown_field(ds: Dataset) -> None:
    with pytest.raises(ValueError, match='Unknown field'):
        ds.to_torch(window=4, stride=1, include=('positions',))


def test_batches_collate(ds: Dataset) -> None:
    """The end-to-end shape a training loop actually sees."""
    from torch.utils.data import DataLoader

    loader = DataLoader(ds.to_torch(window=4, stride=1), batch_size=3)
    batch = next(iter(loader))
    assert batch['rotations'].shape == (3, 4, 3, 6)
    assert len(batch['group']) == 3


def test_workers_do_not_ship_the_corpus(ds: Dataset) -> None:
    from torch.utils.data import DataLoader

    _ = ds.group('1').rotations
    loader = DataLoader(ds.to_torch(window=4, stride=1), batch_size=2,
                        num_workers=2)
    batches = list(loader)
    assert sum(len(b['group']) for b in batches) == len(ds.windows(4, 1))


def test_tensors_do_not_hold_the_memory_map(ds: Dataset) -> None:
    index  = ds.windows(window=4, stride=1)
    source = index.rotations(0)
    sample = ds.to_torch(window=4, stride=1)[0]

    assert np.array_equal(sample['rotations'].numpy(), np.asarray(source))
    assert not np.shares_memory(sample['rotations'].numpy(), source)
    assert sample['rotations'].numpy().flags.writeable
