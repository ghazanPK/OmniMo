from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from omnimo.datasets.tree import Dataset, load_dataset
from omnimo.datasets.windows import _window_starts
from omnimo.pipeline.transforms import (
    Pipeline,
    RepresentationConverter,
    Standardizer,
)
from omnimo.provenance import build_stamp
from tests.test_tree import write_tree


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    return write_tree(tmp_path, stamp=build_stamp())


@pytest.fixture
def ds(tree: Path) -> Dataset:
    return load_dataset(tree)


@pytest.mark.parametrize('start, end, window, stride, partial, expected', [
    (0, 10, 4, 1, False, [0, 1, 2, 3, 4, 5, 6]),
    (0, 10, 4, 4, False, [0, 4]),
    (0, 10, 4, 3, False, [0, 3, 6]),
    (0, 10, 10, 1, False, [0]),
    (0, 10, 11, 1, False, []),
    (0, 10, 11, 1, True,  [0]),
    (5, 10, 4, 1, False, [5, 6]),
    (0, 0, 4, 1, False, []),
])
def test_window_starts(start, end, window, stride, partial, expected) -> None:
    got = _window_starts(start, end, window, stride, partial)
    assert got.tolist() == expected
    assert got.dtype == np.int32


def test_count_matches_an_independent_formula(ds: Dataset) -> None:
    """Recomputed from the segments rather than from the index's own logic."""
    index = ds.windows(window=3, stride=2)
    expected = sum(
        max(0, (b - a - 3) // 2 + 1)
        for take in ds.takes for a, b in take.segments()
    )
    assert len(index) == expected


def test_short_segments_are_counted_not_dropped_silently(ds: Dataset) -> None:
    """'0 windows' with no reason is an afternoon nobody gets back."""
    index = ds.windows(window=8, stride=1)
    assert index.skipped_segments > 0
    assert len(index) < sum(1 for _ in ds.takes)


def test_window_and_stride_must_be_positive(ds: Dataset) -> None:
    with pytest.raises(ValueError, match='window must be'):
        ds.windows(window=0)
    with pytest.raises(ValueError, match='stride must be'):
        ds.windows(window=4, stride=0)


def test_no_window_crosses_a_take_boundary(ds: Dataset) -> None:
    for take, start, stop in ds.windows(window=3, stride=1):
        assert 0 <= start < stop <= take.num_frames


def test_no_window_crosses_a_need_cut_span(ds: Dataset) -> None:
    """Take 0 is 10 frames with [3, 5) cut, so nothing may touch 3 or 4."""
    index = ds.windows(window=3, stride=1)
    for take, start, stop in index:
        for cut_a, cut_b in take.need_cut:
            assert stop <= cut_a or start >= cut_b, (
                f'{take.id} window [{start}, {stop}) overlaps cut [{cut_a}, {cut_b})'
            )


def test_need_cut_actually_removes_windows(ds: Dataset) -> None:
    """The negative control: 'keep' must produce more windows than 'exclude'."""
    excluded = len(ds.windows(window=3, stride=1))
    kept     = len(load_dataset(ds.path, need_cut='keep').windows(window=3, stride=1))
    assert kept > excluded


def test_windows_respect_the_split_they_were_opened_with(tree: Path) -> None:
    """No split argument here to disagree with the one on the dataset."""
    train = load_dataset(tree, split='train').windows(window=3, stride=1)
    test  = load_dataset(tree, split='test').windows(window=3, stride=1)
    assert {t.id for t, _, _ in train} == {'a_0', 'b_0', 'c_0'}
    assert {t.id for t, _, _ in test} == {'a_1'}


def test_windows_respect_a_group_filter(tree: Path) -> None:
    index = load_dataset(tree, groups=['2']).windows(window=3, stride=1)
    assert set(index.counts_per_group()) == {'2'}


def test_window_arrays_are_views_with_the_right_shape(ds: Dataset) -> None:
    index = ds.windows(window=4, stride=1)
    take, start, stop = index[0]
    assert index.rotations(0).shape == (4, 3, 6)
    assert index.root(0).shape == (4, 3)
    assert np.array_equal(np.asarray(index.rotations(0)),
                          np.asarray(take.rotations[start:stop]))


def test_window_clip_equals_the_same_slice_of_the_take_clip(ds: Dataset) -> None:
    index = ds.windows(window=4, stride=1)
    take, start, stop = index[2]

    windowed = index.clip(2)
    whole    = take.clip()

    assert np.array_equal(windowed.poses, whole.poses[start:stop])
    assert np.array_equal(windowed.positions, whole.positions[start:stop])


def test_window_clip_records_where_it_came_from(ds: Dataset) -> None:
    index = ds.windows(window=4, stride=1)
    assert [(t.id, a, b) for t, a, b in index][:2] == [
        ('a_0', 5, 9), ('a_0', 6, 10),
    ]

    clip = index.clip(1)
    assert clip.metadata.tags['clip_start'] == 6
    assert clip.metadata.tags['clip_stop'] == 10
    assert clip.metadata.sequence_id == 'a_0'


def test_take_clip_rejects_a_slice_outside_the_take(ds: Dataset) -> None:
    take = ds.group('1').takes[1]
    with pytest.raises(ValueError, match='6-frame take'):
        take.clip(0, 7)


def test_counts_per_group_covers_every_group(ds: Dataset) -> None:
    counts = ds.windows(window=3, stride=1).counts_per_group()
    assert set(counts) == {'1', '2', '10'}
    assert sum(counts.values()) == len(ds.windows(window=3, stride=1))


def test_group_survives_pickling_without_carrying_its_memmaps(ds: Dataset) -> None:
    group = ds.group('1')
    _ = group.rotations
    assert '_cache' in group.__dict__ and group.__dict__['_cache']

    revived = pickle.loads(pickle.dumps(group))
    assert revived._cache == {}
    assert np.array_equal(np.asarray(revived.rotations),
                          np.asarray(group.rotations))


def test_pickled_group_is_small(ds: Dataset) -> None:
    group = ds.group('1')
    _ = group.rotations
    assert len(pickle.dumps(group)) < 8192


def test_dataset_survives_pickling(ds: Dataset) -> None:
    _ = ds.group('1').rotations
    revived = pickle.loads(pickle.dumps(ds))
    assert len(revived) == len(ds)
    assert len(revived.windows(3, 1)) == len(ds.windows(3, 1))


def test_segment_clips_split_a_take_at_its_cuts(ds: Dataset) -> None:
    """`Windower` knows nothing about need_cut, so it must be fed segments."""
    lengths = sorted(clip.num_frames for clip in ds.segment_clips())
    assert lengths == [3, 4, 5, 5, 6]


def test_take_clips_do_not_split(ds: Dataset) -> None:
    assert sorted(c.num_frames for c in ds.clips()) == [4, 5, 6, 10]


def test_standardizer_matches_numpy(ds: Dataset) -> None:
    arrays = [np.asarray(t.rotations) for t in ds.takes]
    stats  = Standardizer().fit(arrays)

    stacked = np.concatenate(arrays).astype(np.float64)
    assert np.allclose(stats.mean_, stacked.mean(axis=0), atol=1e-6)
    assert np.allclose(stats.std_, stacked.std(axis=0), atol=1e-6)


def test_streaming_equals_one_shot(ds: Dataset) -> None:
    arrays = [np.asarray(t.rotations) for t in ds.takes]

    streamed = Standardizer()
    for array in arrays:
        streamed.partial_fit(array)

    one_shot = Standardizer().fit(arrays)
    assert np.allclose(streamed.mean_, one_shot.mean_)
    assert np.allclose(streamed.std_, one_shot.std_)


def test_statistics_have_one_number_per_feature(ds: Dataset) -> None:
    """Shape is `array.shape[1:]`, so both layouts work without an argument."""
    flat = [np.asarray(t.rotations).reshape(t.num_frames, -1) for t in ds.takes]
    assert Standardizer().fit(flat).mean_.shape == (3 * 6,)
    assert Standardizer().fit(
        [np.asarray(t.rotations) for t in ds.takes]).mean_.shape == (3, 6)


def test_transform_then_inverse_round_trips(ds: Dataset) -> None:
    arrays = [np.asarray(t.rotations) for t in ds.takes]
    stats  = Standardizer().fit(arrays)
    back   = stats.inverse_transform(stats.transform(arrays))
    for original, restored in zip(arrays, back):
        assert np.allclose(original, restored, atol=1e-5)


def test_constant_channels_are_counted_and_do_not_blow_up() -> None:
    """Unobserved hand channels stay at rest."""
    array = np.zeros((100, 4), dtype=np.float32)
    array[:, 0] = np.arange(100)
    stats = Standardizer().fit([array])

    assert stats.n_constant == 3
    out = stats.transform([array])[0]
    assert np.isfinite(out).all()
    assert np.allclose(out[:, 1:], 0.0)


def test_transform_before_fit_refuses(ds: Dataset) -> None:
    with pytest.raises(RuntimeError, match='not fitted'):
        Standardizer().transform([np.zeros((2, 3), dtype=np.float32)])


def test_feature_shape_change_mid_fit_is_an_error() -> None:
    stats = Standardizer()
    stats.partial_fit(np.zeros((4, 6), dtype=np.float32))
    with pytest.raises(ValueError, match='Feature shape changed'):
        stats.partial_fit(np.zeros((4, 7), dtype=np.float32))


def test_fit_standardizer_records_what_it_saw(tree: Path) -> None:
    """"Which statistics are these?" is the question asked six months later."""
    ds = load_dataset(tree, split='train')
    stats = ds.fit_standardizer(window=3, stride=3)

    assert stats.fitted_on['dataset'] == 'mini'
    assert stats.fitted_on['split'] == 'train'
    assert stats.fitted_on['groups'] == ['1', '2', '10']
    assert stats.fitted_on['window'] == 3
    assert stats.fitted_on['frames'] > 0
    assert 'train' in repr(stats)


def test_fit_standardizer_on_train_differs_from_the_whole_corpus(tree: Path) -> None:
    """The leakage the API is shaped to make visible."""
    train = load_dataset(tree, split='train').fit_standardizer(window=3, stride=3)
    every = load_dataset(tree).fit_standardizer(window=3, stride=3)
    assert not np.allclose(train.mean_, every.mean_)


def test_fit_standardizer_through_a_pipeline(tree: Path) -> None:
    ds = load_dataset(tree)
    pipeline = Pipeline([('repr', RepresentationConverter('sixd', layout='T_flat'))])
    stats = ds.fit_standardizer(window=3, stride=3, pipeline=pipeline)
    assert stats.mean_.shape == (3 * 6 + 3 * 3,)
    assert stats.fitted_on['field'] is None


def test_fit_standardizer_refuses_an_impossible_window(tree: Path) -> None:
    with pytest.raises(ValueError, match='no window of 500 frames'):
        load_dataset(tree).fit_standardizer(window=500)
