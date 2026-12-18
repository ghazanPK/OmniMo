from __future__ import annotations

import hashlib
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest

from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core._rotation_utils import sixd_to_rotmat
from omnimo.datasets.tree import (
    Dataset,
    ProvenanceWarning,
    _complement,
    load_dataset,
    mmap_member,
)
from omnimo.provenance import build_stamp

JOINTS  = ['Hips', 'Spine', 'Head']
PARENTS = np.array([-1, 0, 1], dtype=np.int32)
OFFSETS = np.array([[0, 0, 0], [0, 0.5, 0], [0, 0.4, 0]], dtype=np.float32)
FPS     = 30.0


def write_group(
    path:      Path,
    takes:     list[dict],
    stamp:     dict | None = None,
    compress:  bool = False,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    total   = sum(t['frames'] for t in takes)
    base    = np.tile(np.array([1, 0, 0, 0, 1, 0], dtype=np.float32), (total, len(JOINTS), 1))
    rotations = base + rng.normal(0, 0.05, base.shape).astype(np.float32)
    root      = np.cumsum(rng.normal(0, 0.01, (total, 3)).astype(np.float32), axis=0)

    saver = np.savez_compressed if compress else np.savez
    saver(
        path / 'motion.npz',
        rotations=rotations,
        root=root,
        joints=np.array(JOINTS),
        parents=PARENTS,
        offsets=OFFSETS,
        fps=np.float32(FPS),
    )

    entries = []
    cursor  = 0
    for take in takes:
        frames = take.pop('frames')
        entries.append({**take, 'frame_start': cursor, 'frame_end': cursor + frames})
        cursor += frames

    meta = {
        'dataset': 'mini',
        'version': '0.1-test',
        'built_by': stamp,
        'speaker': {'id': path.name, 'name': f'speaker-{path.name}'},
        'fps': FPS,
        'joints': JOINTS,
        'total_frames': total,
        'source_format': 'bvh',
        'motion_format': {'rotations': 'sixd', 'root': 'world_metres'},
        'takes': entries,
        'excluded': [],
    }
    (path / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')


def write_tree(root: Path, stamp: dict | None = None, name: str = 'mini') -> Path:
    """Three groups, deliberately named so lexicographic order is wrong."""
    tree = root / name
    tree.mkdir(parents=True, exist_ok=True)

    write_group(tree / '1', stamp=stamp, takes=[
        {'frames': 10, 'sequence_id': 'a_0', 'split': 'train',
         'words': [{'text': 'hi', 'frame_start': 2, 'frame_end': 4}],
         'mask': {'need_cut': [[3, 5]]},
         'modalities': {'audio': {'path': 'raw/1/a_0.wav'}}},
        {'frames': 6, 'sequence_id': 'a_1', 'split': 'test',
         'words': [{'text': 'there', 'frame_start': 1, 'frame_end': 3}]},
    ])
    write_group(tree / '2', stamp=stamp, takes=[
        {'frames': 5, 'sequence_id': 'b_0', 'split': 'train'},
    ])
    write_group(tree / '10', stamp=stamp, takes=[
        {'frames': 4, 'sequence_id': 'c_0', 'split': 'train'},
    ])

    (tree / 'dataset.json').write_text(json.dumps({
        'dataset': name,
        'version': '0.1-test',
        'config_sha256': 'deadbeef',
        'built_by': stamp,
        'totals': {'groups': 3, 'takes': 4, 'frames': 25},
    }), encoding='utf-8')
    return tree


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A tree stamped with this library's own hash — so it never warns."""
    return write_tree(tmp_path, stamp=build_stamp())


@pytest.fixture
def ds(tree: Path) -> Dataset:
    return load_dataset(tree)


def test_mmap_matches_np_load(tree: Path) -> None:
    """The whole point: mapped bytes and read bytes are the same bytes."""
    mapped = mmap_member(tree / '1' / 'motion.npz', 'rotations')
    with np.load(tree / '1' / 'motion.npz') as archive:
        read = archive['rotations']
    assert mapped.shape == read.shape
    assert mapped.dtype == read.dtype
    assert np.array_equal(np.asarray(mapped), read)


def test_mmap_returns_a_memmap_not_a_copy(tree: Path) -> None:
    """Mapping avoids loading the entire group."""
    assert isinstance(mmap_member(tree / '1' / 'motion.npz', 'root'), np.memmap)


def test_mmap_suffix_is_optional(tree: Path) -> None:
    with_suffix    = mmap_member(tree / '1' / 'motion.npz', 'root.npy')
    without_suffix = mmap_member(tree / '1' / 'motion.npz', 'root')
    assert np.array_equal(np.asarray(with_suffix), np.asarray(without_suffix))


def test_mmap_refuses_a_compressed_member_and_names_the_builder(tmp_path: Path) -> None:
    write_group(tmp_path / 'z', takes=[{'frames': 4}], compress=True)
    with pytest.raises(ValueError, match='np.savez_compressed'):
        mmap_member(tmp_path / 'z' / 'motion.npz', 'rotations')


def test_mmap_offset_survives_a_padded_local_header(tmp_path: Path) -> None:
    write_group(tmp_path / 'p', takes=[{'frames': 8}])
    source = tmp_path / 'p' / 'motion.npz'
    padded = tmp_path / 'p' / 'padded.npz'

    with zipfile.ZipFile(source) as src, zipfile.ZipFile(padded, 'w', zipfile.ZIP_STORED) as dst:
        for info in src.infolist():
            new = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            new.compress_type = zipfile.ZIP_STORED
            new.extra = b'\xff\xff\x10\x00' + b'\0' * 16
            dst.writestr(new, src.read(info.filename))

    with np.load(source) as archive:
        expected = archive['rotations']
    assert np.array_equal(np.asarray(mmap_member(padded, 'rotations')), expected)


def test_shape_is_none_when_the_group_has_no_shape_npz(ds: Dataset) -> None:
    """Every group but Embody 3D's — `Group` never assumes this file exists."""
    assert ds.group('1').shape is None


def test_shape_reads_betas_and_sessions(tree: Path) -> None:
    """A group that does carry `shape.npz` reads its arrays back exactly."""
    betas    = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    sessions = np.array(['session_a', 'session_b'])
    np.savez(tree / '1' / 'shape.npz', betas=betas, sessions=sessions)

    shape = load_dataset(tree).group('1').shape
    assert shape is not None
    np.testing.assert_array_equal(shape['betas'], betas)
    np.testing.assert_array_equal(shape['sessions'], sessions)


def test_groups_sort_naturally(ds: Dataset) -> None:
    """'10' after '2'. Lexicographic order puts it after '1' and looks fine."""
    assert [g.id for g in ds.groups] == ['1', '2', '10']


def test_dataset_counts_takes_not_groups(ds: Dataset) -> None:
    assert len(ds) == 4
    assert ds.num_frames == 25
    assert ds.hours == pytest.approx(25 / FPS / 3600)


def test_group_reports_its_kind_and_identity(ds: Dataset) -> None:
    group = ds.group('1')
    assert group.kind == 'speaker'
    assert group.info['name'] == 'speaker-1'


def test_group_info_normalises_a_bare_label(tmp_path: Path) -> None:
    """SeG stores a string where the others store a dict; both must read alike."""
    tree = write_tree(tmp_path, stamp=build_stamp())
    meta = json.loads((tree / '2' / 'meta.json').read_text(encoding='utf-8'))
    del meta['speaker']
    meta['label'] = 'ARMS_AKIMBO'
    (tree / '2' / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')

    group = load_dataset(tree).group('2')
    assert group.kind == 'label'
    assert group.info == {'id': 'ARMS_AKIMBO'}


def test_unknown_group_raises_and_lists_what_exists(tree: Path) -> None:
    with pytest.raises(KeyError, match='99'):
        load_dataset(tree, groups=['99'])


def _record_a_failure(tree: Path, group: str, errors: list[str]) -> None:
    """What a builder leaves behind when every take of a group failed."""
    (tree / group).mkdir(parents=True, exist_ok=True)
    (tree / group / 'failed.json').write_text(
        json.dumps({'group': group, 'errors': errors, 'excluded': []}),
        encoding='utf-8')
    summary = json.loads((tree / 'dataset.json').read_text(encoding='utf-8'))
    summary.setdefault('failed_groups', {})[group] = {
        'errors': errors, 'excluded': [], 'failed_at': '2000-01-01T00:00:00+00:00',
    }
    (tree / 'dataset.json').write_text(json.dumps(summary), encoding='utf-8')


def test_failed_groups_are_readable_from_the_summary(tree: Path) -> None:
    _record_a_failure(tree, '3', ['a: ValueError: boom', 'b: ValueError: boom'])
    ds = load_dataset(tree)
    assert list(ds.failed_groups) == ['3']
    assert len(ds.failed_groups['3']['errors']) == 2


def test_a_failure_record_is_not_read_as_a_group(tree: Path) -> None:
    """It has no motion.npz and no meta.json, so there is nothing to read."""
    _record_a_failure(tree, '3', ['a: boom'])
    assert [g.id for g in load_dataset(tree).groups] == ['1', '2', '10']


def test_a_tree_with_no_record_reports_no_failures_rather_than_guessing(
    tree: Path,
) -> None:
    """A tree built before builders recorded this cannot answer the question."""
    assert load_dataset(tree).failed_groups == {}


def test_asking_for_a_wholly_failed_group_says_so(tree: Path) -> None:
    """Not 'no such group' — that sends the caller looking for a typo."""
    _record_a_failure(tree, '3', ['a_0: ValueError: 55 joints, expected 52'])
    with pytest.raises(KeyError, match='every one of its takes failed'):
        load_dataset(tree, groups=['3'])


def test_a_tree_where_every_group_failed_says_that_too(tmp_path: Path) -> None:
    """A build that ran and lost everything, not a path never built."""
    tree = tmp_path / 'mini'
    tree.mkdir()
    (tree / 'dataset.json').write_text(json.dumps({
        'dataset': 'mini', 'config_sha256': 'deadbeef',
        'failed_groups': {'1': {'errors': ['a: boom']},
                          '2': {'errors': ['b: boom']}},
        'totals': {'groups': 0, 'takes': 0, 'frames': 0},
    }), encoding='utf-8')
    _record_a_failure(tree, '1', ['a: boom'])

    with pytest.raises(FileNotFoundError, match='group\\(s\\) failed to build'):
        load_dataset(tree)


def test_groups_filter_keeps_only_what_was_asked(tree: Path) -> None:
    ds = load_dataset(tree, groups=['1', '10'])
    assert [g.id for g in ds.groups] == ['1', '10']
    assert len(ds) == 3


def test_take_id_falls_back_through_the_naming_conventions(tmp_path: Path) -> None:
    write_group(tmp_path / 'g', stamp=build_stamp(), takes=[
        {'frames': 3, 'sequence_id': 'sample_take'},
        {'frames': 3, 'session': 'sample_session', 'take': 4},
        {'frames': 3, 'take': 7},
        {'frames': 3},
    ])
    (tmp_path / 'dataset.json').write_text(
        json.dumps({'dataset': 'mini', 'built_by': build_stamp()}), encoding='utf-8')

    ids = [t.id for t in Dataset(tmp_path).takes]
    assert ids == ['sample_take', 'sample_session_4', '7', 'g#3']


def test_root_index_is_read_not_assumed(ds: Dataset) -> None:
    assert ds.group('1').root_index == 0
    assert ds.group('1').skeleton.root.name == 'Hips'


def test_take_annotations_are_take_local(ds: Dataset) -> None:
    """`take.words` indexes `take.rotations`, both starting at zero."""
    take = ds.group('1').takes[1]
    assert take.frame_start == 10
    assert take.words[0]['frame_start'] == 1
    assert take.rotations.shape[0] == 6


def test_group_annotations_are_global(ds: Dataset) -> None:
    """`group.words` indexes `group.rotations` — the same words, shifted."""
    words = ds.group('1').words
    assert [w['text'] for w in words] == ['hi', 'there']
    assert words[0]['frame_start'] == 2
    assert words[1]['frame_start'] == 11


def test_shifting_does_not_mutate_the_stored_entry(ds: Dataset) -> None:
    group = ds.group('1')
    _ = group.words
    assert group.takes[1].words[0]['frame_start'] == 1


def test_take_arrays_are_views_on_the_group(ds: Dataset) -> None:
    group = ds.group('1')
    take  = group.takes[1]
    assert np.array_equal(
        np.asarray(take.rotations), np.asarray(group.rotations[10:16])
    )


def test_word_frames_index_the_clip_they_came_from(ds: Dataset) -> None:
    """The end-to-end version of the same property, through FK."""
    take  = ds.group('1').takes[0]
    clip  = take.clip()
    word  = take.words[0]
    assert 0 <= word['frame_start'] < word['frame_end'] <= clip.num_frames


def test_need_cut_is_excluded_by_default(ds: Dataset) -> None:
    take = ds.group('1').takes[0]
    assert take.need_cut == [(3, 5)]
    assert take.segments() == [(0, 3), (5, 10)]


def test_need_cut_can_be_kept(tree: Path) -> None:
    take = load_dataset(tree, need_cut='keep').group('1').takes[0]
    assert take.segments() == [(0, 10)]


def test_segments_never_renumber_a_frame(ds: Dataset) -> None:
    take = ds.group('1').takes[0]
    assert take.num_frames == 10
    assert take.rotations.shape[0] == 10
    assert take.clip().num_frames == 10


def test_keep_mask_marks_exactly_the_cut_frames(ds: Dataset) -> None:
    mask = ds.group('1').takes[0].keep_mask
    assert mask.sum() == 8
    assert not mask[3] and not mask[4]
    assert mask[2] and mask[5]


def test_takes_without_a_mask_are_one_segment(ds: Dataset) -> None:
    """Four of the six corpora ship no need_cut at all."""
    take = ds.group('1').takes[1]
    assert take.need_cut == []
    assert take.segments() == [(0, 6)]


def test_group_need_cut_is_global(ds: Dataset) -> None:
    assert ds.group('1').need_cut == [(3, 5)]


@pytest.mark.parametrize('spans, length, expected', [
    ([],                 10, [(0, 10)]),
    ([(0, 10)],          10, []),
    ([(0, 3)],           10, [(3, 10)]),
    ([(7, 10)],          10, [(0, 7)]),
    ([(2, 4), (3, 6)],   10, [(0, 2), (6, 10)]),
    ([(2, 4), (4, 6)],   10, [(0, 2), (6, 10)]),
    ([(6, 8), (1, 3)],   10, [(0, 1), (3, 6), (8, 10)]),
    ([(8, 20)],          10, [(0, 8)]),
])
def test_complement_edge_cases(spans, length, expected) -> None:
    assert _complement(spans, length) == expected


def test_clip_matches_the_readme_recipe_bit_for_bit(ds: Dataset) -> None:
    group = ds.group('1')
    with np.load(group.path / 'motion.npz') as archive:
        stored_rot = archive['rotations']
        stored_root = archive['root']
        parents = archive['parents']
        offsets = archive['offsets']
    meta = json.loads((group.path / 'meta.json').read_text(encoding='utf-8'))

    entry = meta['takes'][1]
    a, b  = entry['frame_start'], entry['frame_end']

    rot = sixd_to_rotmat(stored_rot[a:b])
    tr  = static_offsets_to_translations(offsets, b - a)
    tr[:, 0] = stored_root[a:b]
    expected_positions, _ = forward_kinematics(rot.astype(np.float32), tr, parents)

    clip = group.takes[1].clip()
    assert np.array_equal(clip.poses, rot)
    assert np.array_equal(clip.positions, expected_positions)
    assert clip.fps == FPS
    assert clip.num_frames == b - a


def test_clip_carries_provenance_a_consumer_can_use(ds: Dataset) -> None:
    clip = ds.group('1').takes[0].clip()
    assert clip.metadata.dataset == 'mini'
    assert clip.metadata.subject_id == '1'
    assert clip.metadata.sequence_id == 'a_0'
    assert clip.metadata.tags['frame_start'] == 0
    assert clip.metadata.coordinate_space == 'world'


def test_clips_is_a_generator_not_a_list(ds: Dataset) -> None:
    clips = ds.clips()
    assert not isinstance(clips, list)
    assert sum(1 for _ in clips) == 4


def test_matching_code_does_not_warn(tree: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('error', ProvenanceWarning)
        load_dataset(tree)


def test_different_code_warns_and_names_both_hashes(tmp_path: Path) -> None:
    stamp = {**build_stamp(), 'code_sha256': 'f' * 64, 'omnimo_version': '0.2.9'}
    tree  = write_tree(tmp_path, stamp=stamp)
    with pytest.warns(ProvenanceWarning, match='f{64}'):
        load_dataset(tree)


def test_unstamped_tree_warns(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, stamp=None)
    with pytest.warns(ProvenanceWarning, match='Rebuild to record provenance'):
        load_dataset(tree)


def test_mixed_tree_warns(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, stamp={'mixed': True, 'code_sha256': ['a' * 64, 'b' * 64]})
    with pytest.warns(ProvenanceWarning, match='not all built by the same code'):
        load_dataset(tree)


def test_provenance_check_can_be_waived(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, stamp={**build_stamp(), 'code_sha256': 'f' * 64})
    with warnings.catch_warnings():
        warnings.simplefilter('error', ProvenanceWarning)
        load_dataset(tree, check_provenance=False)


def test_per_take_split_filters_takes(tree: Path) -> None:
    ds = load_dataset(tree, split='train')
    assert [t.id for t in ds.takes] == ['a_0', 'b_0', 'c_0']
    assert ds.groups[0].takes[0].split == 'train'


def test_per_take_split_drops_empty_groups(tree: Path) -> None:
    ds = load_dataset(tree, split='test')
    assert [g.id for g in ds.groups] == ['1']
    assert [t.id for t in ds.takes] == ['a_1']


def test_unknown_split_value_reports_what_exists(tree: Path) -> None:
    with pytest.raises(KeyError, match="'test', 'train'"):
        load_dataset(tree, split='val')


def test_split_without_a_declaration_refuses(tmp_path: Path) -> None:
    """Silence is the wrong answer: an invented split is not reproducible."""
    write_group(tmp_path / 'g', stamp=build_stamp(), takes=[{'frames': 4}])
    (tmp_path / 'dataset.json').write_text(
        json.dumps({'dataset': 'mini', 'built_by': build_stamp()}), encoding='utf-8')

    with pytest.raises(KeyError, match='nothing declares a split'):
        Dataset(tmp_path, split='train')


def test_name_resolves_through_the_env_var(tmp_path: Path, monkeypatch) -> None:
    write_tree(tmp_path, stamp=build_stamp())
    monkeypatch.setenv('OMNIMO_PROCESSED_ROOT', str(tmp_path))
    assert load_dataset('mini').name == 'mini'


def test_directory_without_dataset_json_is_not_a_tree(tmp_path: Path) -> None:
    (tmp_path / 'empty').mkdir()
    with pytest.raises(FileNotFoundError, match='not a processed tree'):
        load_dataset(tmp_path / 'empty')


def test_audio_needs_a_raw_root_and_says_so(tree: Path) -> None:
    take = load_dataset(tree).group('1').takes[0]
    assert take.audio_relpath == 'raw/1/a_0.wav'
    assert take.audio is None


def test_audio_resolves_against_raw_root(tree: Path, tmp_path: Path) -> None:
    wav = tmp_path / 'raw' / '1' / 'a_0.wav'
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b'RIFF')

    ds = load_dataset(tree, raw_root=tmp_path)
    assert ds.group('1').takes[0].audio == wav
    assert ds.check_audio() == (1, 3)


def test_capture_take_identity_survives_group_reordering(tmp_path):
    tree = write_tree(tmp_path)
    captures = ['capture--0010-0020', 'capture--0040-0060']
    write_group(tree / '1', takes=[{'frames': 3, 'capture': c} for c in captures])
    first = load_dataset(tree, groups=['1'], check_provenance=False)
    assert [take.id for take in first.takes] == captures
    write_group(tree / '1', takes=[{'frames': 3, 'capture': c} for c in reversed(captures)])
    second = load_dataset(tree, groups=['1'], check_provenance=False)
    assert [take.id for take in second.takes] == list(reversed(captures))


def test_unnumbered_source_file_has_stable_identity(tmp_path):
    tree = write_tree(tmp_path)
    write_group(tree / '1', takes=[{'frames': 3, 'take': None,
                                    'source': {'file': 'SAMPLE_POSE.bvh'}}])
    ds = load_dataset(tree, groups=['1'], check_provenance=False)
    assert ds.takes[0].id == 'file:SAMPLE_POSE.bvh'


def test_root_observation_flags_survive_clip_windows_without_aliasing(tmp_path):
    tree = write_tree(tmp_path)
    root_motion = {'translation_observed': False, 'rotation_observed': False,
                   'vertical_origin': {'kind': 'synthetic', 'height_m': .95}}
    write_group(tree / '1', takes=[{'frames': 5, 'take': '1-1', 'root_motion': root_motion}])
    take = load_dataset(tree, groups=['1'], check_provenance=False).takes[0]
    assert take.root_motion == root_motion
    full, window = take.clip(), take.clip(start=1, stop=4)
    assert full.metadata.tags['root_motion'] == root_motion
    assert window.metadata.tags['root_motion'] == root_motion
    window.metadata.tags['root_motion']['vertical_origin']['height_m'] = 999
    assert take.root_motion == root_motion
    assert full.metadata.tags['root_motion'] == root_motion


def test_missing_root_observation_metadata_stays_unknown(tmp_path):
    take = load_dataset(write_tree(tmp_path), check_provenance=False).takes[0]
    assert take.root_motion is None
    assert take.clip().metadata.tags['root_motion'] is None


def test_observation_profile_entrywise_inheritance_and_window_copy(tmp_path):
    tree = write_tree(tmp_path)
    summary = json.loads((tree / 'dataset.json').read_text())
    summary['observation_profile'] = {'schema': 1, 'families': {
        'arms': {'state': 'observed', 'origin': 'captured'},
        'legs': {'state': 'observed', 'origin': 'captured'}}, 'joints_override': {}}
    (tree / 'dataset.json').write_text(json.dumps(summary))
    meta_path = tree / '1' / 'meta.json'
    meta = json.loads(meta_path.read_text())
    meta['observation_profile'] = {'families': {'legs': {'state': 'unknown'}}}
    meta['takes'][0]['observation_profile'] = {
        'joints_override': {'LeftHand': {'state': 'absent', 'origin': 'none'}}}
    meta_path.write_text(json.dumps(meta))
    take = load_dataset(tree, check_provenance=False).takes[0]
    profile = take.observation_profile
    assert profile['families']['arms'] == {'state': 'observed', 'origin': 'captured'}
    assert profile['families']['legs'] == {'state': 'unknown'}
    assert profile['joints_override']['LeftHand']['state'] == 'absent'
    window = take.clip(start=1, stop=4)
    assert window.metadata.tags['observation_profile'] == profile
    window.metadata.tags['observation_profile']['families']['arms']['state'] = 'absent'
    assert take.observation_profile['families']['arms']['state'] == 'observed'


def test_observation_sidecar_precedence_copy_and_numeric_metadata_unchanged(tmp_path):
    tree = write_tree(tmp_path)
    path = tree / '1' / 'meta.json'
    original = path.read_bytes()
    sidecar = {'schema': 1, 'observation_profile': {'families': {
        'legs': {'state': 'observed', 'origin': 'captured'},
        'arms': {'state': 'unknown'}}},
        'takes': {'a_0': {'families': {'legs': {'state': 'absent', 'origin': 'none'}}}}}
    (tree / '1' / 'observation.json').write_text(json.dumps(sidecar))
    ds = load_dataset(tree, check_provenance=False)
    a, b = ds.group('1').takes
    assert a.observation_profile['families']['legs']['state'] == 'absent'
    assert b.observation_profile['families']['legs']['state'] == 'observed'
    assert a.observation_profile['families']['arms'] == {'state': 'unknown'}
    window = a.clip(start=1, stop=4)
    window.metadata.tags['observation_profile']['families']['legs']['state'] = 'observed'
    assert a.observation_profile['families']['legs']['state'] == 'absent'
    assert path.read_bytes() == original


@pytest.mark.parametrize('sidecar', [{'schema': 99}, {'schema': 1, 'takes': []}, []])
def test_invalid_observation_sidecar_fails_explicitly(tmp_path, sidecar):
    tree = write_tree(tmp_path)
    (tree / '1' / 'observation.json').write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match='observation'):
        load_dataset(tree, check_provenance=False)


def _write_capture_identity(tree, mutate=None):
    record = {'source_family': 'cmu-capture', 'canonical_capture': '77_28',
              'original_stem': '139_28', 'alias_class_stems': ['77_28', '139_28'],
              'alias_amc_sha256': 'a' * 64, 'method': 'AMC SHA256 equivalence',
              'evidence_scope': 'source AMC bytes, not fitted arrays or person identity'}
    sidecar = {'schema': 1, 'table_sha256': 'b' * 64, 'groups': {'1': {
        'metadata_sha256': hashlib.sha256((tree / '1/meta.json').read_bytes()).hexdigest(),
        'takes': {'a_0': record}}}}
    if mutate is not None:
        mutate(sidecar)
    contents = json.dumps(sidecar).encode()
    (tree / 'capture_identity.json').write_bytes(contents)
    path = tree / 'dataset.json'
    summary = json.loads(path.read_text())
    summary['capture_identity'] = {'path': 'capture_identity.json',
                                   'sha256': hashlib.sha256(contents).hexdigest()}
    path.write_text(json.dumps(summary))


def test_capture_identity_is_pinned_and_copies_into_windows(tmp_path):
    tree = write_tree(tmp_path)
    meta = (tree / '1/meta.json').read_bytes()
    _write_capture_identity(tree)
    dataset = load_dataset(tree, check_provenance=False)
    take = dataset.group('1').takes[0]
    identity = take.capture_identity
    assert identity['canonical_capture'] == '77_28' and identity['table_sha256'] == 'b' * 64
    identity['alias_class_stems'].append('999_99')
    assert take.capture_identity['alias_class_stems'] == ['77_28', '139_28']
    window = take.clip(start=1, stop=3)
    window.metadata.tags['capture_identity']['alias_class_stems'].clear()
    assert take.capture_identity['alias_class_stems'] == ['77_28', '139_28']
    assert dataset.group('1').takes[1].capture_identity is None
    assert (tree / '1/meta.json').read_bytes() == meta


@pytest.mark.parametrize('change', ['tamper', 'missing', 'stale_meta', 'duplicate_id', 'escape'])
def test_capture_identity_refuses_broken_bindings(tmp_path, change):
    tree = write_tree(tmp_path)
    if change == 'duplicate_id':
        path = tree / '1/meta.json'
        meta = json.loads(path.read_text())
        meta['takes'][1]['sequence_id'] = 'a_0'
        path.write_text(json.dumps(meta))
    _write_capture_identity(tree)
    path = tree / 'capture_identity.json'
    if change == 'tamper':
        path.write_bytes(path.read_bytes() + b' ')
    elif change == 'missing':
        path.unlink()
    elif change == 'stale_meta':
        (tree / '1/meta.json').write_bytes((tree / '1/meta.json').read_bytes() + b' ')
    elif change == 'escape':
        summary_path = tree / 'dataset.json'
        summary = json.loads(summary_path.read_text())
        summary['capture_identity']['path'] = '../capture_identity.json'
        summary_path.write_text(json.dumps(summary))
    with pytest.raises((ValueError, FileNotFoundError), match='capture|stable take'):
        load_dataset(tree, check_provenance=False)


@pytest.mark.parametrize('change', ['schema', 'table', 'unknown_take', 'invalid_class'])
def test_capture_identity_refuses_invalid_records(tmp_path, change):
    tree = write_tree(tmp_path)

    def mutate(sidecar):
        if change == 'schema':
            sidecar['schema'] = 9
        elif change == 'table':
            sidecar['table_sha256'] = 'not-a-hash'
        elif change == 'unknown_take':
            sidecar['groups']['1']['takes']['unknown'] = sidecar['groups']['1']['takes']['a_0']
        else:
            sidecar['groups']['1']['takes']['a_0']['alias_class_stems'] = ['77_28']

    _write_capture_identity(tree, mutate)
    with pytest.raises(ValueError, match='capture'):
        load_dataset(tree, check_provenance=False)


def test_capture_identity_missing_declaration_is_unknown(tmp_path):
    take = load_dataset(write_tree(tmp_path), check_provenance=False).takes[0]
    assert take.capture_identity is None
    assert take.clip().metadata.tags['capture_identity'] is None


@pytest.mark.parametrize('field,files', [
    ('theme', ['sample_A.bvh', 'sample_B.bvh']),
    ('content', ['dataset-1_bow_synthetic_001.bvh', 'dataset-1_bye_synthetic_001.bvh']),
])
def test_legacy_reused_take_numbers_cannot_select_the_wrong_motion(tmp_path, field, files):
    tree = write_tree(tmp_path)
    write_group(tree / '1', [
        {'frames': 3, 'take': 1, field: 'first', 'source': {'file': files[0]}},
        {'frames': 4, 'take': 1, field: 'second', 'source': {'file': files[1]}},
    ])
    group = load_dataset(tree, check_provenance=False).group('1')
    with pytest.raises(ValueError, match='Ambiguous take'):
        group.take('1')


@pytest.mark.parametrize('files', [
    ['sample_A.bvh', 'sample_B.bvh'],
    ['dataset-1_bow_synthetic_001.bvh', 'dataset-1_bye_synthetic_001.bvh'],
])
def test_source_qualified_ids_select_each_motion_without_changing_take_numbers(tmp_path, files):
    tree = write_tree(tmp_path)
    write_group(tree / '1', [
        {'frames': 3, 'take': 1, 'sequence_id': 'file:' + files[0], 'source': {'file': files[0]}},
        {'frames': 4, 'take': 1, 'sequence_id': 'file:' + files[1], 'source': {'file': files[1]}},
    ])
    group = load_dataset(tree, check_provenance=False).group('1')
    assert group.take('file:' + files[0]).frame_start == 0
    assert group.take('file:' + files[1]).frame_start == 3
    assert group.take('file:' + files[1]).entry['take'] == 1
    with pytest.raises(KeyError):
        group.take('1')
