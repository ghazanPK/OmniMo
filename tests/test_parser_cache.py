"""Cache hits must refer to the same code, parser policy and actual input files."""
import os

import numpy as np
import pytest

from omnimo.core._kinematics import static_offsets_to_translations
from omnimo.core.skeleton import Skeleton
from omnimo.parsers.base import BaseParser, RawMotion
from omnimo.sjs import SJS_YAML

REFERENCE = Skeleton.from_yaml(SJS_YAML)


class CountingParser(BaseParser):
    DATASET_NAME = 'cache_test'
    UNIT_SCALE_TO_METRES = 1.
    SJS_MAPPING = {joint.name: joint.name for joint in REFERENCE.joint_list}

    def __init__(self, *args, dependency=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.dependency = dependency

    def _cache_dependencies(self, source):
        return {'asset': self.dependency} if self.dependency else {}

    def parse_raw(self, source):
        self.calls += 1
        file = source / 'value.txt' if source.is_dir() else source
        value = float(file.read_text())
        if self.dependency:
            value += float(self.dependency.read_text())
        trans = static_offsets_to_translations(REFERENCE.offsets(), 3)
        trans[:, REFERENCE.root.index] = [value, 1., 0]
        return RawMotion(fps=30., source_skeleton=REFERENCE,
                         local_rotations=np.tile(np.eye(3), (3, len(REFERENCE), 1, 1)),
                         local_translations=trans, has_hands=True)


class OtherParser(CountingParser):
    pass


def rewrite(path, text):
    before = path.stat()
    path.write_text(text)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))


def test_cache_hit_and_policy_and_code_changes(tmp_path, monkeypatch):
    source = tmp_path / 'input.txt'
    source.write_text('1')
    parser = CountingParser(cache=True)
    parser.parse(source)
    parser.parse(source)
    assert parser.calls == 1
    parser.align_rest_pose = False
    parser.parse(source)
    assert parser.calls == 2
    parser.BODY_DIRECTION_JOINTS = frozenset({'LeftUpperLeg'})
    parser.parse(source)
    assert parser.calls == 3
    parser.ANATOMICAL_HINGE_AXES = {'LeftLowerArm': (0., 1., 0.)}
    parser.parse(source)
    assert parser.calls == 4
    parser.ANATOMICAL_FOOT_AXES = {'LeftFoot': (-1., 0., 0.)}
    parser.parse(source)
    assert parser.calls == 5
    monkeypatch.setattr('omnimo.parsers.base.build_stamp', lambda: {'code_sha256': 'new-code'})
    parser.parse(source)
    assert parser.calls == 6


def test_same_stem_source_or_parser_never_reuses_wrong_cache(tmp_path):
    cache = tmp_path / 'cache'
    cache.mkdir()
    sources = []
    for name, value in [('a', '1'), ('b', '2')]:
        folder = tmp_path / name
        folder.mkdir()
        source = folder / 'same.txt'
        source.write_text(value)
        sources.append(source)
    parser = CountingParser(cache=True, cache_dir=cache)
    parser.parse(sources[0])
    clip = parser.parse(sources[1])
    assert parser.calls == 2
    np.testing.assert_allclose(clip.positions[:, 0, 0], 2.)
    other = OtherParser(cache=True, cache_dir=cache)
    other.parse(sources[1])
    assert other.calls == 1


def test_source_dependency_and_directory_child_edits_invalidate_cache(tmp_path):
    source = tmp_path / 'capture'
    source.mkdir()
    value = source / 'value.txt'
    value.write_text('1')
    asset = tmp_path / 'rig.txt'
    asset.write_text('2')
    parser = CountingParser(cache=True, dependency=asset)
    parser.parse(source)
    parser.parse(source)
    assert parser.calls == 1
    rewrite(value, '3')
    parser.parse(source)
    assert parser.calls == 2
    rewrite(asset, '4')
    clip = parser.parse(source)
    assert parser.calls == 3
    np.testing.assert_allclose(clip.positions[:, 0, 0], 7.)


def test_legacy_cache_is_reparsed(tmp_path):
    source = tmp_path / 'input.txt'
    source.write_text('1')
    parser = CountingParser(cache=True)
    legacy = CountingParser().parse(source)
    legacy.save(parser._cache_path(source))
    parser.parse(source)
    assert parser.calls == 1


def test_cache_inside_directory_input_does_not_invalidate_itself(tmp_path):
    source = tmp_path / 'capture'
    source.mkdir()
    (source / 'value.txt').write_text('1')
    parser = CountingParser(cache=True, cache_dir=source)
    parser.parse(source)
    parser.parse(source)
    assert parser.calls == 1


def test_damaged_cache_is_regenerated_but_source_collision_is_refused(tmp_path):
    source = tmp_path / 'input.txt'
    source.write_text('1')
    parser = CountingParser(cache=True)
    parser._cache_path(source).write_bytes(b'broken derived cache')
    parser.parse(source)
    assert parser.calls == 1
    original = tmp_path / 'original.omni'
    original.write_text('2')
    with pytest.raises(ValueError, match='overwrite its source'):
        parser.parse(original)
    assert original.read_text() == '2'
