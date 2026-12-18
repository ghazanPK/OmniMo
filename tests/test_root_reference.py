"""Neutral root scale uses physical legs, independently of source bone axes."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._root_reference import neutral_leg_heights


def skeleton(scale=1., turn=None):
    turn = np.eye(3) if turn is None else turn
    specs = [('Hips', None, np.zeros(3))]
    for side, sign in [('Left', 1), ('Right', -1)]:
        parent = 'Hips'
        for part, ray in [('UpperLeg', [sign*.1, -.1, 0]), ('LowerLeg', [0, -.4, 0]),
                          ('Foot', [0, -.4, 0]), ('Toes', [0, -.1, .2])]:
            name = side+part
            specs.append((name, parent, turn @ np.array(ray)*scale))
            parent = name
    return Skeleton.from_hierarchy(specs)


def test_height_uses_static_frames_and_never_infers_world_floor():
    target = skeleton()
    turn = Rotation.from_euler('xyz', [34, -65, 89], degrees=True).as_matrix()
    source = skeleton(2., turn)
    mapping = {name: name for name in target.joints}
    result = neutral_leg_heights(target, source, mapping, np.tile(turn, (len(target), 1, 1)),
                                 (1., 1., 1.), 1.)
    assert result['source_height_metres'] == pytest.approx(2., abs=1e-6)
    assert result['target_height_metres'] == pytest.approx(1., abs=1e-6)
    assert result['scale'] == pytest.approx(.5, abs=1e-6)
    assert result['source_floor_origin'] == 'not inferred from neutral geometry'


def test_missing_source_legs_are_a_hold():
    target = skeleton()
    with pytest.raises(ValueError, match='requires declared leg'):
        neutral_leg_heights(target, target, {'Hips': 'Hips'},
                            np.tile(np.eye(3), (len(target), 1, 1)), (1., 1., 1.), 1.)


def test_bent_declared_rays_are_neutralized_without_changing_motion_frames():
    target = skeleton()
    bend = Rotation.from_euler('x', 30., degrees=True).as_matrix()
    specs = []
    for joint in target.joint_list:
        ray = joint.offset.copy()
        if joint.name.endswith(('LowerLeg', 'Foot', 'Toes')):
            ray = bend @ ray
        specs.append((joint.name, joint.parent.name if joint.parent else None, ray))
    source = Skeleton.from_hierarchy(specs)
    alignment = np.tile(np.eye(3), (len(target), 1, 1))
    result = neutral_leg_heights(target, source, {n: n for n in target.joints},
                                 alignment, (1., 1., 1.), 1.)
    assert result['source_height_metres'] == pytest.approx(1., abs=1e-6)
    assert result['scale'] == pytest.approx(1., abs=1e-6)
    np.testing.assert_array_equal(alignment, np.tile(np.eye(3), (len(target), 1, 1)))


def test_parser_requires_explicit_origin_and_retains_pre_retarget_root():
    from pathlib import Path

    from omnimo.parsers.base import BaseParser, RawMotion

    class Parser(BaseParser):
        DATASET_NAME = 'synthetic-root'
        ROOT_RETARGET = True
        SJS_MAPPING = {name: name for name in skeleton().joints}
        SOURCE_BASIS_MIRROR = (1., 1., 1.)
        UNIT_SCALE_TO_METRES = 1.

        def parse_raw(self, path):
            raise NotImplementedError

    target, source = skeleton(), skeleton(2.)
    parser = Parser(cache=False)
    parser._sjs = target
    translations = np.tile(source.offsets(), (2, 1, 1))
    translations[:, 0] = [[1, 2, 3], [2, 2, 4]]
    raw = RawMotion(fps=30., source_skeleton=source,
                    local_rotations=np.tile(np.eye(3), (2, len(source), 1, 1)),
                    local_translations=translations)
    with pytest.raises(ValueError, match='origin is not established'):
        parser._to_clip(raw, Path('source.bvh'))
    options = parser._cache_options()
    parser.ROOT_ORIGIN = 'world-floor'
    assert parser._cache_options() != options
    clip = parser._to_clip(raw, Path('source.bvh'))
    np.testing.assert_array_equal(clip.source_root, translations[:, 0])
    np.testing.assert_allclose(clip.positions[:, 0], translations[:, 0]*.5, atol=1e-6)
    elsewhere = parser._to_clip(raw, Path('different-temporary-directory/source.bvh'))
    assert (clip.metadata.tags['root_retarget_policy']
            == elsewhere.metadata.tags['root_retarget_policy'])


def test_release_origin_override_is_explicit_and_cache_bound():
    from omnimo.parsers.datasets import BEATParser

    configured = BEATParser()
    bundled = BEATParser(root_origin='world-floor')
    assert configured.root_origin == 'pelvis-relative'
    assert bundled.root_origin == 'world-floor'
    assert configured._cache_options() != bundled._cache_options()
    with pytest.raises(ValueError, match='Unsupported declared root origin'):
        BEATParser(root_origin='guess-from-motion')
