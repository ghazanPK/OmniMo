"""Physical roots survive canonical scaling, timestamps, storage and readback."""

import numpy as np
import pytest

from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.pipeline.root import RootReference, retarget_root
from omnimo.pipeline.transforms import FpsResampler


def motion():
    skeleton = Skeleton.from_hierarchy([
        ('Hips', None, np.zeros(3)), ('Foot', 'Hips', np.array([0., -1., 0.]))])
    root = np.array([[i*.1, 2.+i*.03, -i*.02] for i in range(9)], np.float32)
    positions = root[:, None, :] + skeleton.offsets()[None]
    poses = np.tile(np.eye(3, dtype=np.float32), (9, 2, 1, 1))
    return MotionClip(skeleton, poses, positions, 120., MotionMetadata(source_format='synthetic'))


REFERENCE = RootReference(2., 1., 0., 'declared rig', 'world-floor', 'scene1', 'actor1')


@pytest.mark.parametrize('fps', [30., 50., 240.])
def test_physical_root_and_affine_contract_survive_resampling_and_windows(fps):
    original = motion()
    canonical = retarget_root(original, REFERENCE)
    converted = FpsResampler(fps).transform([canonical])[0]
    physical = FpsResampler(fps).transform([original])[0]
    np.testing.assert_array_equal(converted.source_root, physical.positions[:, 0])
    np.testing.assert_allclose(converted.positions[:, 0], converted.source_root*.5, atol=2e-7)
    np.testing.assert_array_equal(converted.poses, physical.poses)
    np.testing.assert_allclose(converted.positions[:, 1]-converted.positions[:, 0],
                               np.tile([0., -1., 0.], (len(converted), 1)), atol=2e-7)
    window = converted[1:3]
    np.testing.assert_array_equal(window.source_root, converted.source_root[1:3])
    assert canonical.source_root.shape == (9, 3)
    assert original.source_root is None


def test_invalid_static_reference_refused():
    with pytest.raises(ValueError, match='positive declared'):
        retarget_root(motion(), RootReference(0., 1., 0., 'rig', 'world-floor'))


def test_unknown_capture_ground_is_preserved_without_a_fabricated_floor():
    source = motion()
    candidate = retarget_root(source, RootReference(2., 1., None, 'rig', 'unresolved-ground'))
    policy = candidate.metadata.tags['root_retarget_policy']
    assert policy['ground_status'] == 'unknown'
    assert policy['source_floor_y_metres'] is None
    np.testing.assert_array_equal(candidate.source_root, source.positions[:, 0])
    np.testing.assert_allclose(candidate.positions[:, 0], source.positions[:, 0]*.5)


def test_omni_cache_retains_physical_root_as_numeric_array(tmp_path):
    clip = retarget_root(motion(), REFERENCE)
    path = tmp_path/'physical.omni'
    clip.save(path)
    loaded = MotionClip.load(path)
    np.testing.assert_array_equal(loaded.source_root, clip.source_root)
    assert (loaded.metadata.tags['root_retarget_policy']
            == clip.metadata.tags['root_retarget_policy'])
