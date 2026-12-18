import numpy as np
import omnimo as om


def test_generated_roundtrip(tmp_path):
    clip=om.demo()
    assert clip.positions.shape==(150,52,3)
    target = tmp_path/"example.omni"
    clip.save(target)
    np.testing.assert_array_equal(om.MotionClip.load(target).positions, clip.positions)
    assert clip.preview(tmp_path/"offline.html").is_file()
