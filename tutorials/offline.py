"""Run with Python 3.12 and the wheel. No downloads. Outputs stay in a new directory."""
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

import omnimo as om

out = Path(mkdtemp(prefix="motion demo ", dir="."))
clip = om.demo()
print(clip, clip.skeleton, clip.metadata.tags, clip.positions[0,0])
clip.save(out/"wave.omni")
restored = om.load(out/"wave.omni")
np.testing.assert_array_equal(restored.poses,clip.poses)
restored.to_bvh(out/"wave.bvh")
native = om.load(out/"wave.bvh")
assert len(native)==len(clip)
assert abs(native.fps-clip.fps)<.001
# Export reflects the SJS X axis into BVH space. Match joints by name.
mirror = np.diag([-1.,1.,1.])
for joint in clip.skeleton.joint_list:
    i = native.skeleton.joint(joint.name).index
    np.testing.assert_allclose(native.poses[:,i],mirror@clip.poses[:,joint.index]@mirror,atol=2e-5)
    np.testing.assert_allclose(native.positions[:,i],clip.positions[:,joint.index]@mirror,atol=2e-5)
print(restored.preview(out/"wave.html"))
