"""Generate two labeled takes. Run with --torch for tensor parity."""
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np

import omnimo as om
from omnimo.provenance import build_stamp

root = Path(mkdtemp(prefix="synthetic splits ", dir="."))
folder = root / "example"
folder.mkdir()
clip = om.demo()
rig = clip.skeleton
rotations = clip.to_rotations("sixd")
np.savez(folder/"motion.npz", rotations=rotations, root=clip.positions[:,0],
         parents=rig.parent_indices(), offsets=rig.offsets(), fps=np.float32(clip.fps),
         joints=np.array([j.name for j in rig.joint_list]))
takes = [
    dict(sequence_id="first", frame_start=0, frame_end=100, split="train",
         mask={"need_cut":[[40,50]]}),
    dict(sequence_id="second", frame_start=100, frame_end=len(clip), split="test"),
]
meta = dict(dataset="generated", version="1", total_frames=len(clip), fps=clip.fps,
            takes=takes, excluded=[], motion_format={"rotations":"sixd","root":"world_metres"})
(folder/"meta.json").write_text(json.dumps(meta))
(root/"dataset.json").write_text(json.dumps(dict(dataset="generated",version="1",
    built_by=build_stamp(), totals={"takes":2,"frames":len(clip),"groups":1})))
train = om.load_dataset(root, split="train")
test = om.load_dataset(root, split="test")
stats = train.fit_standardizer(24)
windows = train.windows(24,8)
if not len(windows):
    raise ValueError("Check the split labels, excluded intervals and window length.")
assert all(stop <= 40 or start >= 50 for _,start,stop in windows)
take,i,j = windows[0]
print(len(windows), len(test.windows(24,8)), stats.fitted_on)
print(take.rotations[i:j].shape, take.root[i:j].dtype)
if "--torch" in sys.argv:
    sample = train.to_torch(24,8)[0]
    for key, array in [("rotations", take.rotations[i:j]), ("root", take.root[i:j])]:
        np.testing.assert_array_equal(array, sample[key].numpy())
        assert array.dtype == sample[key].numpy().dtype
    print(test.to_torch(24,8,standardize=stats)[0]["rotations"].shape)
