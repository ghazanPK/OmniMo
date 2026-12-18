"""Run after style_fixture.py and the one-style build. Pass the output folder."""
import sys
import numpy as np
from omnimo import load_dataset

ds = load_dataset(sys.argv[1])
print(ds.summary["partial"],ds.summary["totals"])
windows = ds.windows(window=64,stride=8)
if not len(windows):
    raise ValueError("No valid window. Check frame cuts or reduce the window length.")
take,start,stop = windows[0]
r = take.rotations[start:stop]
root = take.root[start:stop]
print(r.shape,root.shape,r.dtype,take.entry.keys())
assert r.shape==(64,52,6) and root.shape==(64,3)
if "--torch" in sys.argv:
    import torch
    for a in (r,root):
        b = torch.from_numpy(a.copy())
        np.testing.assert_array_equal(a,b.numpy())
        print(b.dtype,b.shape)
