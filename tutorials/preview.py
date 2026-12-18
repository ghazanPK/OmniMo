"""Run with the core wheel. Open the printed HTML path and scrub to frame 60.

The active label changes from Lift to Wave. For a real take use take.clip()
and annotations=take.words. Rebase intervals when previewing a shorter window.
Omit annotations to keep text out of the exported page.
"""
from pathlib import Path
from tempfile import mkdtemp

import omnimo as om
from omnimo.events import contacts


clip = om.demo()
out = Path(mkdtemp(prefix="inspection ", dir="."))
labels = [
    {"frame_start": 0, "frame_end": 60, "text": "Lift"},
    {"frame_start": 60, "frame_end": 90, "text": "Wave"},
    {"frame_start": 90, "frame_end": len(clip), "text": "Lower"},
]
options = dict(annotations=labels, contacts=contacts(clip, ["LeftFoot", "RightFoot"], ground=0.0))
print(clip.preview(out / "wave.html", **options))
print(clip.preview(out / "pose.svg", frame=60, plane="xy", **options))
