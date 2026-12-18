"""Run with Python and OmniMo installed. No input files or plotting extras needed.

Expect contact at frames 0, 1 and 2. Open the resulting SVG in a browser.
To repeat, pass a fresh path, e.g. python events.py "second run.svg".
"""

import sys
from pathlib import Path

import numpy as np

from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.events import contact_indices, contacts, plot_contacts


def main(path: Path) -> None:
    # A single tracked marker in metres, Y up. It plants, lifts, then slides.
    rig = Skeleton.from_hierarchy([("Sole", None, np.zeros(3))])
    xyz = np.zeros((8, 1, 3))
    xyz[:, 0, 1] = [0, 0, 0, .1, .1, 0, 0, 0]
    xyz[:, 0, 0] = [0, 0, 0, 0, 0, 0, .1, .2]
    poses = np.tile(np.eye(3), (8, 1, 1, 1))
    clip = MotionClip(rig, poses, xyz, 10., MotionMetadata("synthetic"))
    joints = ["Sole", "Missing"]
    # With no known floor the detector declines to guess. For your own
    # recording, measure the ground in the same world coordinates as the foot.
    print("Unknown floor", contacts(clip, joints))
    # Within 3 cm of Y=0 and at most 20 cm/s for two consecutive frames.
    # At 10 fps the last two displacements of 10 cm each imply 1 m/s.
    options = dict(ground=0., height=.03, speed=.2, min_frames=2)
    print("Masks", contacts(clip, joints, **options))
    print("Frames", contact_indices(clip, joints, **options))
    try:
        print(plot_contacts(clip, joints, path, **options))
    except FileExistsError:
        raise SystemExit("Plot already exists. Pass a new .svg filename.") from None


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("contacts.svg"))
