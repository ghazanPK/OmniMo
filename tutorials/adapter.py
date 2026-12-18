"""Register a local BVH parser and examine source coverage using generated data."""
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from omnimo.catalog import CATALOG
from omnimo.parsers.bvh_parser import BvhParser
from omnimo.parsers.datasets import PARSERS
from omnimo.parsers.datasets.style100 import Style100Parser
from style_fixture import fixture


class PracticeRig(BvhParser):
    DATASET_NAME = "practice"
    HAS_HANDS = False
    UNIT_SCALE_TO_METRES = 0.01
    SOURCE_BASIS_MIRROR = (-1.0, 1.0, 1.0)
    SJS_MAPPING = dict(Style100Parser.SJS_MAPPING)
    ROOT_RETARGET = True
    ROOT_ORIGIN = "world-floor"


def parse(path):
    parser = PracticeRig()
    raw = parser.parse_raw(path)
    names = {j.name for j in raw.source_skeleton.joint_list}
    missing = set(parser.SJS_MAPPING) - names
    if missing or abs(raw.fps - 60) > .01:
        raise ValueError("Use the practice hierarchy at 60 fps with every mapped joint.")
    print("Unmapped source joints", sorted(names - parser.SJS_MAPPING.keys()))
    canonical, source = parser.parse_with_source(path)
    slots = {j.name for j in canonical.skeleton.joint_list}
    print("Unavailable SJS slots", sorted(slots - set(parser.SJS_MAPPING.values())))
    return canonical, source


if __name__ == "__main__":
    # Registration lasts only in this process. No converter or transfer is implied.
    PARSERS["practice"] = PracticeRig
    CATALOG["practice"] = dict(CATALOG["pymo"], id="practice", parser="PracticeRig",
                               limitations="Generated practice rig only")
    out = Path(mkdtemp(prefix="adapter ", dir="."))
    fixture(out)
    good = out / "Zombie/Zombie_BR.bvh"
    wrong = out / "wrong.bvh"
    wrong.write_text(good.read_text().replace("LeftWrist", "Unknown"))
    try:
        parse(wrong)
    except ValueError as exc:
        print("Wrong hierarchy", exc)
    else:
        raise AssertionError("Missing wrist passed validation")
    clip, original = parse(good)
    clip.save(out / "practice.omni")
    restored = type(clip).load(out / "practice.omni")
    np.testing.assert_array_equal(restored.poses, clip.poses)
    print(original.preview(out / "compare.html", compare=clip))
