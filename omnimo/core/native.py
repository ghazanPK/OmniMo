"""File-level loading in the source rig's own basis and units."""

from pathlib import Path

import numpy as np

from omnimo.core._kinematics import forward_kinematics
from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.parsers._bvh import read_bvh


def load(path: str | Path) -> MotionClip:
    """Read a BVH without retargeting, or reopen a saved OmniMo clip.

    BVH has no reliable unit, handedness or up-axis declaration. Values
    stay in the file's coordinate system. Use a dataset parser with a
    verified scale, basis and joint mapping to convert to SJS.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Expected an existing .bvh or .omni file. Check the path and spelling.")
    if path.suffix.lower() == ".omni":
        return MotionClip.load(path)
    if path.suffix.lower() != ".bvh":
        raise ValueError("Choose a .bvh or .omni file, or use the matching dataset parser.")

    motion = read_bvh(path, native=True)
    skeleton = motion.skeleton
    if not np.isfinite(skeleton.offsets()).all():
        raise ValueError("Check the BVH hierarchy for nonfinite offsets.")

    channels = {}
    for spec in motion.channels:
        layout = dict(zip(spec.rotation_columns, (axis + "rotation" for axis in spec.rotation_order)))
        if spec.position_columns is not None:
            for i, axis in zip(spec.position_columns, "XYZ", strict=True):
                if i >= 0:
                    layout[i] = axis + "position"
        if spec.name in channels:
            raise ValueError("Use one CHANNELS declaration per joint.")
        channels[spec.name] = [layout[i] for i in sorted(layout)]
    ends = []
    for joint in skeleton.joint_list:
        if joint.name not in channels:
            if joint.children or not joint.name.endswith("_EndSite"):
                raise ValueError("Declare CHANNELS for each joint except End Site.")
            ends.append(joint.name)

    positions, _ = forward_kinematics(
        motion.local_rotations, motion.local_translations, skeleton.parent_indices()
    )
    metadata = MotionMetadata("bvh", source_path=path, tags={
        "units": "unknown", "up": "unknown", "handedness": "unknown",
        "native_bvh": {"channels": channels, "end_sites": ends},
        "_native_values": motion.native_values,
    })
    return MotionClip(skeleton, motion.local_rotations, positions, motion.fps, metadata)
