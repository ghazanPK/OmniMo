"""Generated motion, with no external files or random state."""
from importlib.resources import files

import numpy as np
from scipy.spatial.transform import Rotation

from .core._kinematics import forward_kinematics
from .core.clip import MotionClip, MotionMetadata
from .core.skeleton import Skeleton


def wave() -> MotionClip:
    skeleton = Skeleton.from_yaml(str(files("omnimo.sjs") / "unity_humanoid.yaml"))
    phase = np.arange(150) * (2*np.pi / 150)
    sway = np.sin(phase)
    lift = (1 - np.cos(phase)) / 2
    poses = np.broadcast_to(np.eye(3, dtype=np.float32), (len(phase),len(skeleton),3,3)).copy()
    for joint, axis, angle in [
        ("Hips", "y", 14*sway),
        ("Spine", "z", 4*sway),
        ("Head", "x", 5*np.sin(phase*2)),
        ("LeftUpperArm", "z", 70-40*lift),
        ("RightUpperArm","z",-70+96*lift),
        ("RightLowerArm","z",lift*(66+22*np.sin(phase*5))),
        ("RightHand","z",18*lift*np.cos(phase*5)),
    ]:
        poses[:,skeleton.joint(joint).index] = Rotation.from_euler(axis,angle[:,None],degrees=True).as_matrix()
    offsets = np.tile(skeleton.offsets(),(len(phase),1,1))
    offsets[:,0,0] = .04*sway
    offsets[:,0,1] = .96
    positions, _ = forward_kinematics(poses, offsets, skeleton.parent_indices())
    return MotionClip(skeleton, poses, positions, 30.0,
                      MotionMetadata("synthetic",tags={"units":"m","up":"Y","handedness":"left"}))
