"""Generate a synthetic 100STYLE-shaped input for offline adapter tests."""
from pathlib import Path

import numpy as np

from omnimo import MotionClip, MotionMetadata, Skeleton
from omnimo.core._kinematics import forward_kinematics


def fixture(raw: Path):
    specs = [("Hips",None,[0,0,0])]
    for name in ("Chest","Chest2","Chest3","Chest4","Neck","Head"):
        specs.append((name,specs[-1][0],[0,.12,0]))
    for side,x in (("Left",-.1),("Right",.1)):
        specs.extend([
            (side+"Collar","Chest4",[x,0,0]),
            (side+"Shoulder",side+"Collar",[x,0,0]),
            (side+"Elbow",side+"Shoulder",[3*x,0,0]),
            (side+"Wrist",side+"Elbow",[2*x,0,0]),
            (side+"Hip","Hips",[x,0,0]),
            (side+"Knee",side+"Hip",[0,-.4,0]),
            (side+"Ankle",side+"Knee",[0,-.4,0]),
            (side+"Toe",side+"Ankle",[0,-.08,.1]),
        ])
    sk = Skeleton.from_hierarchy(specs)
    poses = np.tile(np.eye(3,dtype=np.float32),(150,len(sk),1,1))
    offsets = np.tile(sk.offsets(),(150,1,1))
    offsets[:,0,1] = .9
    offsets[:,0,2] = np.linspace(0,1,150)
    xyz,_ = forward_kinematics(poses, offsets, sk.parent_indices())
    clip = MotionClip(sk,poses,xyz,60.,MotionMetadata("synthetic"))
    folder = raw / "Zombie"
    folder.mkdir(parents=True)
    clip.to_bvh(folder / "Zombie_BR.bvh",unit_scale=100)
    fields = "BR BW FR FW ID SR SW TR1 TR2 TR3".split()
    header = ",".join(f"{k}_START,{k}_STOP" for k in fields)
    (raw/"Frame_Cuts.csv").write_text(f"STYLE_NAME,{header}\nZombie,2,146"+",N/A,N/A"*9+"\n")


if __name__ == "__main__":
    fixture(Path("synthetic raw"))
