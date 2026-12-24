"""Animate the local Talking Avatar Kit Mira GLB from a Shared Joint Space clip."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .core.skeleton import Skeleton
from .sjs import SJS_YAML

# This calibration is specific to the credited 53-bone model, including its A-pose.
_MIRA_SHA256 = "0cbe25a508f17ee2a3ee82394340c8eab50ad2d09da1ceb0d68c2c5f8623ed44"
CREDIT = ("Mira avatar, talking-avatar-kit by Ghazanfar Ali, licensed under CC BY 4.0. "
          "Built with MPFB from CC0 MakeHuman assets. Outfit: double-breasted trouser suit "
          "by MargaretToigo from the MakeHuman community (CC0). "
          "https://github.com/ghazanPK/talking-avatar-kit • "
          "https://creativecommons.org/licenses/by/4.0/ • Animated with OmniMo.")


def _bones():
    names = dict(Hips="pelvis", Spine="spine_01", Chest="spine_02",
                 UpperChest="spine_03", Neck="neck_01", Head="head")
    limbs = dict(Shoulder="clavicle", UpperArm="upperarm", LowerArm="lowerarm",
                 Hand="hand", UpperLeg="thigh", LowerLeg="calf", Foot="foot", Toes="ball")
    for side, suffix in (("Left", "l"), ("Right", "r")):
        for joint, name in limbs.items():
            names[side + joint] = f"{name}_{suffix}"
        for finger in ("Thumb", "Index", "Middle", "Ring", "Little"):
            name = "pinky" if finger == "Little" else finger.lower()
            for i, part in enumerate(("Proximal", "Intermediate", "Distal"), 1):
                names[side + finger + part] = f"{name}_0{i}_{suffix}"
    return names


def _aim(ray, target):
    """Shortest swing between unit directions. The calibrated rig has no antipodal pairs."""
    a = ray / np.linalg.norm(ray)
    q = np.r_[np.cross(a, target), 1 + np.dot(a, target)]
    return Rotation.from_quat(q).as_matrix()


def _bind(nodes):
    """Read world bind transforms, then straighten the arm chains into SJS T-pose."""
    rest = {}

    def visit(i, basis, pos):
        node = nodes[i]
        pos = pos + basis @ node.get("translation", [0, 0, 0])
        basis = basis @ Rotation.from_quat(node.get("rotation", [0, 0, 0, 1])).as_matrix()
        rest[node["name"]] = (i, basis, pos)
        for child in node.get("children", []):
            visit(child, basis, pos)

    visit(next(i for i, n in enumerate(nodes) if n["name"] == "Armature"), np.eye(3), np.zeros(3))
    base = {name: rest[bone][1] for name, bone in _bones().items()}
    for side, sign in (("l", 1), ("r", -1)):
        prefix = "Left" if side == "l" else "Right"
        swing = np.eye(3)
        for joint, parent, child in (("UpperArm", "upperarm", "lowerarm"),
                                     ("LowerArm", "lowerarm", "hand")):
            ray = rest[f"{child}_{side}"][2] - rest[f"{parent}_{side}"][2]
            swing = _aim(swing @ ray, [sign, 0, 0]) @ swing
            base[prefix + joint] = swing @ base[prefix + joint]
        for joint, name in _bones().items():
            if name.endswith("_" + side) and name.startswith(
                ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_")
            ):
                base[joint] = swing @ base[joint]
    return rest, base


def _validate(clip):
    rig = Skeleton.from_yaml(SJS_YAML)
    if ([j.name for j in clip.skeleton.joint_list] != [j.name for j in rig.joint_list]
            or not np.array_equal(clip.skeleton.parent_indices(), rig.parent_indices())):
        raise ValueError("Convert to the 52-joint OmniMo skeleton before animating Mira.")
    if not len(clip) or not np.isfinite(clip.fps) or clip.fps <= 0:
        raise ValueError("Supply a nonempty motion at a positive frame rate.")
    if not np.isfinite(clip.poses).all() or not np.isfinite(clip.positions[:, 0]).all():
        raise ValueError("Supply finite SJS motion.")
    tags = clip.metadata.tags
    if (tags.get("up", "Y") != "Y" or tags.get("units", "m") != "m"
            or tags.get("handedness", "left") != "left"):
        raise ValueError("Use Y-up, left-handed SJS motion in metres.")


def _channels(clip, nodes):
    rest, base = _bind(nodes)
    bones = _bones()
    mirror = np.diag([-1., 1., 1.])
    world, target = {}, {}
    for j in clip.skeleton.joint_list:
        local = mirror @ clip.poses[:, j.index] @ mirror
        world[j.name] = local if j.parent is None else world[j.parent.name] @ local
        target[j.name] = world[j.name] @ base[j.name]
        parent = rest["Root"][1] if j.parent is None else target[j.parent.name]
        q = Rotation.from_matrix(parent.swapaxes(-1, -2) @ target[j.name]).as_quat()
        # Use a continuous quaternion hemisphere for interpolation.
        flips = np.sum(q[1:] * q[:-1], axis=1) < 0
        q[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
        yield rest[bones[j.name]][0], "rotation", q

    # Anchor at the avatar's bind pelvis. Preserve displacements in metres.
    i = rest["pelvis"][0]
    delta = (clip.positions[:, 0] - clip.positions[0, 0]) @ mirror
    yield i, "translation", delta @ rest["Root"][1] + nodes[i]["translation"]


def export_mira(clip, model: str | Path, out: str | Path) -> Path:
    """Create an animated GLB containing Mira's mesh and the supplied SJS motion."""
    dest = Path(out)
    if dest.suffix.lower() != ".glb":
        raise ValueError("Choose a new .glb output for Mira.")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh .glb output.")
    _validate(clip)
    raw = Path(model).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _MIRA_SHA256:
        raise ValueError("Expected the supported original talking-avatar-kit avatars/mira/mira.glb.")
    length = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + length])
    binary = bytearray(raw[28 + length:])
    channels: list[dict] = []
    samplers: list[dict] = []

    def append(array, kind):
        data = np.asarray(array, dtype="<f4")
        views, accessors = doc["bufferViews"], doc["accessors"]
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": data.nbytes})
        accessor = {"bufferView": len(views) - 1, "componentType": 5126,
                    "count": len(data), "type": kind}
        if kind == "SCALAR":
            accessor.update(min=[0.0], max=[float(data[-1])])
        accessors.append(accessor)
        binary.extend(data.tobytes())
        return len(accessors) - 1

    times = append(np.arange(len(clip) + 1) / clip.fps, "SCALAR")
    for node, path, values in _channels(clip, doc["nodes"]):
        idx = append(np.concatenate([values, values[-1:]]), "VEC4" if path == "rotation" else "VEC3")
        channels.append({"sampler": len(samplers), "target": {"node": node, "path": path}})
        samplers.append({"input": times, "output": idx, "interpolation": "LINEAR"})
    doc["animations"] = [{"name": "OmniMo", "channels": channels, "samplers": samplers}]
    doc["asset"]["copyright"] = CREDIT
    doc["buffers"][0]["byteLength"] = len(binary)
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary),
                                 len(header), b"JSON"))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)
    return dest.resolve()
