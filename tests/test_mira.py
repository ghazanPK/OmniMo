"""Exercise retargeting with a generated joint tree, without any model files."""
import hashlib
import json
import struct

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import omnimo as om
from omnimo import mira


def test_wave_panel_only_for_original_motion(tmp_path):
    clip = om.demo()
    page = clip.preview(tmp_path / "wave.html", frame=75).read_text("utf8")
    assert 'id="mira"' in page and "data:image/webp;base64," in page
    assert "CC BY 4.0" in page and "fetch(" not in page
    assert 'id="mira"' not in clip.preview(tmp_path / "compare.html", compare=clip).read_text("utf8")
    clip.poses[0, 0] = clip.poses[1, 0]
    assert 'id="mira"' not in clip.preview(tmp_path / "edit.html").read_text("utf8")


def test_guardrails(tmp_path):
    clip = om.demo()
    model = tmp_path / "unknown.glb"
    model.write_bytes(b"unrecognized")
    path = tmp_path / "out.glb"
    with pytest.raises(FileExistsError):
        mira.export_mira(clip, model, model)
    with pytest.raises(ValueError, match="supported original"):
        mira.export_mira(clip, model, path)
    clip.fps = 0
    with pytest.raises(ValueError, match="frame rate"):
        mira.export_mira(clip, model, path)
    clip.fps = 30
    clip.skeleton.joint_list[0].name = "Custom"
    with pytest.raises(ValueError, match="52-joint"):
        mira.export_mira(clip, model, path)
    assert not path.exists()


def test_animated_glb(tmp_path, monkeypatch):
    clip = om.demo()
    rig = clip.skeleton
    names = mira._bones()
    assert len(set(names.values())) == 52
    nodes = [{"name": "Armature", "children": [1]}, {"name": "Root", "children": [2]}]
    for j, offset in zip(rig.joint_list, rig.offsets()):
        nodes.append({"name": names[j.name], "children": [2 + c.index for c in j.children],
                      "translation": (offset * [-1, 1, 1]).tolist()})
    doc = {"asset": {"version": "2.0"}, "nodes": nodes, "buffers": [{"byteLength": 4}],
           "bufferViews": [], "accessors": []}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    raw = (struct.pack("<4sIII4s", b"glTF", 2, 32 + len(text), len(text), b"JSON") +
           text + struct.pack("<I4s", 4, b"BIN\0") + b"test")
    model = tmp_path / "fixture.glb"
    model.write_bytes(raw)
    monkeypatch.setattr(mira, "_MIRA_SHA256", hashlib.sha256(raw).hexdigest())
    out = mira.export_mira(clip, model, tmp_path / "animated.glb").read_bytes()
    _, version, total, n = struct.unpack_from("<4sIII", out)
    assert version == 2 and total == len(out) and out[28+n:32+n] == b"test"
    doc = json.loads(out[20:20+n])
    assert "CC BY 4.0" in doc["asset"]["copyright"]
    animation = doc["animations"][0]
    assert len(animation["channels"]) == len(animation["samplers"]) == 53
    assert doc["accessors"][0]["max"] == [5.0]
    mirror = np.diag([-1, 1, 1])
    for channel in animation["channels"]:
        target = channel["target"]
        sampler = animation["samplers"][channel["sampler"]]
        a = doc["accessors"][sampler["output"]]
        offset = doc["bufferViews"][a["bufferView"]]["byteOffset"]
        values = np.frombuffer(out, "<f4", a["count"] * int(a["type"][-1]),
                               28 + n + offset).reshape(a["count"], -1)
        np.testing.assert_equal(values[-1], values[-2])
        if target["path"] == "rotation":
            local = clip.poses[:, target["node"] - 2]
            np.testing.assert_allclose(Rotation.from_quat(values[:-1]).as_matrix(),
                                       mirror @ local @ mirror, atol=1e-6)
        else:
            np.testing.assert_allclose(values[:-1], (clip.positions[:, 0] -
                                       clip.positions[0, 0]) @ mirror, atol=1e-6)
