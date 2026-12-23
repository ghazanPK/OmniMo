"""Synthetic files only. No corpus or model required."""

import json
import wave

from omnimo.catalog import CATALOG, validate

HEADER = """HIERARCHY
ROOT Test
{
 OFFSET 0 0 0
 CHANNELS 3 Xrotation Yrotation Zrotation
 End Site { OFFSET 0 1 0 }
}
MOTION
Frames: 1
Frame Time: 0.0333333
0 0 0
"""


def put(path, text="placeholder"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")
    return path


def test_inventory(tmp_path):
    assert len(json.loads(json.dumps(CATALOG))) == 22
    for name, entry in CATALOG.items():
        assert entry["id"] == name and entry["fetch"] == (name == "100style")
        assert not validate(name, tmp_path)["ok"]
    assert not validate("unknown", tmp_path)["ok"]
    assert not list(tmp_path.iterdir())


def test_styles(tmp_path):
    raw = tmp_path / "inner folder"
    put(raw / "Turn/Turn_A.bvh", HEADER)
    put(raw / "__MACOSX/bad.bvh")
    put(raw / "Turn/._bad.bvh")
    put(raw / "frame_cuts.csv")
    assert not validate("100style", raw)["ok"]
    (raw / "frame_cuts.csv").unlink()
    put(raw / "Frame_Cuts.csv")
    assert validate("100style", raw, styles=["Turn"])["ok"]
    assert not validate("100style", tmp_path)["ok"]
    assert not validate("100style", raw, styles=["turn"])["ok"]
    put(raw / "Turn/Wrong_A.bvh", HEADER)
    assert not validate("100style", raw)["ok"]


def test_beat2(tmp_path, monkeypatch):
    raw = tmp_path / "v2"
    stem = "1_synthetic_0"
    for folder, suffix in [("textgrid", ".TextGrid"), ("sem", ".txt"),
                           ("smplxflame_30", ".npz")]:
        put(raw / folder / (stem + suffix))
    split = put(raw / "train_test_split.csv", f"id,type\n{stem},train\n")
    audio = put(raw / "wave16k" / (stem + ".wav"))
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        wav.writeframes(bytes(32))
    model = put(tmp_path / "SMPLX_NEUTRAL_2020.npz")
    monkeypatch.setenv("OMNIMO_SMPLX_MODEL", str(model))
    labels = tmp_path / "v1"
    result = validate("beat2", raw)
    assert "--beat-v1" in str(result["errors"]) and stem not in json.dumps(result)
    put(labels / "2" / (stem + ".csv"))
    assert not validate("beat2", raw, beat_v1=labels)["ok"]
    put(labels / "1" / (stem + ".csv"))
    assert validate("beat2", raw, beat_v1=labels)["ok"]
    assert not validate("beat2", raw, beat_v1=labels, model=split)["ok"]
    put(split, "id,type\n")
    assert not validate("beat2", raw, beat_v1=labels)["ok"]


def test_pointer_and_file_scope(tmp_path):
    path = put(tmp_path / "walk1_subject1.bvh", "version https://git-lfs.github.com/spec/v1")
    assert not validate("lafan1", tmp_path)["ok"]
    assert not validate("pymo", path)["ok"]
    put(path, HEADER)
    assert validate("pymo", path)["ok"]
    assert validate("lafan1", tmp_path)["ok"]

