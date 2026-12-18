"""Synthetic references only. No corpus content is needed to exercise the joins."""

import hashlib
import json

import numpy as np
import pytest

from omnimo.convert import convert
from omnimo.datasets.builders import _overlay


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def amass(tmp_path):
    tree = tmp_path / "renamed motion"
    common = {"dataset": "amass", "version": "1.2.0"}
    totals = {"takes": 1, "frames": 60}
    put(tree / "dataset.json", {**common, "target_fps": 30, "totals": totals,
                                "constituent_datasets": {"KIT": totals}})
    take = {"sequence_id": "test/turn", "frames": 60, "frame_start": 0, "frame_end": 60}
    put(tree / "KIT/meta.json", {**common, "fps": 30, "total_frames": 60,
                                  "constituent_dataset": "KIT", "takes": [take]})
    np.savez(tree / "KIT/motion.npz", fps=np.float32(30),
             root=np.zeros((60, 3)), rotations=np.zeros((60, 52, 6)))
    return tree


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "labels"
    root.mkdir()
    (root / "index.csv").write_text(
        "source_path,new_name,start_frame,end_frame\n"
        "./pose_data/KIT/test/turn_poses.npy,a.npy,1,21\n"
        "./pose_data/KIT/test/turn_poses.npy,b.npy,0,80\n"
        "./pose_data/KIT/test/unavailable_poses.npy,c.npy,0,20\n",
        encoding="utf-8")
    return root


def join(name, raw, tree, **aux):
    out = raw.parent / name
    snapshot = {path: path.read_bytes() for path in tree.rglob("*") if path.is_file()}
    result = convert(name, raw, out, amass_tree=tree, **aux)
    assert result["type"] == "overlay"
    assert all(path.read_bytes() == data for path, data in snapshot.items())
    assert not list(out.rglob("*.npz"))
    summary = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    assert summary["partial"]
    assert summary["motion"]["metadata_sha256"]
    assert "root" not in summary["motion"]
    assert summary["totals"]["groups"] == 1
    items = json.loads((out / "KIT/meta.json").read_text(encoding="utf-8"))["records"]
    assert all(r["sequence_id"] == "test/turn" for r in items)
    return summary, items


def test_babel_clock_and_withheld(raw, amass):
    base = raw / "babel_v1.0_release"
    rec = {"babel_sid": 1, "feat_p": "KIT/synthetic/test/turn_poses.npz", "dur": 2}
    label = {"proc_label": "synthetic", "start_t": .5, "end_t": 1.5}
    labels = {"labels": [label]}
    put(base / "train.json", {"1": {**rec, "frame_ann": labels}})
    put(base / "extra_train.json", {"1": {**rec, "seq_anns": [labels]}})
    put(base / "test.json", {"2": {**rec, "babel_sid": 2, "seq_ann": None}})
    put(base / "val.json", {"3": {**rec, "babel_sid": 3, "dur": 10, "seq_ann": labels}})
    put(base / "extra_val.json", {})
    summary, (record,) = join("babel", raw, amass, groups=["KIT"])
    assert summary["requested_groups"] == ["KIT"]
    assert summary["excluded_reasons"] == {"labels withheld by the publisher": 1,
                                            "source frame rates disagree": 1}
    assert record["seq_anns"][0]["origin"] == "extra"
    segment = record["frame_anns"][0]["labels"][0]
    assert (segment["frame_start"], segment["frame_end"]) == (15, 45)


def test_humanml3d_exclusions(raw, amass):
    folder = raw / "HumanML3D"
    (folder / "texts").mkdir(parents=True)
    for key in ("a", "b", "c", "Ma"):
        (folder / f"texts/{key}.txt").write_text(
            "dummy#synthetic#nan#0\nshort#synthetic#0.2#0.4\n", encoding="utf-8")
    for name, keys in {"train": "a Ma", "val": "b", "test": "c"}.items():
        (folder / f"{name}.txt").write_text(keys, encoding="utf-8")
    summary, (record,) = join("humanml3d", raw, amass)
    assert summary["totals"]["considered"] == 4
    assert summary["excluded_reasons"] == {
        "mirrored sequence": 1, "sequence absent from processed/amass": 1,
        "crop overruns the take: source frame rates disagree": 1}
    assert record["split"] == "train"
    assert [(c["frame_start"], c["frame_end"]) for c in record["captions"]] == [(2, 32), (8, 14)]


def test_finemotion_buckets(raw, amass):
    for origin in ("human", "auto"):
        for kind, values in {"BPMSD": ["left", "right"], "BPMP": ["turn"]}.items():
            stem = f"{kind}_{origin}"
            parent = raw / stem if origin == "human" else raw
            put(parent / f"{stem}.json", {"a": values, "Ma": values, "b": values})
    index = raw / "index.csv"
    summary, records = join("finemotion", raw, amass, index=str(index))
    assert summary["index_sha256"] == hashlib.sha256(index.read_bytes()).hexdigest()
    assert summary["totals"]["excluded"] == 4
    assert {r["annotation"] for r in records} == {"auto", "human"}
    assert [(s["start"], s["end"]) for s in records[0]["snippets"]] == [(2, 17), (17, 32)]


@pytest.mark.parametrize("key,value", [
    ("dataset", "other"), ("version", "mismatch"), ("fps", 60),
    ("total_frames", 1), ("excluded", [{"sequence_id": "test/turn"}]),
])
def test_incompatible_amass(amass, key, value):
    path = amass / "KIT/meta.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    put(path, {**data, key: value})
    with pytest.raises(ValueError, match="--amass-tree"):
        _overlay.validate_amass_tree(amass)


def test_contradictory_archive_clock(amass):
    np.savez(amass / "KIT/motion.npz", fps=np.float32(60),
             root=np.zeros((60, 3)), rotations=np.zeros((60, 52, 6)))
    with pytest.raises(ValueError, match="--amass-tree"):
        _overlay.validate_amass_tree(amass)


def test_duplicate_humanml3d_index(raw):
    with (raw / "index.csv").open("a", encoding="utf-8") as file:
        file.write("./pose_data/KIT/test/other_poses.npy,a.npy,0,20\n")
    with pytest.raises(ValueError, match="duplicate IDs"):
        _overlay.check_index(raw / "index.csv")


def test_empty_join_fails(raw, amass):
    for name in ("train", "val", "test", "extra_train", "extra_val"):
        put(raw / f"babel_v1.0_release/{name}.json", {})
    with pytest.raises(ValueError, match="--amass-tree"):
        convert("babel", raw, raw.parent / "no-tree")
    assert not (raw.parent / "no-tree").exists()
    with pytest.raises(ValueError, match="Builder failed|No annotations"):
        join("babel", raw, amass)
    assert not (raw.parent / "babel/dataset.json").exists()
