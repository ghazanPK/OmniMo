"""Build local fixtures through the same converters as the corpus tutorials."""
import json
import runpy
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import omnimo as om
from omnimo.convert import convert
from omnimo.datasets.build import GroupBuffer
from omnimo.provenance import build_stamp
from tests import test_bvh_builders as bvh
from tutorials.style_fixture import fixture
from tutorials.training.sources import caption_splits, load_splits

SCRIPTS = Path(__file__).resolve().parents[1] / "tutorials" / "training"


@pytest.fixture(scope="module")
def styles(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("styles")
    raw = tmp / "raw"
    fixture(raw)
    (raw / "Akimbo").mkdir()
    shutil.copyfile(raw / "Zombie/Zombie_BR.bvh", raw / "Akimbo/Akimbo_BR.bvh")
    cuts = raw / "Frame_Cuts.csv"
    cuts.write_text(cuts.read_text() + cuts.read_text().splitlines()[1].replace("Zombie", "Akimbo") + "\n")
    convert("100style", raw, tmp / "tree", styles=["Zombie", "Akimbo"], progress=True)
    return tmp / "tree"


@pytest.fixture(scope="module")
def beat(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("speakers")
    raw = tmp / "english"
    for speaker in ("1", "2"):
        stem = raw / speaker / f"{speaker}_demo_0_1_1"
        # Exercise the actual BEAT mapping on a generated hierarchy.
        bvh.synthetic_bvh(stem.with_suffix(".bvh"), "beat")
        bvh.audio(stem.with_suffix(".wav"))
        for suffix, text in ((".txt", "\n"), (".csv", "00_netural,0,1,1,0"),
                             (".TextGrid", "item []:\n"), (".json", "{}")):
            stem.with_suffix(suffix).write_text(text)
    convert("beat", raw, tmp / "tree", groups=["1", "2"], progress=True)
    return tmp / "tree"


@pytest.fixture(scope="module")
def captions(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("captions")
    motion, raw, overlay = tmp / "motion", tmp / "labels", tmp / "layer"
    stamp = build_stamp()
    config = {"name": "amass", "version": "1.2.0", "__stamp__": stamp}
    buffer = GroupBuffer(180, 30)
    takes = []
    folder = raw / "HumanML3D"
    (folder / "texts").mkdir(parents=True)
    index = ["source_path,new_name,start_frame,end_frame"]
    for i, split in enumerate(("train", "val", "test")):
        a, b = buffer.append(om.demo()[i:i + 60])
        takes.append({"sequence_id": f"toy/{i}", "frames": 60, "frame_start": a, "frame_end": b})
        index.append(f"./pose_data/KIT/toy/{i}_poses.npy,{i}.npy,2,38")
        (folder / f"{split}.txt").write_text(str(i))
        (folder / f"texts/{i}.txt").write_text(f"raise {i}#toy#0.2#1.2\nlower#toy#0#0\n")
    (raw / "index.csv").write_text("\n".join(index))
    buffer.write(motion / "KIT", meta={"takes": takes, "constituent_dataset": "KIT"}, config=config)
    totals = {"takes": 3, "frames": 180}
    summary = {"dataset": "amass", "version": "1.2.0", "target_fps": 30, "totals": totals,
               "constituent_datasets": {"KIT": totals}, "built_by": stamp}
    (motion / "dataset.json").write_text(json.dumps(summary))
    convert("humanml3d", raw, overlay, amass_tree=motion, progress=True)
    return motion, overlay


def test_styles_and_speakers(styles, beat):
    for name, root, a, b in (("100style", styles, "Akimbo", "Zombie"), ("beat", beat, "1", "2")):
        args = SimpleNamespace(root=root, train_groups=[a], val_groups=[b], raw_root=root.parent)
        train, val = load_splits(args, name)
        assert train.groups[0].id == a and val.groups[0].id == b
        assert train.takes[0].rotations.shape[1:] == (52, 6)
        if name == "beat":
            assert train.takes[0].audio.is_file()
        args.val_groups = [a]
        with pytest.raises(ValueError, match="separate"):
            load_splits(args, name)


def test_timed_captions(captions, tmp_path):
    motion, overlay = captions
    train, val = caption_splits(motion, overlay, 24)
    assert [t.entry["caption"] for t in train.takes] == ["raise 0", "lower"]
    assert val.takes[0].entry["caption"] == "raise 1"
    assert (val.takes[0].frame_start, val.takes[0].frame_end) == (69, 99)
    assert len(val.windows(24, 24)) == 3
    source = om.load_dataset(motion).takes[1]
    np.testing.assert_array_equal(val.takes[0].rotations, source.rotations[9:39])
    wrong = tmp_path / "other"
    shutil.copytree(overlay, wrong)
    (wrong / "dataset.json").write_text('{"dataset":"humanml3d","motion":{}}')
    with pytest.raises(ValueError, match="exact AMASS"):
        caption_splits(motion, wrong, 24)


def test_overlap_is_withheld(captions, tmp_path):
    motion, overlay = captions
    layer = tmp_path / "overlap"
    shutil.copytree(overlay, layer)
    path = layer / "KIT/meta.json"
    data = json.loads(path.read_text())
    # A second ID assigns the same source frames to the test split.
    data["records"].append({**data["records"][0], "split": "test", "hml3d_id": "other"})
    path.write_text(json.dumps(data))
    train, val = caption_splits(motion, layer, 24)
    assert not train.takes and len(val.takes) == 2


def test_body_and_root_mask(styles):
    torch = pytest.importorskip("torch")
    from tutorials.training.common import Pairs, mse

    data = Pairs(om.load_dataset(styles, groups=["Akimbo"]), 24)
    x, y = data[0]
    assert x.shape == (24, 315)
    assert data.valid[:132].all() and data.valid[-3:].all()
    assert not data.valid[132:-3].any()
    assert not y[0, -3:].any() and y[-1, -3:].abs().sum() > 0
    # Changing only the missing fingers must have zero effect on reconstruction.
    prediction = x.clone()
    prediction[:, 132:-3] = 10
    assert mse(torch.nn.Identity(), prediction, y, data.valid) == 0


def test_corpus_training(styles, beat, captions, monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    motion, overlay = captions
    for script, root, options, scored in (
        ("motion_vae", styles, ["--train-groups", "Akimbo", "--val-groups", "Zombie"], 135),
        ("audio_to_motion", beat, ["--train-groups", "1", "--val-groups", "2",
                                  "--raw-root", str(beat.parent)], 315),
        ("text_to_motion", motion, ["--humanml3d", str(overlay)], 309),
    ):
        path = str(SCRIPTS / f"{script}.py")
        monkeypatch.setattr(sys, "argv", [path, str(root), *options, "--epochs", "1", "--max-batches", "1"])
        runpy.run_path(path, run_name="__main__")
        output = capsys.readouterr().out
        assert f"Scored features: {scored} of 315" in output
        assert "Epoch 1  train=" in output and "  val=" in output
