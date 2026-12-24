"""Exercise the tutorials with generated takes only."""
import runpy
import sys
from pathlib import Path

import pytest

import omnimo as om
from tutorials.training.prepare import prepare

SCRIPTS = Path(__file__).resolve().parents[1] / "tutorials" / "training"


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("training") / "arm demo"
    prepare(root)
    return root


def test_prepare_and_split(tree):
    train = om.load_dataset(tree, split="train", raw_root=tree / "raw")
    val = om.load_dataset(tree, split="val")
    assert {t.id for t in train.takes}.isdisjoint(t.id for t in val.takes)
    assert len(train.windows(24, 24)) == 16
    assert len(val.windows(24, 24)) == 8
    assert all(t.audio.is_file() and t.entry["caption"] for t in train.takes)
    with pytest.raises(FileExistsError):
        prepare(tree)


@pytest.mark.parametrize("script", ["motion_vae", "text_to_motion", "audio_to_motion"])
def test_one_epoch(tree, script, monkeypatch, capsys, tmp_path):
    pytest.importorskip("torch")
    import numpy as np

    monkeypatch.syspath_prepend(str(SCRIPTS))
    import common

    predictions = []
    monkeypatch.setattr(common, "export_mira", lambda clip, model, out: predictions.append(clip))
    path = str(SCRIPTS / f"{script}.py")
    monkeypatch.setattr(sys, "argv", [path, str(tree), "--epochs", "1",
                                     "--mira", "model.glb", "--out", str(tmp_path / "pred.glb")])
    runpy.run_path(path, run_name="__main__")
    clip, = predictions
    assert clip.poses.shape == (24, 52, 3, 3)
    np.testing.assert_allclose(np.linalg.det(clip.poses), 1, atol=1e-5)
    np.testing.assert_allclose(clip.positions[0, 0], 0)
    output = capsys.readouterr().out
    assert "16 train, 8 val" in output
    assert "-> (24, 315)" in output
    assert "Scored features: 315 of 315" in output
    assert "Epoch 1  train=" in output and "  val=" in output


def test_conditions_use_the_right_take_and_time(tree):
    torch = pytest.importorskip("torch")
    from tutorials.training.audio_to_motion import audio
    from tutorials.training.text_to_motion import Caption

    train = om.load_dataset(tree, split="train", raw_root=tree / "raw")
    left, right = train.takes[:2]
    features = audio(right, 0, 48)
    torch.testing.assert_close(audio(right, 13, 37), features[13:37])
    assert features[:, 1].sum() > features[:, 0].sum()
    assert audio(left, 0, 24)[:, 0].sum() > features[:, 0].sum()
    with pytest.raises(ValueError, match="coverage"):
        audio(left, 90, 100)

    encode = Caption(train)
    assert not torch.equal(encode(left, 0, 24), encode(right, 0, 24))
    unseen = om.load_dataset(tree, split="val").takes[0]
    unseen.entry["caption"] = "unseen"
    assert encode(unseen, 0, 24)[0] == 1
    del unseen.entry["caption"]
    with pytest.raises(ValueError, match="caption"):
        encode(unseen, 0, 24)
