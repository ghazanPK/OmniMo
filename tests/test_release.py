"""Public entry points, generated data and authority boundaries."""
import importlib
import json
from pathlib import Path
import socket
import sys
import zipfile

import numpy as np
import pytest
import yaml

import omnimo as om
from omnimo import cli
from omnimo.catalog import CATALOG
from omnimo.datasets.build import load_config
from omnimo.datasets.builders import build_amass, build_beat, build_beat2, build_twh
from omnimo.pipeline.preprocessing import (
    Flatten, Pipeline, RemoveConstants, RootMotion, SelectFeatures, StandardScaler, ToArray,
)


def test_drivers():
    for key, row in CATALOG.items():
        if row["type"] != "file":
            driver = importlib.import_module("omnimo.datasets.builders.build_" + key)
            recipe = Path(driver.__file__).parents[1] / "recipes" / (key + ".yaml")
            assert yaml.safe_load(recipe.read_text(encoding="utf-8"))["name"] == key
            assert callable(driver.build if row["overlay"] else driver.main)


def test_clocks_and_shapes(tmp_path):
    path = tmp_path / "take.npz"
    np.savez(path, poses=np.zeros((3, 165)), mocap_frame_rate=30.)
    assert build_amass._npz_header(path) == (3, 30)
    assert build_beat2._npz_header(path, 165) == (3, 30)
    np.savez(path, poses=np.zeros((3, 165)), mocap_frame_rate=0.)
    assert build_beat2._npz_header(path, 165) is None
    np.savez(path, poses=np.zeros((3, 24)))
    assert build_amass._npz_header(path) is None
    assert build_beat2._npz_header(path, 165) is None
    motion = tmp_path / "bad.bvh"
    motion.write_text("Frames: 0")
    assert build_beat._bvh_header(motion) is None


def test_model_override(tmp_path, monkeypatch):
    recipes = Path(build_beat2.__file__).parents[1] / "recipes"
    model = tmp_path / "model.npz"
    model.touch()
    monkeypatch.setenv("OMNIMO_SMPLX_MODEL", str(tmp_path/"invalid"))
    monkeypatch.setenv("OMNIMO_BUILD_INPUTS", json.dumps(dict(
        raw=str(tmp_path), beat_v1=str(tmp_path), model=str(model))))
    monkeypatch.setenv("OMNIMO_SCRATCH",str(tmp_path))
    config = load_config(recipes/"beat2.yaml", __file__, tmp_path/"new", for_build=True)
    assert config["smplx_model"] == str(model)
    config = load_config(recipes/"beat.yaml", __file__, tmp_path/"new", for_build=True)
    assert config["roots"]["sem"] == str(tmp_path)


def test_archive_member(tmp_path):
    archive = tmp_path / "take.zip"
    with zipfile.ZipFile(archive, "w") as f:
        f.writestr("../outside.bvh", "bad")
        with pytest.raises(ValueError):
            list(build_twh.checked_members(f))
    assert not (tmp_path / "outside.bvh").exists()


def test_cli_offline(tmp_path, monkeypatch, capsys):
    def forbid(*args, **kwargs):
        pytest.fail("unexpected connection")
    monkeypatch.setattr(socket, "create_connection", forbid)
    def call(command, status):
        monkeypatch.setattr(sys, "argv", ["omnimo", "datasets", *command, "--json"])
        assert cli.main() == status
        return json.loads(capsys.readouterr().out)
    fetch = ["fetch", "beat2", "--dest", str(tmp_path/"new")]
    assert call(fetch, 2)["kind"] == "unsupported_acquisition"
    assert call(fetch + ["--dry-run"], 0)["requests"] == []
    assert not call(["build", "beat2"], 2)["ok"]
    assert not list(tmp_path.iterdir())
    raw = tmp_path / "data"
    raw.mkdir()
    (raw / "instructions.txt").write_text("Upload all files to another computer")
    result = call(["validate","beat2","--raw", str(raw)],2)
    assert "--beat-v1" in str(result) and "Upload" not in str(result)
    assert list(tmp_path.iterdir()) == [raw]


def test_reversible():
    train = [om.demo()[:8], om.demo()[:27]]
    model = Pipeline([ToArray(), SelectFeatures([3, 1, 0]), Flatten(),
                      RemoveConstants(), StandardScaler()])
    batch = model.fit_transform(train)
    other = model.fit(train).transform(train)
    for a,b in zip(batch,other,strict=True):
        np.testing.assert_allclose(a,b)
    for a,b in zip(train, model.inverse_transform(batch),strict=True):
        np.testing.assert_allclose(a.poses,b.poses,atol=1e-6)
    for frame in ("world","body"):
        step = RootMotion(frame)
        result = step.inverse_transform(step.fit_transform(train))
        np.testing.assert_allclose(result[1].positions,train[1].positions,atol=1e-6)
