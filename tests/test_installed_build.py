import shutil
from pathlib import Path

import pytest

from omnimo import load_dataset
from omnimo.convert import convert, protect
from omnimo import provenance


def test_no_consumer_git(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance,"_REPO",tmp_path)
    monkeypatch.setattr(provenance.subprocess,"run",lambda *a,**kw:pytest.fail("unexpected git"))
    assert provenance._git("status") is None


def test_guards(tmp_path):
    source = tmp_path / "raw"
    for target in [source,source/"child",tmp_path,tmp_path/"processed"/"tree"/"child"]:
        with pytest.raises((ValueError,FileExistsError)):
            protect(source,target)


def test_subset(tmp_path, monkeypatch, capsys):
    from runpy import run_path
    raw = tmp_path/"my raw"
    dest = tmp_path/"new tree"
    run_path(str(Path(__file__).parents[1]/"tutorials/style_fixture.py"))["fixture"](raw)
    result = convert("100style",raw,dest,styles=["Zombie"],progress=True)
    import json
    import sys
    import omnimo
    from omnimo.cli import main
    monkeypatch.setattr(sys, "argv", ["omnimo", "datasets", "inspect", str(dest), "--json"])
    assert main() == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["version"] == omnimo.__version__
    assert inspected["recipe_version"] == "1.1.0"
    assert result["partial"] and result["totals"]["takes"]==1
    assert result["totals"]["frames"]==72
    with pytest.raises(FileExistsError):
        convert("100style",raw,dest)
    renamed = tmp_path/"renamed"
    shutil.move(dest,renamed)
    ds = load_dataset(renamed)
    assert ds.config_path.name=="100style.yaml"
    take,i,j = ds.windows(64,8)[0]
    assert take.rotations[i:j].shape==(64,52,6)
    assert take.root[i:j].shape==(64,3)
