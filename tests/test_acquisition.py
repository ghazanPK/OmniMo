"""No real network requests, files or publisher contents are needed."""

import hashlib
import io
import json
import stat
import sys
import zipfile

import pytest

from omnimo import acquisition as acq
from omnimo import cli
from omnimo.catalog import public_datasets
from omnimo.mcp import Session


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("unexpected publisher request")

    monkeypatch.setattr(acq.http.client, "HTTPSConnection", deny)
    monkeypatch.setattr(acq, "_LIMIT", 100_000)


def sample():
    with io.BytesIO() as data:
        with zipfile.ZipFile(data, "w") as z:
            z.writestr("tiny/Walk/Walk_FR.bvh", "synthetic")
            z.writestr("tiny/Frame_Cuts.csv", "cuts")
            z.writestr("tiny/unused.txt", "ignored")
        return data.getvalue()


def publisher(monkeypatch, data, status=200, **headers):
    requested = []

    class Reply(io.BytesIO):
        def getheader(self, name, default):
            return headers.get(name, default)

    class Server:
        def __init__(self, host, timeout):
            assert host == "zenodo.org" and timeout > 0

        def request(self, method, path, headers):
            assert method == "GET" and path == "/records/8127870/files/100STYLE.zip?download=1"
            requested.append(headers)

        def getresponse(self):
            r = Reply(data)
            r.status = status
            return r

        def close(self):
            pass

    monkeypatch.setattr(acq.http.client, "HTTPSConnection", Server)
    return requested


def session(root, download=None, write=False):
    server = Session(root, write, download)

    def request(method, **params):
        return server.dispatch({"id": 1, "jsonrpc": "2.0", "method": method, "params": params})

    request("initialize", protocolVersion="2025-06-18")
    server.dispatch({"method": "notifications/initialized", "jsonrpc": "2.0"})

    def invoke(name, **args):
        reply = request("tools/call", name=name, arguments=args)
        if "error" in reply:
            return reply
        return reply["result"].get("structuredContent", reply["result"])

    return invoke


def test_public_catalog_offline(tmp_path):
    invoke = session(tmp_path)
    records = invoke("list_public_datasets")
    assert records["enabled_downloads"] == []
    assert records["datasets"] == public_datasets()
    assert len(records["datasets"]) == 20
    assert len(invoke("list_public_datasets", kind="motion")["datasets"]) == 17
    assert {x["id"] for x in public_datasets("overlay")} == {"humanml3d", "finemotion", "babel"}
    for row in records["datasets"]:
        assert row["source"].startswith("https://")
        assert row["fetch"] == (row["id"] == "100style")
        detail = invoke("catalog", id=row["id"])
        assert detail["dataset"]["required"]
        assert not detail["download_enabled"]
        if not row["fetch"]:
            with pytest.raises(acq.AcquisitionError):
                acq.fetch(row["id"], tmp_path / "new")
    assert invoke("list_public_datasets", kind="file")["isError"]
    assert not list(tmp_path.iterdir())


def test_default_deny_and_plan(tmp_path, monkeypatch, capsys):
    for write in (False, True):
        assert "error" in session(tmp_path, write=write)(
            "fetch_dataset", id="100style", confirm=True
        )
    invoke = session(tmp_path, "100style")
    assert invoke("list_public_datasets")["enabled_downloads"] == ["100style"]
    plan = invoke("fetch_dataset", id="100style")
    assert not plan["downloaded"] and plan["publisher_md5"] == "3cf627852fd8192024c04a8d0ef49583"
    for args in (
        {"id": "beat2"},
        {"id": "../100style"},
        {"id": "100style", "url": "file:///"},
        {"id": "100style", "confirm": "true"},
        {"id": "100style", "dest": "../sibling"},
    ):
        assert invoke("fetch_dataset", **args)["isError"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "omnimo",
            "datasets",
            "fetch",
            "100style",
            "--dry-run",
            "--dest",
            str(tmp_path / "new"),
            "--json",
        ],
    )
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)["requests"] == plan["requests"]
    assert not list(tmp_path.iterdir())


def test_explicit_mcp_fetch(tmp_path, monkeypatch):
    data = sample()
    calls = publisher(monkeypatch, data)
    monkeypatch.setattr(acq, "_MD5", hashlib.md5(data, usedforsecurity=False).hexdigest())
    invoke = session(tmp_path, "100style")
    reply = invoke("fetch_dataset", id="100style", confirm=True, extract=True)
    assert reply["verified"] and reply["downloaded"] and reply["cuts_present"]
    assert str(tmp_path) not in json.dumps(reply)
    raw = tmp_path / reply["raw_root"]
    assert (raw / "Walk" / "Walk_FR.bvh").read_text() == "synthetic"
    assert not (raw / "unused.txt").exists()
    assert invoke("fetch_dataset", id="100style", confirm=True)["isError"]
    assert (tmp_path / "100style" / "100STYLE.zip").read_bytes() == data
    assert calls == [{}]


def test_resume_rejects_unrelated_file(tmp_path):
    partial = tmp_path / ".new.100STYLE.zip.part"
    partial.write_bytes(b"unrelated")
    with pytest.raises(acq.AcquisitionError, match="not a ZIP"):
        acq.fetch("100style", tmp_path / "new", resume=True)
    assert partial.read_bytes() == b"unrelated"


def test_resume_verified_archive(tmp_path, monkeypatch):
    data = sample()
    n = len(data)
    monkeypatch.setattr(acq, "_MD5", hashlib.md5(data, usedforsecurity=False).hexdigest())
    dest = tmp_path / "new"
    publisher(monkeypatch, data[:12], **{"Content-Length": str(n)})
    with pytest.raises(acq.AcquisitionError, match="Incomplete"):
        acq.fetch("100style", dest)
    assert not dest.exists()
    with pytest.raises(FileExistsError):
        acq.fetch("100style", dest)
    with pytest.raises(acq.AcquisitionError, match="range"):
        acq.fetch("100style", dest, resume=True)
    calls = publisher(monkeypatch, data[12:], 206, **{"Content-Range": f"bytes 12-{n - 1}/{n}"})
    assert acq.fetch("100style", dest, resume=True)["verified"]
    assert calls == [{"Range": "bytes=12-"}]
    assert list(dest.iterdir()) == [dest / "100STYLE.zip"]


@pytest.mark.parametrize(
    ("status", "headers"), [(302, {}), (403, {}), (200, {}), (200, {"Content-Length": "500000"})]
)
def test_no_published_output_on_failure(tmp_path, monkeypatch, status, headers):
    publisher(monkeypatch, b"incorrect", status, **headers)
    with pytest.raises(acq.AcquisitionError):
        acq.fetch("100style", tmp_path / "new", extract=True)
    assert not list(tmp_path.iterdir())


def test_wrong_checksum_prevents_extraction(tmp_path, monkeypatch):
    publisher(monkeypatch, sample())
    with pytest.raises(acq.AcquisitionError, match="checksum mismatch"):
        acq.fetch("100style", tmp_path / "new", extract=True)
    assert [p.name for p in tmp_path.iterdir()] == [".new.100STYLE.zip.part"]


@pytest.mark.parametrize(
    "entry", ["../escape.bvh", "/absolute.bvh", r"..\escape.bvh", "bad:stream", "link"]
)
def test_zip_preflight(tmp_path, entry):
    with zipfile.ZipFile(tmp_path / "test.zip", "w") as z:
        z.writestr("style/a.bvh", "a")
        item = zipfile.ZipInfo(entry)
        if entry == "link":
            item.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(item, "bad")
    with pytest.raises(acq.AcquisitionError):
        acq._unpack(tmp_path / "test.zip", tmp_path / "out")
    assert not (tmp_path / "out").exists()
