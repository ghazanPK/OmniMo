"""Exercise the actual stdio boundary and the existing motion readers and viewer."""

import json
import subprocess
import sys
from zipfile import ZipFile

import pytest

import omnimo
from omnimo.mcp import Session


def request(method, **params):
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}


def call(name, **arguments):
    return request("tools/call", name=name, arguments=arguments)


def start(version="2025-06-18"):
    return [
        request(
            "initialize",
            protocolVersion=version,
            capabilities={},
            clientInfo={"name": "test", "version": "1"},
        ),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
    ]


def exchange(root, messages, *flags):
    cmd = [
        sys.executable,
        "-c",
        "from omnimo.cli import main; raise SystemExit(main())",
        "mcp",
        "--root",
        str(root),
        *flags,
    ]
    stream = "".join(json.dumps(m) + "\n" for m in messages)
    process = subprocess.run(
        cmd, input="bad json\n" + stream, capture_output=True, timeout=60, text=True, check=True
    )
    assert str(root) not in process.stdout
    replies = [json.loads(line) for line in process.stdout.splitlines()]
    assert replies[0]["error"]["code"] == -32700
    assert len(replies) == 1 + sum("id" in m for m in messages)
    return replies[1:]


def test_stdio_download_opt_in_only_plans_by_default(tmp_path):
    messages = [
        *start(),
        request("tools/list"),
        call("fetch_dataset", id="100style", extract=True),
        call("fetch_dataset", id="amass"),
    ]
    _, listing, plan, denied = exchange(tmp_path, messages, "--allow-download", "100style")
    tools = {t["name"]: t for t in listing["result"]["tools"]}
    assert "preview_motion" not in tools and "export_motion" not in tools
    assert tools["fetch_dataset"]["annotations"]["openWorldHint"]
    info = plan["result"]["structuredContent"]
    assert info["extract"] and not info["downloaded"]
    assert denied["result"]["isError"]
    assert not list(tmp_path.iterdir())


def test_read_only_rig_report(tmp_path):
    from tutorials.style_fixture import fixture

    fixture(tmp_path)
    source = tmp_path / "Zombie" / "Zombie_BR.bvh"
    before = source.read_bytes()
    messages = [
        *start(),
        call("inspect_motion", source=source.name, mapping_reference="100style"),
        call("inspect_motion", mapping_reference="sjs"),
        call("inspect_motion", mapping_reference="unknown"),
    ]
    _, info, demo, bad = exchange(source.parent, messages)
    clip = info["result"]["structuredContent"]
    report = clip["mapping"]
    assert len(report["source_parents"]) == len(clip["joints"])
    assert len(report["sjs_joints"]) == len(report["sjs_parents"]) == 52
    assert report["candidate_mapping"]["LeftShoulder"] == report["sjs_joints"][7] == "LeftUpperArm"
    assert "Chest3" in report["unmatched_source"] and len(report["unfilled_sjs"]) == 30
    assert demo["result"]["structuredContent"]["mapping"]["unfilled_sjs"] == []
    assert bad["result"]["isError"]
    assert source.read_bytes() == before and list(source.parent.iterdir()) == [source]


def test_stdio_read_only(tmp_path):
    messages = [
        request("tools/list"),
        *start(),
        request("ping"),
        request("tools/list"),
        call("inspect_motion"),
        call("catalog"),
        call("catalog", id="babel"),
        call("preview_motion", out="a.html"),
        request("unknown"),
    ]
    messages[0]["id"] = "early"
    early, init, ping, listing, info, catalog, detail, denied, unknown = exchange(
        tmp_path, messages
    )
    assert early["id"] == "early" and "error" in early
    assert init["result"]["serverInfo"]["version"] == omnimo.__version__
    assert ping["result"] == {}
    tools = listing["result"]["tools"]
    assert {t["name"] for t in tools} == {
        "inspect_motion", "motion_contacts", "catalog", "list_public_datasets"
    }
    assert all(t["annotations"]["readOnlyHint"] for t in tools)
    result = info["result"]
    assert result["structuredContent"] == json.loads(result["content"][0]["text"])
    assert result["structuredContent"]["frames"] == 150
    assert "RightHand" in result["structuredContent"]["joints"]
    assert "babel" in catalog["result"]["structuredContent"]["datasets"]
    assert detail["result"]["structuredContent"]["dataset"]["overlay"]
    assert denied["error"]["code"] == -32602
    assert unknown["error"]["code"] == -32601
    assert not list(tmp_path.iterdir())


def test_stdio_motion_workflow(tmp_path):
    contact = {"joints": ["LeftFoot", "Missing"], "ground": 0.07}
    messages = [
        *start(),
        call("export_motion", out="wave.omni"),
        call("export_motion", source="wave.omni", out="wave.bvh"),
        call("motion_contacts", source="wave.omni", **contact),
        call("motion_contacts", source="wave.bvh", **contact),
        call(
            "preview_motion",
            source="wave.omni",
            compare="wave.bvh",
            frame=40,
            out="pair.html",
            **contact,
        ),
        call("preview_motion", out="pose.svg"),
        call("preview_motion", out="pair.html"),
        call("export_motion", out="wave.bvh"),
    ]
    replies = exchange(tmp_path, messages, "--allow-write")
    saved, bvh, masks, native, pair, svg, conflict, existing = [r["result"] for r in replies[1:]]
    assert saved["structuredContent"]["path"] == "wave.omni"
    assert bvh["structuredContent"]["frames"] == 150
    data = masks["structuredContent"]["contacts"]
    assert data["LeftFoot"]["runs"] == [[0, 150]] and data["Missing"] is None
    assert native["structuredContent"]["contacts"]["LeftFoot"] is None
    assert pair["structuredContent"]["contacts"] == data
    assert svg["structuredContent"]["path"] == "pose.svg"
    assert conflict["isError"] and existing["isError"]
    page = (tmp_path / "pair.html").read_text(encoding="utf-8")
    assert "units unknown" in page and "units m" in page and "Missing" in page
    assert "<svg" in (tmp_path / "pose.svg").read_text()
    assert len(omnimo.load(tmp_path / "wave.bvh")) == 150


@pytest.fixture
def session(tmp_path):
    s = Session(tmp_path.resolve(), True)
    for msg in start("2024-11-05"):
        s.dispatch(msg)
    return s


@pytest.mark.parametrize(
    "out",
    [
        "../escape.html",
        "nested/out.html",
        ".hidden.html",
        r"..\out.html",
        "/x.html",
        "a:stream.html",
        "NUL.html",
        "out.py",
        "x\0.html",
        r"C:\out.html",
    ],
)
def test_destination_boundary(session, out):
    result = session.dispatch(call("preview_motion", out=out))["result"]
    assert result["isError"] and not list(session.root.iterdir())


def test_no_side_effects_from_notifications_or_bad_args(session):
    notice = call("export_motion", out="unwanted.bvh")
    notice.pop("id")
    assert session.dispatch(notice) is None
    for msg in [
        call("preview_motion", out="x.html", frame=True),
        call("preview_motion", out="x.html", ground=0),
        call("motion_contacts", joints=["A", "A"], ground=0),
        call("motion_contacts", joints=["A"], ground=False),
        call("export_motion", out="x.omni", overwrite=True),
        call("inspect_motion", source="../x.bvh"),
        call("inspect_motion", source="missing.omni"),
        call("inspect_motion", source=str(session.root / "x.bvh")),
    ]:
        assert session.dispatch(msg)["result"]["isError"]
    assert not list(session.root.iterdir())


def test_existing_files_and_metadata(session):
    path = session.root / "keep.omni"
    path.write_bytes(b"preserve")
    assert session.dispatch(call("export_motion", out=path.name))["result"]["isError"]
    assert path.read_bytes() == b"preserve"
    assert session.dispatch(call("inspect_motion", source=path.name))["result"]["isError"]
    omnimo.demo().save(session.root / "source.omni")
    result = session.dispatch(call("export_motion", source="source.omni", out="new.omni"))["result"]
    assert "structuredContent" not in result
    with ZipFile(session.root / "new.omni") as archive:
        assert json.loads(archive.read("metadata.json"))["source_path"] is None


def test_link_rejected(session):
    src = session.root / "source.omni"
    omnimo.demo().save(src)
    try:
        (session.root / "alias.omni").symlink_to(src)
    except OSError:
        pytest.skip("No symlink support on this host")
    assert session.dispatch(call("inspect_motion", source="alias.omni"))["result"]["isError"]
