"""Offline commands for OmniMo."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(f"{message}. Run {self.prog} --help for usage.")


def parser():
    root = Parser(prog="omnimo", description="Inspect motion locally. Try omnimo demo.",
                  epilog='Use --json for a single result or --debug for tracebacks. '
                         'Example: omnimo inspect "my walk.bvh"')
    root.add_argument("--json", action="store_true", help="Emit a compact JSON result")
    root.add_argument("--debug", action="store_true", help="Show exception tracebacks")
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    mcp = commands.add_parser("mcp", help="Serve local motion tools over MCP stdio")
    mcp.add_argument("--root", type=Path, required=True, help="Existing local motion folder")
    mcp.add_argument("--allow-write", action="store_true", help="Enable new previews and exports")
    mcp.add_argument("--allow-download", choices=["100style"],
                     help="Enable explicit publisher downloads for this ID only")
    for name in ("demo", "preview", "inspect", "export"):
        p = commands.add_parser(name)
        if name != "demo":
            p.add_argument("path", type=Path)
        if name != "inspect":
            p.add_argument("--out", type=Path, required=name=="export")
        if name in ("demo", "preview"):
            p.add_argument("--open", action="store_true", help="Open the local page in a browser")
        if name in ("demo", "export"):
            p.add_argument("--mira", type=Path, help="Animate a local Mira model with --out FILE.glb")
    datasets = commands.add_parser("datasets").add_subparsers(dest="action", required=True)
    for name in ("list", "info", "validate", "build", "inspect", "fetch"):
        p = datasets.add_parser(name)
        if name != "list":
            p.add_argument("id", help="Tree directory" if name=="inspect" else "Catalog ID")
        if name in ("validate","build"):
            p.add_argument("--raw", type=Path, required=True)
            for arg in ("model","model-digest","beat-v1","amass-tree","transcripts","rate-table","index","crosswalk","capture-aliases","amass","rigs","assets"):
                p.add_argument("--"+arg, type=Path)
        if name == "build":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--progress",action="store_true")
            p.add_argument("--resume",action="store_true")
            subset = p.add_mutually_exclusive_group()
            subset.add_argument("--groups",nargs="+")
            subset.add_argument("--speakers",nargs="+",help="BEAT or BEAT2 speaker IDs")
            subset.add_argument("--styles", nargs="+")
            p.add_argument("--workers", type=int, default=1)
        if name == "fetch":
            p.add_argument("--dest", type=Path, required=True)
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--extract", action="store_true", help="Extract verified motion and cuts")
            p.add_argument("--resume", action="store_true", help="Resume the same partial archive")
    return root


def run(a):
    import omnimo as om
    if a.command == "datasets":
        from .catalog import CATALOG, validate
        if a.action == "list":
            return {"datasets":sorted(CATALOG)}
        if a.action == "inspect":
            path = Path(a.id)
            if not (path / "dataset.json").is_file():
                raise ValueError("Point inspect at a tree containing dataset.json.")
            summary = json.loads((path / "dataset.json").read_text(encoding="utf-8"))
            if summary.get("dataset") in ("babel", "finemotion", "humanml3d"):
                return {k:summary.get(k) for k in ("dataset","version","partial","totals","config_sha256")}
            ds = om.load_dataset(path)
            from collections import Counter
            splits = Counter(t.split if t.split in {"train", "test", "val", "dev", "validation"}
                             else "other" if t.split else "unassigned" for t in ds)
            signals = {"splits": dict(splits), "cut_intervals": sum(len(t.need_cut) for t in ds),
                       "takes_with_words": sum(bool(t.words) for t in ds),
                       "takes_with_audio": sum(bool((t.entry.get("modalities") or {}).get("audio")) for t in ds)}
            return signals | {k:ds.summary.get(k) for k in ("dataset","version","partial","totals","target_fps","config_sha256","coverage","schema_version")} | {"failed_groups":len(ds.summary.get("failed_groups",{})), "windows64":len(ds.windows(window=64,stride=8))}
        if a.id not in CATALOG:
            raise ValueError("Unknown dataset. Run omnimo datasets list.")
        if a.action == "info":
            return {"dataset":CATALOG[a.id]}
        if a.action == "fetch":
            from .acquisition import fetch, plan
            operation = plan if a.dry_run else fetch
            return operation(a.id, a.dest, extract=a.extract, resume=a.resume)
        kwargs = {k:v for k,v in vars(a).items() if k in ("model","model_digest","beat_v1","amass_tree","transcripts","rate_table","index","crosswalk","capture_aliases","amass","rigs","assets") and v is not None}
        if a.action == "validate":
            return validate(a.id,a.raw,**kwargs)
        from .convert import convert
        if a.speakers and a.id not in ("beat","beat2"):
            raise ValueError("Use --groups for this adapter.")
        return convert(a.id,a.raw,a.out,groups=a.groups or a.speakers,resume=a.resume,progress=a.progress,styles=a.styles,workers=a.workers,**kwargs)
    if a.command != "demo" and not a.path.is_file():
        raise ValueError("Motion file missing. Check the path and quote names containing spaces.")
    clip = om.demo() if a.command=="demo" else om.load(a.path)
    if a.command=="inspect":
        return {"frames":len(clip),"fps":clip.fps,"joints":[j.name for j in clip.skeleton.joint_list],
                "tags":{k:clip.metadata.tags.get(k,"unknown") for k in ("units","up","handedness")}}
    out = a.out or Path("omnimo-preview.html")
    if a.out is None:
        for i in range(1,10000):
            if not out.exists():
                break
            out=Path(f"omnimo-preview-{i}.html")
    if out.exists() or out.is_symlink():
        raise FileExistsError("Destination exists. Choose a fresh --out path.")
    if getattr(a, "mira", None):
        from .mira import export_mira
        if getattr(a, "open", False):
            raise ValueError("Use --open with the HTML demo. Open GLB files in a 3D viewer.")
        export_mira(clip, a.mira, out)
    elif a.command=="export":
        if out.suffix.lower()==".bvh":
            clip.to_bvh(out)
        elif out.suffix.lower()==".omni":
            clip.save(out)
        else:
            raise ValueError("Choose a .bvh or .omni output.")
    else:
        clip.preview(out)
        if a.open:
            import webbrowser
            webbrowser.open(out.resolve().as_uri())
    return {"path":out.resolve(),"frames":len(clip),"fps":clip.fps}


def main():
    args = sys.argv[1:]
    debug = "--debug" in args
    machine = "--json" in args
    result = {"schema":1,"version":__version__,"ok":True}
    try:
        a = parser().parse_args([v for v in args if v not in ("--json","--debug")])
        if a.command == "mcp":
            from .mcp import serve
            try:
                return serve(a.root, a.allow_write, a.allow_download)
            except (OSError, ValueError, KeyboardInterrupt) as exc:
                print(f"OmniMo MCP stopped: {exc}", file=sys.stderr)
                return 2
        payload = run(a)
        if "version" in payload:
            payload["recipe_version"] = payload.pop("version")
        result.update(payload)
        if not result["ok"]:
            result["kind"] = "incomplete_input"
        elif result.get("partial"):
            result["kind"] = "partial"
    except KeyboardInterrupt:
        result.update(ok=False,error="Cancelled. Check the output before resuming.")
    except Exception as exc:
        if debug:
            raise
        kind = type(exc).__name__
        if isinstance(exc, FileExistsError):
            kind = "unsafe_destination"
        elif isinstance(exc, ImportError):
            kind = "missing_dependency"
        elif str(exc).startswith("Acquisition disabled"):
            kind = "unsupported_acquisition"
        result.update(ok=False,error=str(exc),kind=kind)
    print(json.dumps(result, default=str, indent=None if machine else 2))
    return 0 if result["ok"] else 2

