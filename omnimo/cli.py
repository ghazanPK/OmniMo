"""Offline commands for OmniMo."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__


def parser():
    root = argparse.ArgumentParser(prog="omnimo", description="Inspect motion locally. Try omnimo demo.")
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("demo", "preview", "inspect", "export"):
        p = commands.add_parser(name)
        if name != "demo":
            p.add_argument("path", type=Path)
        if name != "inspect":
            p.add_argument("--out", type=Path, required=name=="export")
        if name in ("demo", "preview"):
            p.add_argument("--open", action="store_true", help="Open the local page in a browser")
    datasets = commands.add_parser("datasets").add_subparsers(dest="action", required=True)
    for name in ("list", "info", "validate", "build", "inspect", "fetch"):
        p = datasets.add_parser(name)
        if name != "list":
            p.add_argument("id", help="Tree directory" if name=="inspect" else "Catalog ID")
        if name in ("validate","build"):
            p.add_argument("--raw", type=Path, required=True)
            for arg in ("model","beat-v1","amass-tree","transcripts","rate-table","index","crosswalk","capture-aliases","amass","rigs","assets"):
                p.add_argument("--"+arg, type=Path)
        if name == "build":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--progress",action="store_true")
            p.add_argument("--resume",action="store_true")
            p.add_argument("--groups",nargs="+")
            p.add_argument("--styles", nargs="+")
            p.add_argument("--workers", type=int, default=1)
        if name == "fetch":
            p.add_argument("--dest", type=Path, required=True)
            p.add_argument("--dry-run", action="store_true")
    return root


def run(a):
    import omnimo as om
    if a.command == "datasets":
        from .catalog import CATALOG, validate
        if a.action == "list":
            return {"datasets":sorted(CATALOG)}
        if a.action == "inspect":
            ds = om.load_dataset(Path(a.id))
            return {k:ds.summary.get(k) for k in ("dataset","version","partial","totals","target_fps","config_sha256")} | {"failed_groups":len(ds.summary.get("failed_groups",{})), "windows64":len(ds.windows(window=64,stride=8))}
        if a.id not in CATALOG:
            raise ValueError("Unknown dataset. Run omnimo datasets list.")
        if a.action == "info":
            return {"dataset":CATALOG[a.id]}
        if a.action == "fetch":
            plan = {"enabled":False,"requests":[],"destination":a.dest,"manual":CATALOG[a.id]}
            if a.dry_run:
                return plan
            raise ValueError("Acquisition disabled. See omnimo datasets info "+a.id+" for manual access.")
        kwargs = {k:v for k,v in vars(a).items() if k in ("model","beat_v1","amass_tree","transcripts","rate_table","index","crosswalk","capture_aliases","amass","rigs","assets") and v is not None}
        if a.action == "validate":
            return validate(a.id,a.raw,**kwargs)
        from .convert import convert
        return convert(a.id,a.raw,a.out,groups=a.groups,resume=a.resume,progress=a.progress,styles=a.styles,workers=a.workers,**kwargs)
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
    if a.command=="export":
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
        result.update(run(a))
    except KeyboardInterrupt:
        result.update(ok=False,error="Cancelled. Check the output before resuming.")
    except Exception as exc:
        if debug:
            raise
        result.update(ok=False,error=str(exc),kind=type(exc).__name__)
    print(json.dumps(result, default=str, indent=None if machine else 2))
    return 0 if result["ok"] else 2

