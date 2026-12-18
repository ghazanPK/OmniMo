"""Validated dispatch to the installed dataset builders."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .datasets.build import BUILDERS, config_sha256
from .provenance import build_stamp


def protect(raw, out, *extras):
    target = Path(out).expanduser()
    dest = target.resolve()
    if any(p.is_symlink() or p.is_junction() for p in (target, *target.parents)):
        raise FileExistsError("Use a direct, separate output directory without links.")
    for parent in (target.absolute(), *target.absolute().parents, dest, *dest.parents):
        if parent.name.lower() == "processed" or (parent / "dataset.json").exists():
            raise FileExistsError("Protected tree. Use a new --out outside processed trees.")
    for path in (raw, *extras):
        if path is not None:
            source = Path(path).resolve()
            if source.is_relative_to(dest) or dest.is_relative_to(source):
                raise ValueError("Inputs and --out overlap. Choose a separate directory.")
    return dest


def convert(name, raw, out, *, groups=None, styles=None, workers=1, resume=False,
            progress=False, **options):
    """Run one adapter. Reopen only the path returned on success."""
    from . import load_dataset
    from .catalog import validate
    if not raw or not out:
        raise ValueError("Supply --raw and a separate --out.")
    if name not in BUILDERS and name not in ("babel","finemotion","humanml3d"):
        raise ValueError("No build driver. See omnimo datasets list.")
    if name == "kit_mmm":
        raise ValueError("KIT canonical joins need reviewed crosswalk and model hashes. Use KitMmmParser for local XML.")
    if name == "cmu" and not options.get("rate_table"):
        raise ValueError("AMC has no clock. Supply --rate-table with verified rates and frame counts.")
    if styles and name not in ("100style","zeggs","bandai"):
        raise ValueError("This dataset does not support --styles.")
    if workers < 1:
        raise ValueError("Use at least one worker.")
    if groups and styles:
        raise ValueError("Choose either --groups or --styles.")
    selection = styles or groups or []
    groups = sorted({selection} if isinstance(selection, str) else set(map(str, selection)))
    if name in ("beat2", "amass", "finedance", "seamless", "embody3d"):
        options["model"] = options.get("model") or os.getenv("OMNIMO_SMPLX_MODEL")
    overlay = name not in BUILDERS
    if any(not g or g in (".","..") or any(c in g for c in "/\\:") or g.startswith("-") for g in groups):
        raise ValueError("Use simple group names.")
    if not Path(raw).is_dir():
        raise ValueError("Missing --raw directory. Check datasets info and the folder depth.")
    raw = Path(raw).absolute()
    dest = protect(raw, out, *options.values())
    import shutil
    ancestor = next(p for p in (dest, *dest.parents) if p.exists())
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK):
        raise PermissionError("Choose a writable output directory.")
    if not shutil.disk_usage(ancestor).free:
        raise OSError("No space available. Choose storage with space for the processed arrays.")
    package = Path(__file__).parent / "datasets"
    recipe = package / "recipes" / f"{name}.yaml"
    builder = package / "builders" / f"build_{name}.py"
    if not recipe.is_file() or not builder.is_file():
        raise ValueError("No installed recipe for this input. See datasets info.")
    if dest.exists() and not resume:
        raise FileExistsError("Choose a fresh --out or resume an interrupted build.")
    if overlay and resume:
        raise ValueError("Use a fresh output for annotation joins.")
    check = validate(name, raw, styles=groups, **options)
    if not check["ok"]:
        raise ValueError(" ".join(check["errors"]))
    if overlay:
        from .datasets.builders._overlay import validate_amass_tree
        validate_amass_tree(options["amass_tree"])
    overrides = {k:str(Path(v).resolve(strict=True)) for k,v in options.items() if v}
    overrides["raw"] = str(raw)
    plan = {"recipe":config_sha256(recipe),"groups":groups,
            "code":build_stamp()["code_sha256"],
            "input":hashlib.sha256(json.dumps(overrides,sort_keys=True).encode()).hexdigest()}
    marker = dest / ".omnimo-build.json"
    if dest.exists():
        if not marker.is_file() or marker.is_symlink() or json.loads(marker.read_text()) != plan:
            raise FileExistsError("Resume needs the same inputs, code, recipe and groups.")
        if any(p.is_symlink() or p.is_junction() for p in dest.rglob("*")):
            raise FileExistsError("Unsafe link in output. Choose another destination.")
    else:
        dest.mkdir(parents=True,exist_ok=False)
        with marker.open("x") as f:
            json.dump(plan,f)
    command = [sys.executable,"-m",f"omnimo.datasets.builders.build_{name}",
               "--config",str(recipe),"--out",str(dest)]
    if name in BUILDERS:
        command += ["--workers",str(workers)]
        if groups:
            command += [BUILDERS[name]["groups"],*groups]
    elif groups:
        command += ["--groups", *groups]
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, OMNIMO_BUILD_INPUTS=json.dumps(overrides), OMNIMO_SCRATCH=tmp)
        status = subprocess.run(command, check=False, env=env, stdout=2 if progress else subprocess.DEVNULL,
                                stderr=None if progress else subprocess.PIPE)
    if status.returncode:
        raise ValueError("Builder failed. Check source layout and group names. Use --progress locally for diagnostics.")
    path = dest / "dataset.json"
    if not path.exists():
        raise ValueError("No motion summary written. Check selection and adapter type.")
    summary = json.loads(path.read_text())
    totals = summary["totals"]
    if overlay:
        if not totals.get("records"):
            raise ValueError("No annotation records. Check the AMASS identity and timing.")
        return {"path":str(dest), "partial":summary["partial"], "totals":totals,
                "type":"overlay", "excluded_reasons":summary["excluded_reasons"]}
    if not totals.get("takes") or not totals.get("frames"):
        raise ValueError("No usable motion. Verify group names, source files and clocks.")
    if name == "100style":
        if set(groups) - set(summary["styles"]):
            raise ValueError("Some requested styles were not built. Check --styles.")
        summary["partial"] |= totals["takes"] != 810 or len(summary["styles"]) != 100
    summary["partial"] |= bool(groups or summary.get("failed_groups") or totals.get("errors"))
    summary["schema_version"] = 1
    summary["requested_groups"] = groups
    temp = path.with_suffix(".new")
    with temp.open("x") as f:
        json.dump(summary,f,indent=2)
    temp.replace(path)
    dataset = load_dataset(dest)
    return {"path":str(dest),"partial":summary["partial"],"totals":totals,
            "coverage": summary.get("coverage"), "requested_groups": groups,
            "failed_groups":len(summary.get("failed_groups",{})), "windows64":len(dataset.windows(window=64,stride=8))}
