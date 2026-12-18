"""Shared checks and provenance for annotation layers on processed AMASS."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from ..amass_annotations import read_amass_tree, read_hml3d_index
from ..build import config_sha256, load_config
from ..tree import mmap_member


def _inspect(root: Path) -> dict:
    manifest = root / "dataset.json"
    if root.is_symlink() or root.is_junction() or manifest.is_symlink():
        raise ValueError
    summary = manifest.read_bytes()
    identity = hashlib.sha256(summary)
    data = json.loads(summary)
    groups = data["constituent_datasets"]
    if (data["dataset"] != "amass" or data["target_fps"] != 30
            or not data["version"] or not groups
            or data.get("schema_version", 1) != 1):
        raise ValueError
    paths = sorted(root.glob("*/meta.json"))
    if set(groups) != {path.parent.name for path in paths}:
        raise ValueError

    count = frames = 0
    for path in paths:
        name = path.parent.name
        archive = path.parent / "motion.npz"
        if any(p.is_symlink() or p.is_junction() for p in (path.parent, path, archive)):
            raise ValueError
        raw = path.read_bytes()
        identity.update(hashlib.sha256(raw).digest())
        meta = json.loads(raw)
        if (meta["dataset"] != "amass" or meta["version"] != data["version"]
                or meta["constituent_dataset"] != name or meta["fps"] != 30
                or not meta["takes"] or name in data.get("failed_groups", {})):
            raise ValueError
        ids = set()
        cursor = 0
        for take in meta["takes"]:
            sequence = take["sequence_id"]
            if (not isinstance(sequence, str) or not sequence or sequence in ids
                    or take["frame_start"] != cursor
                    or type(take["frames"]) is not int or take["frames"] <= 0):
                raise ValueError
            ids.add(sequence)
            cursor += take["frames"]
            if take["frame_end"] != cursor:
                raise ValueError
        if any(item["sequence_id"] in ids for item in meta.get("excluded", [])):
            raise ValueError
        if (cursor != meta["total_frames"] or cursor != groups[name]["frames"]
                or len(ids) != groups[name]["takes"]
                or mmap_member(archive, "fps").item() != 30
                or mmap_member(archive, "rotations").shape != (cursor, 52, 6)
                or mmap_member(archive, "root").shape != (cursor, 3)):
            raise ValueError
        count += len(ids)
        frames += cursor
    totals = data["totals"]
    if totals["takes"] != count or totals["frames"] != frames:
        raise ValueError
    return {"dataset": "amass", "version": data["version"], "fps": 30,
            "metadata_sha256": identity.hexdigest(), "takes": count,
            "excluded": totals.get("excluded", 0),
            "partial": bool(data.get("partial") or data.get("failed_groups")
                            or totals.get("errors"))}


def validate_amass_tree(root: Path) -> dict:
    """Validate the summary, take offsets and mapped SJS headers without loading motion."""
    try:
        return _inspect(Path(root))
    except (KeyError, TypeError, ValueError, OSError, BadZipFile, EOFError,
            AttributeError, OverflowError, IndexError) as exc:
        raise ValueError("Supply --amass-tree with matching AMASS dataset.json, group "
                         "metadata and 30 fps SJS motion.npz files.") from exc


def check_index(path: Path) -> dict:
    """Guard the HumanML3D parser against duplicate IDs and reversed crop bounds."""
    with path.open(encoding="utf-8") as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    try:
        rows = read_hml3d_index(path)
    except (IndexError, KeyError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Expected a HumanML3D index.csv with IDs, paths and frame bounds.") from exc
    if not rows or len(rows) != count or any(
            not key or not dataset or not sequence or (end != -1 and end <= start)
            for key, (dataset, sequence, start, end) in rows.items()):
        raise ValueError("Check index.csv for duplicate IDs, empty paths or reversed crops.")
    return rows


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink() or path.parent.is_junction():
        raise ValueError("Choose a separate output without links.")
    with TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / path.name
        temp.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False),
                        encoding="utf-8")
        temp.replace(path)


def check_groups(groups):
    if not groups:
        raise ValueError("No annotations matched. Check AMASS groups, clocks and index.")


def write_summary(config, summary, totals, excluded, partial):
    totals["groups"] = len(summary)
    totals["considered"] = totals["excluded"] + totals["records"]
    dataset = {
        "schema_version": 1,
        "dataset": config["name"],
        "version": config["version"],
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_sha256": config_sha256(Path(config["__path__"])),
        "built_by": config["__stamp__"],
        "partial": bool(partial or config["__motion__"]["partial"] or excluded
                        or totals.get("dropped_segments") or totals.get("dropped_captions")),
        "motion": config["__motion__"],
        "groups": summary,
        "requested_groups": config["__requested_groups__"],
        "totals": totals,
        "excluded_reasons": dict(Counter(e["reason"] for e in excluded).most_common()),
        "excluded": excluded,
    }
    if "index" in config["roots"]:
        dataset["index_sha256"] = hashlib.sha256(Path(config["roots"]["index"]).read_bytes()).hexdigest()
    if "snippet_seconds" in config:
        dataset["snippet_seconds"] = float(config["snippet_seconds"])
        dataset["snippet_frames"] = round(dataset["snippet_seconds"] * config["target_fps"])
    write_json(Path(config["output"]) / "dataset.json", dataset)
    return dataset


def run(builder, build, write):
    from ...convert import protect

    parser = argparse.ArgumentParser(description="Join annotations to existing AMASS motion.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+")
    args = parser.parse_args()
    inputs = json.loads(os.environ.get("OMNIMO_BUILD_INPUTS", "{}"))
    if not inputs.get("amass_tree") or not inputs.get("raw"):
        raise ValueError("Use datasets build with --raw and explicit --amass-tree.")
    protect(inputs["raw"], args.out, inputs["amass_tree"], inputs.get("index"))
    config = load_config(args.config, builder, args.out, for_build=True)
    roots = config["roots"]
    raw = Path(roots["raw"])
    if config["name"] == "babel":
        roots["raw"] = raw / "babel_v1.0_release"
    elif config["name"] == "humanml3d":
        roots["raw"] = raw / "HumanML3D"
        roots["index"] = inputs.get("index", raw / "index.csv")
    else:
        if not inputs.get("index"):
            raise ValueError("Supply --index pointing to the matching HumanML3D index.csv.")
        roots["index"] = inputs["index"]
    tree = Path(roots["amass_tree"])
    config["__motion__"] = validate_amass_tree(tree)
    config["__amass__"] = read_amass_tree(tree)
    only = set(args.groups) if args.groups else None
    config["__requested_groups__"] = sorted(only or ())
    groups, excluded, *details = build(config, only)
    if only and only - groups.keys():
        raise ValueError("No annotations matched one or more selected AMASS groups.")
    result = write(config, groups, excluded, bool(only), *details)
    print(f"Joined {result['totals']['records']} records, excluded {len(excluded)}.")
