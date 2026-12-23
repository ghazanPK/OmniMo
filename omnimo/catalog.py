"""Offline layout probes. Never deserialize a model or unpack a dataset."""

import csv
import math
import os
import re
import stat
import wave
from fnmatch import fnmatchcase
from pathlib import Path

CATALOG: dict[str, dict] = {}

_NAMES = {
    "100style": "100STYLE", "amass": "AMASS", "audio2photoreal": "Audio2Photoreal",
    "bandai": "Bandai Namco", "beat": "BEAT", "beat2": "BEAT2", "cmu": "CMU MoCap",
    "embody3d": "Embody 3D", "finedance": "FineDance", "kit_mmm": "KIT Motion–Language",
    "lafan1": "LAFAN1", "mpi_embm": "MPI-EMBM", "seamless": "Seamless Interaction",
    "seg": "SeG", "trinity": "Trinity Speech-Gesture", "twh": "Talking With Hands",
    "zeggs": "ZeroEGGS", "babel": "BABEL", "finemotion": "FineMotion", "humanml3d": "HumanML3D",
}


def _entry(key, source, patterns, *, extra=None, optional="", version=None,
           kind="motion", limit="Only the listed layout is checked.", split=None):
    bvh = ".bvh" in patterns
    CATALOG[key] = {
        "id": key, "name": _NAMES.get(key, key), "type": kind, "source": source, "version": version,
        "required": patterns.split(), "auxiliary": extra or {},
        "optional": optional.split(), "coordinates": "native, units and axes unverified",
        "subsets": ["styles"] if key == "100style" else [],
        "split": split or "No split inferred", "limitations": limit,
        "parser": "BVH source" if bvh else None, "converter": False, "build": "pending",
        "overlay": False, "validator": "layout", "fetch": False, "tutorial": False,
        "verification": "synthetic" if key in ("100style", "beat2") else "unverified",
    }


_gh = "https://github.com/"
_hf = "https://huggingface.co/datasets/haiyangliu0/"
_model = {"model": "SMPLX_NEUTRAL_2020.npz"}
_entry("100style", "https://www.ianxmason.com/100style/", "Frame_Cuts.csv */*.bvh",
       version="raw", limit="Style prefix required. Cuts and inventory need separate checks.")
CATALOG["100style"].update(archive="https://zenodo.org/records/8127870", fetch=True,
                           expected={"styles": 100, "takes": 810})
_entry("bandai", _gh + "BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset",
       "*/data/*.bvh */data/*.json", limit="Two releases required. Vocabulary unchecked.")
_entry("lafan1", _gh + "ubisoft/ubisoft-laforge-animation-dataset", "*.bvh",
       limit="Extract lafan1.zip first. LFS pointers are rejected.")
_entry("beat", _hf + "BEAT", "*/*.bvh */*.wav */*.json */*.TextGrid */*.csv */*.txt",
       version="English v0.2.1")
_entry("beat2", _hf + "BEAT2/tree/main",
       "smplxflame_30/*.npz wave16k/*.wav textgrid/*.TextGrid sem/*.txt train_test_split.csv",
       extra={**_model, "beat_v1": "<speaker_id>/<stem>.csv"}, version="English v2.0.0",
       split="train_test_split.csv", limit="Model name only. Timing and alignment unchecked.")
CATALOG["beat2"]["expected"] = {"speakers": 25, "takes": 1620}
_entry("twh", _gh + "facebookresearch/TalkingWithHands32M",
       "mocap_data/*/take*.zip audio_data/ configs/conversations.json",
       optional="transcripts", limit="Keep ZIP files intact. CRC checked on extraction.")
_entry("seamless", _gh + "facebookresearch/seamless_interaction",
       "filelist.csv interactions.csv relationships.csv participants.csv _ingest/manifest.tsv */*/",
       extra={"model": "SMPL-H"}, split="dev/test", limit="Media, VAD and arrays unchecked.")
_entry("amass", "https://amass.is.tue.mpg.de/", "*/**/*_stageii.npz",
       extra=_model, limit="Collection coverage and MOYO splits unchecked.")
_entry("trinity", "https://trinityspeechgesture.scss.tcd.ie/", "", optional="transcripts",
       limit="Check audio, clapper offsets and AlignmentTimes.csv separately.")
CATALOG["trinity"]["required"] = ["Trinity Speech-Gesture I/Motion/BVH_from_clap/*.bvh",
                                   "Trinity Speech-Gesture II/Motion/BVH/*.bvh"]
CATALOG["trinity"]["parser"] = "BVH source"
_entry("embody3d", _gh + "facebookresearch/embody-3d", "*/*/*/smplx_mesh_*/*.npy",
       extra=_model, optional="transcripts", limit="Missing flags, media and annotations unchecked.")
_entry("audio2photoreal", _gh + "facebookresearch/audio2photoreal",
       "*/*_body_pose.npy */*.wav", extra={"rigs": "rigs/"},
       optional="transcripts", limit="Expressions, rig cache and Torch unchecked.")
_entry("finedance", _gh + "li-ronghui/FineDance",
       "motion/*.npy label_json/*.json music_wav/*.wav music_npy/*.npy",
       extra={"model": "neutral body model", "model_digest": "trusted renderer SHA-256 file"}, version="7.7 hour subset",
       limit="Label aliases, music alignment and ground unchecked.")
_entry("zeggs", _gh + "ubisoft/ubisoft-laforge-ZeroEGGS", "clean/*.bvh clean/*.wav")
_entry("cmu", "https://mocap.cs.cmu.edu/info.php", "*/*.asf */*.amc",
       extra={"rate_table": "per-take rates"}, limit="No default FPS. Verify clock provenance.")
_entry("kit_mmm", "https://motion-annotation.humanoids.kit.edu/dataset/",
       "[0-9][0-9][0-9][0-9][0-9]_mmm.xml *.json *.c3d",
       extra={"model": "MMM XML", "amass": "collections/", "crosswalk": "mapping",
              "capture_aliases": "CMU aliases"}, limit="Model and join provenance unchecked.")
_entry("mpi_embm", "https://doi.org/10.6084/m9.figshare.1220428.v1", "*.bvh",
       limit="Source lead only. Partial coverage.")
_entry("seg", _gh + "LuMen-ze/Semantic-Gesticulator-Official",
       "bvh/*.bvh expanded/SeG_examples_expanded.xlsx", limit="Verify workbook provenance.")
_tree = {"amass_tree": "dataset.json"}
_entry("babel", "https://babel.is.tue.mpg.de/data.html",
       " ".join(f"babel_v1.0_release/{s}.json" for s in
                ("train", "val", "test", "extra_train", "extra_val")),
       kind="overlay", extra=_tree, limit="Withheld labels and joins unchecked.")
_entry("humanml3d", _gh + "EricGuo5513/HumanML3D",
       "HumanML3D/texts/*.txt HumanML3D/train.txt HumanML3D/val.txt HumanML3D/test.txt index.csv",
       kind="overlay", extra=_tree, limit="Mirrors, crop bounds and joins unchecked.")
_entry("finemotion", _gh + "BizhuWu/FineMotion",
       "BPMSD_auto.json BPMP_auto.json BPMSD_human/BPMSD_human.json BPMP_human/BPMP_human.json", kind="overlay",
       extra={**_tree, "index": "index.csv"}, limit="Supply matching index explicitly. Check unresolved records.")
for _key in ("beat_genea", "pymo"):
    _entry(_key, None, "*.bvh", kind="file", limit="Single BVH header only.")


def _safe(path):
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError("link")
    return info


def _matches(folder, pattern, depth=0):
    if depth > 32:
        raise ValueError("nesting")
    head, sep, rest = pattern.partition("/")
    if head == "**":
        yield from _matches(folder, rest, depth)
    for path in folder.iterdir():
        if path.name == "__MACOSX" or path.name.startswith("._"):
            continue
        if not fnmatchcase(path.name, head):
            continue
        info = _safe(path)
        if sep and stat.S_ISDIR(info.st_mode):
            if rest:
                yield from _matches(path, pattern if head == "**" else rest, depth + 1)
            else:
                yield path
        elif not sep and stat.S_ISREG(info.st_mode) and info.st_size:
            yield path


def _bvh(path):
    with path.open("rb") as stream:
        header = stream.read(262144).decode("utf-8-sig", "replace")
    rate = re.search(r"MOTION\s+Frames:\s*([0-9]+)\s+Frame\s+Time:\s*(\S+)", header)
    return (re.match(r"\s*HIERARCHY\s+ROOT\s+", header) and rate
            and int(rate[1]) > 0 and 0 < float(rate[2]) < math.inf)


def _auxiliary(spec, options, errors):
    labels = set()
    for key, expected in spec["auxiliary"].items():
        value = options.get(key)
        if key == "model" and value is None and expected.endswith(".npz"):
            value = os.getenv("OMNIMO_SMPLX_MODEL")
        try:
            if not value:
                raise ValueError
            path = Path(value).absolute()
            info = _safe(path)
            if key == "beat_v1":
                labels = {(p.parent.name, p.stem) for p in _matches(path, "*/*.csv")}
                if not labels:
                    raise ValueError
            elif key == "amass_tree":
                if not any(_matches(path, "dataset.json")):
                    raise ValueError
            elif expected.endswith("/"):
                if not stat.S_ISDIR(info.st_mode):
                    raise ValueError
            elif not stat.S_ISREG(info.st_mode) or not info.st_size:
                raise ValueError
            elif expected.endswith((".npz", ".csv")) and path.name != expected:
                raise ValueError
        except (ValueError, TypeError, OSError):
            errors.append(f"Supply --{key.replace('_', '-')} with {expected}.")
    return labels


def _beat2(files, labels, errors):
    takes, audio, grids, semantics, splits = files
    stems = {p.stem for p in takes}
    for group, pattern in zip((audio, grids, semantics), CATALOG["beat2"]["required"][1:4]):
        missing = stems - {p.stem for p in group}
        if missing:
            errors.append(f"Restore {len(missing)} matching {pattern} files.")
    if labels:
        missing = sum((s.partition("_")[0], s) not in labels for s in stems)
        if missing:
            errors.append(f"Restore {missing} --beat-v1 <speaker_id>/<stem>.csv labels.")
    if splits:
        assigned = {}
        with splits[0].open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                groups = {c.strip().lower() for c in row} & {
                    "train", "val", "valid", "validation", "test", "additional"}
                for cell in row:
                    stem = cell.strip().removesuffix(".npz")
                    if stem in stems:
                        assigned.setdefault(stem, set()).update(groups)
        gaps = sum(len(assigned.get(s, ())) != 1 for s in stems)
        if gaps:
            errors.append(f"Fix train_test_split.csv assignments for {gaps} takes.")
    for path in audio:
        try:
            with wave.open(str(path), "rb") as wav:
                if wav.getframerate() == 16000 and wav.getnframes() > 0:
                    continue
        except (wave.Error, EOFError):
            pass
        errors.append("Supply nonempty 16 kHz PCM WAV files in wave16k.")
        break


def validate(name, raw, **kwargs):
    """Report aggregate, case-sensitive layout evidence without modifying inputs."""
    errors = []
    result = {"ok": False, "errors": errors, "counts": {}, "scope": "layout"}
    spec = CATALOG.get(name)
    if not spec:
        errors.append("Unknown dataset. Choose an ID from datasets list.")
        return result
    labels = _auxiliary(spec, kwargs, errors)
    try:
        if not raw:
            raise ValueError
        root = Path(raw).absolute()
        info = _safe(root)
        if spec["type"] == "file":
            if not stat.S_ISREG(info.st_mode) or root.suffix != ".bvh":
                raise ValueError
            files = [[root]]
        else:
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError
            files = [list(_matches(root, pattern)) for pattern in spec["required"]]
        for pattern, group in zip(spec["required"], files):
            result["counts"][pattern] = len(group)
            if not group:
                errors.append(f"Expected {pattern}, found 0. Check case and remove extra wrappers.")
            if pattern.endswith(".bvh") and any(not _bvh(p) for p in group):
                errors.append("Invalid BVH header or LFS pointer. Supply actual BVH motion.")
        if name == "100style":
            styles = {p.parent.name for p in files[1]}
            result["counts"]["styles"] = len(styles)
            if any(not p.stem.removeprefix(p.parent.name + "_")
                   or not p.stem.startswith(p.parent.name + "_") for p in files[1]):
                errors.append("Use <style>/<style>_<suffix>.bvh.")
            selected = kwargs.get("styles") or []
            if set([selected] if isinstance(selected, str) else selected) - styles:
                errors.append("Requested style unavailable. Check spelling and case.")
        elif name == "finedance" and not errors:
            import hashlib
            expected = Path(kwargs["model_digest"]).read_text(encoding="ascii").strip()
            with Path(kwargs["model"]).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    errors.append("Use the matching neutral model with its verified renderer digest.")
        elif name == "twh":
            import zipfile
            from .datasets.builders.build_twh import checked_members
            for archive in files[0]:
                try:
                    with zipfile.ZipFile(archive) as z:
                        if not list(checked_members(z)):
                            raise ValueError
                except (ValueError, zipfile.BadZipFile):
                    errors.append("Repair take ZIP. Use regular BVH files at its root.")
                    break
        elif name == "beat2":
            _beat2(files, labels, errors)
        elif name in ("bandai", "beat", "zeggs"):
            required = {(p.parent, p.stem) for p in files[0]}
            for pattern, group in zip(spec["required"][1:], files[1:]):
                missing = required - {(p.parent, p.stem) for p in group}
                if missing:
                    errors.append(f"Restore {len(missing)} matching {pattern} files.")
            if name == "bandai" and len({p.parent for p in files[0]}) != 2:
                errors.append("Point --raw at dataset/ containing both releases.")
        elif name == "lafan1" and any(
            not re.fullmatch(r".+\d+_subject\d+", p.stem) for p in files[0]
        ):
            errors.append("Expected <theme><take>_subject<id>.bvh.")
        elif name == "cmu" and any(
            (p.parent, p.parent.name) not in {(a.parent, a.stem) for a in files[0]}
            for p in files[1]
        ):
            errors.append("Supply <subject>/<subject>.asf for each AMC folder.")
    except (OSError, TypeError, ValueError, csv.Error, EOFError, OverflowError):
        errors.append("Check --raw depth, file headers and permissions. Use local unlinked files.")
    result["ok"] = not errors
    return result


# A driver is not evidence of a verified release or its split coverage.
for _id, _spec in CATALOG.items():
    if _spec["type"] == "file":
        _spec["build"] = "file only"
    elif _id == "kit_mmm":
        _spec["build"] = "blocked pending reviewed local model and crosswalk hashes"
    elif _spec["type"] == "overlay":
        _spec["overlay"] = True
        _spec["build"] = "local annotation driver, check join coverage"
    else:
        _spec["converter"] = True
        _spec["build"] = "synthetic subset" if _id=="100style" else "experimental, unverified"
    _spec["tutorial"] = _id in ("100style","beat2")


def _capabilities():
    import yaml
    from .datasets.build import BUILDERS
    from .parsers.datasets import PARSERS

    for key, spec in CATALOG.items():
        if key in PARSERS:
            spec["parser"] = getattr(PARSERS[key], "__name__", key)
        if spec["type"] == "file":
            continue
        recipe = Path(__file__).parent / "datasets" / "recipes" / f"{key}.yaml"
        if not recipe.is_file():
            spec.update(converter=False, overlay=False, build="recipe unavailable")
            continue
        config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
        spec["recipe_version"] = config["version"]
        spec["target_fps"] = config.get("target_fps")
        spec["expected"] = config.get("expected", {})
        spec["coordinates"] = ("References processed AMASS frames" if spec["overlay"]
                               else "SJS output, Y up, metres. Verify source orientation and floor.")
        if spec["converter"] or spec["overlay"]:
            spec["subsets"] = ["groups"]
            if key in BUILDERS:
                category = BUILDERS[key]["groups"][2:]
                spec["group_kind"] = category
                if category in ("styles", "speakers"):
                    spec["subsets"].append(category)
        if key in {"babel", "finemotion", "humanml3d", "lafan1", "seg", "bandai", "zeggs"}:
            spec["verification"] = "synthetic checks"


_capabilities()


def public_datasets(kind=None):
    """Return publisher listings, excluding file parsers. Access terms vary."""
    if kind not in (None, "motion", "overlay"):
        raise ValueError("Choose motion or overlay.")
    fields = ("id", "name", "type", "source", "fetch", "build", "verification")
    return [
        {k: spec[k] for k in fields}
        for _, spec in sorted(CATALOG.items())
        if spec["source"] and spec["type"] != "file" and kind in (None, spec["type"])
    ]
