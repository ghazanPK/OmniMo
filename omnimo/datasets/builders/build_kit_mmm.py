"""Build kit_mmm from user-supplied inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from omnimo.datasets.build import (
    GroupBuffer,
    GroupResult,
    account,
    config_sha256,
    declared_groups,
    failed_group,
    load_config,
    pending_groups,
    summarise_tree,
)
from omnimo.parsers.c3d_clock import read_c3d_clock
from omnimo.parsers.datasets.kit_mmm import KitMmmParser
from omnimo.pipeline.transforms import FpsResampler, resampled_length


@dataclass
class Take:
    identity: str
    path: Path
    group: str
    institution: str
    subject: str
    frames: int
    fps: float
    frames_out: int
    refusal: str | None = None


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def paired(path: Path, suffix: str) -> Path:
    return path.with_name(path.name.removesuffix("_mmm.xml") + suffix)


def screen(config: dict) -> list[Take]:
    paths = sorted(Path(config["roots"]["raw"]).glob(config["discover"]))
    if len(paths) != config["expected"]["takes"]:
        raise ValueError(f"KIT-ML expected {config['expected']['takes']} files, found {len(paths)}")
    pattern = re.compile(config["filename"])
    takes = []
    for path in paths:
        match = pattern.fullmatch(path.name)
        if match is None:
            raise ValueError(f"KIT-ML filename violates config: {path.name}")
        meta = json.loads(paired(path, "_meta.json").read_bytes())
        institution = meta["source"]["institution"]["identifier"]
        if institution not in config["source_institutions"]:
            raise ValueError(f"{path.name}: undeclared source institution {institution!r}")
        subject = None
        with path.open("rb") as handle:
            for _, node in ET.iterparse(handle, events=("start",)):
                if node.tag == "Motion":
                    subject = node.get("name")
                    break
        if subject is None or not re.fullmatch(r"[A-Za-z0-9_-]+", subject):
            raise ValueError(f"{path.name}: invalid declared MMM subject label")
        frames, fps, refusal = 0, 0.0, None
        try:
            clock = read_c3d_clock(paired(path, "_raw.c3d"))
            frames, fps = clock.frames, clock.fps
            if fps not in config["source_rates"]:
                raise ValueError(f"undeclared source rate {fps}")
        except (OSError, ValueError) as error:
            refusal = str(error)
        takes.append(
            Take(
                match["id"],
                path,
                institution + "__" + subject,
                institution,
                subject,
                frames,
                fps,
                resampled_length(frames, fps, config["target_fps"]) if refusal is None else 0,
                refusal,
            )
        )
    if len({t.group for t in takes}) != config["expected"]["subjects"]:
        raise ValueError("KIT-ML namespaced subject count differs from config")
    if (
        not any(t.refusal for t in takes)
        and sum(t.frames for t in takes) != config["expected"]["source_frames"]
    ):
        raise ValueError("KIT-ML source frame count differs from the audited config")
    return takes


def observation_profile() -> dict:
    fitted = {"state": "observed", "origin": "fitted"}
    absent = {"state": "absent", "origin": "none"}
    families = {
        k: dict(fitted)
        for k in ("root_translation", "root_rotation", "trunk", "neck_head", "arms", "legs")
    }
    families.update(fingers_left=dict(absent), fingers_right=dict(absent))
    return {
        "schema": 1,
        "families": families,
        "joints_override": {
            name: dict(absent) for name in ("Chest", "LeftShoulder", "RightShoulder")
        },
        "note": "MMM model fit, not dense finger capture; Chest unmapped and clavicle DOFs absent. "
        "Fitted targets require explicit family acceptance plus individual clean review. "
        "Source RootPosition is unchanged; no floor heuristic or posture correction.",
    }


def bound_crosswalk(
    take: Take, meta: dict, clock: dict, c3d_sha: str, links: dict, config: dict,
    *, mmm_sha: str | None = None,
) -> dict:
    row = links.get(take.identity)
    if not row:
        return {"status": "unverified", "reason": "No independently measured capture link"}
    result = dict(row)
    result["report_sha256"] = config.get("__crosswalk_sha256__")
    result["recipe_sha256"] = config["crosswalk_recipe_sha256"]
    result["measurement_recipe_sha256"] = config.get("crosswalk_measurement_recipe_sha256")
    if row.get("status") not in ("accepted", "accepted_pose"):
        if row.get("status") in ("matched", "matched_path"):
            return {
                "status": "unverified",
                "reason": "Legacy measured matches are not accepted capture identities",
                "candidate": result,
            }
        return result
    try:
        if (
            row.get("method") != config["crosswalk_method"]
            or row.get("source") != meta["source"]
            or row.get("c3d_sha256") != c3d_sha
            or row.get("c3d_frames") != clock["frames"]
            or row.get("c3d_rate") != clock["fps"]
        ):
            raise ValueError("C3D/source identity differs from independent measurement")
        if row.get("mmm_sha256") != (mmm_sha or digest(take.path)):
            raise ValueError("MMM identity differs from accepted measurement")
        database = meta["source"].get("database", {})
        if database.get("identifier") == "cmu":
            subject, trial = int(database['motion_id']), int(database['motion_file_id'])
            expected = f'{subject:02d}_{trial:02d}'
            linked = Path(row["amass"])
            stem = linked.name.removesuffix('_stageii.npz')
            aliases = config.get('__cmu_aliases__', {})
            if (linked.parts[0] != "CMU"
                    or aliases.get(stem, stem) != aliases.get(expected, expected)
                    or row.get('ids_corroborate') is not True):
                raise ValueError(
                    "CMU link contradicts published source IDs; independent alias proof required"
                )
        root = Path(config["roots"]["amass"]).resolve()
        path = (root / row["amass"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("AMASS link escapes the declared source root")
        if digest(path) != row.get('amass_sha256'):
            raise ValueError("AMASS file identity differs from accepted measurement")
        with np.load(path, allow_pickle=False) as archive:
            trans = np.ascontiguousarray(archive["trans"], dtype="<f8")
            rate = float(np.asarray(archive["mocap_frame_rate"]).reshape(()))
            duration = float(np.asarray(archive["mocap_time_length"]).reshape(()))
        if (
            trans.shape != (row["amass_frames"], 3)
            or rate != row["amass_rate"]
            or hashlib.sha256(trans.tobytes()).hexdigest() != row["amass_trans_sha256"]
        ):
            raise ValueError("AMASS track identity differs from independent measurement")
        if abs(duration - clock['frames'] / clock['fps']) > 1 / clock['fps'] + 1e-9:
            raise ValueError("AMASS duration differs from accepted clock alignment")
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        return {"status": "unverified", "reason": str(error), "candidate": result}
    return result


def load_crosswalk(config: dict) -> dict:
    path = Path(config['crosswalk'])
    sha = digest(path)
    if not config['crosswalk_sha256'] or sha != config['crosswalk_sha256']:
        raise ValueError('Pin the reviewed crosswalk SHA256 before a canonical KIT-ML build')
    report = json.loads(path.read_bytes())
    if (not isinstance(report, dict) or report.get('method') != 'a_kit_crosswalk v6'
            or report.get('producer', {}).get('a_kit_crosswalk_v6.py')
            != config['crosswalk_recipe_sha256']
            or not isinstance(report.get('rows'), dict)):
        raise ValueError('KIT-ML requires a reviewed v6 acceptance overlay; '
                         'legacy measurements are not identities')
    table_path = Path(config['capture_aliases'])
    if digest(table_path) != report.get('inputs', {}).get('refs/cmu_aliases.json'):
        raise ValueError('CMU capture alias table differs from accepted crosswalk proof')
    table = json.loads(table_path.read_bytes())
    config['__cmu_aliases__'] = {stem: row['canonical']
                               for row in table['classes'] for stem in row['stems']}
    config['__crosswalk_sha256__'] = sha
    return report['rows']


def build_subject(group: str, takes: list[Take], config: dict, links: dict) -> GroupResult:
    out = Path(config["output"]) / group
    parser = KitMmmParser(config["roots"]["model"])
    buffer = GroupBuffer(sum(t.frames_out for t in takes), config["target_fps"])
    entries, errors, excluded = [], [], []
    for take in takes:
        if take.refusal:
            excluded.append(
                {"sequence_id": take.identity, "file": take.path.name, "reason": take.refusal}
            )
            continue
        try:
            raw = parser.parse_raw(take.path)
            if raw.num_frames != take.frames or raw.fps != take.fps:
                raise ValueError("Source clock/frames changed after screening")
            if raw.metadata["model_sha256"] != config["external_model_sha256"]:
                raise ValueError("External MMM model changed after the reviewed model check")
            meta_path, captions_path = (
                paired(take.path, "_meta.json"),
                paired(take.path, "_annotations.json"),
            )
            meta_bytes, captions_bytes = meta_path.read_bytes(), captions_path.read_bytes()
            meta, captions = json.loads(meta_bytes), json.loads(captions_bytes)
            if (
                not isinstance(captions, list)
                or not all(isinstance(x, str) for x in captions)
                or len(captions) != meta["nb_annotations"]
            ):
                raise ValueError("KIT-ML caption count/schema disagrees with source metadata")
            c3d_sha = digest(paired(take.path, "_raw.c3d"))
            link = bound_crosswalk(take, meta, raw.metadata["source_clock"], c3d_sha, links, config,
                                   mmm_sha=raw.metadata['source_sha256'])
            source_sha = raw.metadata["source_sha256"]
            clip = FpsResampler(config["target_fps"]).transform(
                [parser._to_clip(raw, source_path=take.path)]
            )[0]
            if clip.num_frames != take.frames_out:
                raise ValueError("Output length differs from the exact screened clock")
            start, end = buffer.cursor, buffer.cursor + clip.num_frames
            entry = {
                "sequence_id": take.identity,
                "frame_start": start,
                "frame_end": end,
                "source": {
                    "file": take.path.name,
                    "sha256": source_sha,
                    "fps": raw.fps,
                    "frames": raw.num_frames,
                    "duration_s": raw.num_frames / raw.fps,
                    "institution": take.institution,
                    "declared_subject": take.subject,
                    "height_m": raw.metadata["height_m"],
                    "mass_kg": raw.metadata["mass_kg"],
                    "model_sha256": raw.metadata["model_sha256"],
                    "observed_dofs": raw.metadata["observed_dofs"],
                    "timing": raw.metadata["source_clock"],
                    "max_timestamp_rounding_error_s": raw.metadata[
                        "max_timestamp_rounding_error_s"
                    ],
                    "c3d_sha256": c3d_sha,
                    "metadata_sha256": hashlib.sha256(meta_bytes).hexdigest(),
                    "annotations_sha256": hashlib.sha256(captions_bytes).hexdigest(),
                },
                "kit_metadata": meta,
                "crosswalk": link,
                "captions": [
                    {"text": text, "frame_start": 0, "frame_end": end - start} for text in captions
                ],
                "annotation_kind": "motion_description_not_speech",
                "known_issues": [config["known_issues"][take.identity]]
                if take.identity in config.get("known_issues", {})
                else [],
            }


            buffer.append(clip)
            entries.append(entry)
        except Exception as error:
            errors.append(f"{take.identity}: {type(error).__name__}: {error}")
    if buffer.is_empty:
        return failed_group(out, group, errors, config, excluded=excluded)
    size, _ = buffer.write(
        out,
        config=config,
        meta={
            "subject": {
                "id": group,
                "institution": takes[0].institution,
                "declared_label": takes[0].subject,
            },
            "takes": entries,
            "errors": errors,
            "excluded": excluded,
            "observation_profile": observation_profile(),
            "root_policy": config["root_policy"],
            "external_model_sha256": config["external_model_sha256"],
            "crosswalk_report_sha256": config.get("__crosswalk_sha256__"),
            "build_config_sha256": config_sha256(config["__path__"]),
        },
    )
    return GroupResult(
        group, buffer.cursor, len(entries), size, errors=errors, excluded=len(excluded)
    )


def kit_mmm_summary(out: Path, config: dict, resummarise: bool = False) -> dict:
    summary = summarise_tree(
        out,
        config,
        group_key="subjects",
        expected=declared_groups(config, "subjects"),
        resummarise=resummarise,
        extras={
            "source_format": "mmm",
            "group_by": config["group_by"],
            "audio": None,
            "observation_profile": observation_profile(),
            "root_policy": config["root_policy"],
            "known_issues": config.get("known_issues", {}),
            "review_required_source_families": config.get("review_required_source_families", []),
        },
    )
    totals = summary["totals"]
    complete = (
        not summary["partial"]
        and totals["takes"] == config["expected"]["takes"]
        and totals["frames"] == config["expected"]["output_frames"]
        and totals["errors"] == 0
        and totals["excluded"] == 0
    )
    summary["partial"] = not complete
    summary["source_coverage"] = {
        "complete": complete,
        "expected_takes": config["expected"]["takes"],
        "converted_takes": totals["takes"],
    }
    verified = 0
    for path in sorted(out.glob("*/meta.json")):
        for entry in json.loads(path.read_bytes()).get("takes", []):
            verified += entry.get("crosswalk", {}).get("status") in ("accepted", "accepted_pose")
    summary["training_identity"] = {
        "verified_takes": verified,
        "unverified_takes": totals["takes"] - verified,
        "note": (
            "Conversion completeness does not establish clean motion or a verified capture alias"
        ),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path(__file__).parent.parent / "recipes/kit_mmm.yaml")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--resummarise", action="store_true")
    args = ap.parse_args()
    config = load_config(args.config, __file__, args.out, for_build=True)
    out = Path(config["output"])
    if args.resummarise:
        if not list(out.glob("*/meta.json")):
            raise ValueError("No KIT-ML groups to resummarise")
        (out / "dataset.json").write_text(json.dumps(kit_mmm_summary(out, config, True), indent=2))
        return 0
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if digest(Path(config["roots"]["model"])) != config["external_model_sha256"]:
        raise ValueError("External MMM model differs from the reviewed reference SHA256")
    links = load_crosswalk(config)
    crosswalk_sha = config['__crosswalk_sha256__']
    print("Screening KIT-ML...", flush=True)
    takes = screen(config)
    by_subject: dict[str, list[Take]] = defaultdict(list)
    for take in takes:
        by_subject[take.group].append(take)
    if args.subjects:
        unknown = set(args.subjects) - set(by_subject)
        if unknown:
            raise ValueError(f"Unknown KIT-ML groups: {sorted(unknown)}")
        by_subject = {key: value for key, value in by_subject.items() if key in args.subjects}
    pending = pending_groups(dict(sorted(by_subject.items())), out, args.force)
    if not args.force:
        for group in set(by_subject) - set(pending):
            meta = json.loads((out / group / "meta.json").read_bytes())
            if (
                meta.get("version") != config["version"]
                or meta.get("crosswalk_report_sha256") != crosswalk_sha
                or meta.get("external_model_sha256") != config["external_model_sha256"]
                or meta.get("build_config_sha256") != config_sha256(config["__path__"])
                or meta.get("fps") != config["target_fps"]
                or meta.get("built_by", {}).get("code_sha256") != config["__stamp__"]["code_sha256"]
                or meta.get("built_by", {}).get("builder_sha256")
                != config["__stamp__"].get("builder_sha256")
            ):
                raise ValueError(
                    f"{group}: existing build context differs; use a new --out or --force"
                )
    print(f"{len(pending)} pending groups / {len(takes)} source takes", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                build_subject,
                group,
                members,
                config,
                {t.identity: links[t.identity] for t in members if t.identity in links},
            )
            for group, members in pending.items()
        ]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"{result.group}: {result.takes} takes / {result.frames} frames / "
                f"{len(result.errors)} errors / {result.excluded} excluded",
                flush=True,
            )
            for error in result.errors:
                print(error, flush=True)
    account(
        sum(r.takes for r in results),
        sum(len(r.errors) + r.excluded for r in results),
        sum(len(group) for group in pending.values()),
        partial=False,
    )
    out.mkdir(parents=True, exist_ok=True)
    summary = kit_mmm_summary(out, config)
    (out / "dataset.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["totals"]), flush=True)
    return int(bool(summary["totals"]["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
