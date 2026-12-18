"""Build seamless from user-supplied inputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np


from omnimo.datasets.bench import Benchmark
from omnimo.datasets.build import (
    GroupBuffer,
    GroupResult,
    account,
    declared_groups,
    failed_group,
    interval_options,
    load_config,
    pending_groups,
    stand_on_floor,
    summarise_tree,
)
from omnimo.datasets.intervals import convert_spans
from omnimo.parsers.datasets import PARSERS
from omnimo.parsers.datasets.seamless import participant_key
from omnimo.quality import rigid_take, wrist_flips

PERSONALITY = ('extraversion_raw', 'agreeableness_raw', 'conscientiousness_raw',
               'neuroticism_raw', 'openness_raw')


@dataclass
class Recording:
    file_id: str
    label: str
    split: str
    person: str
    smplh_rows: int
    keypoint_rows: int | None
    video_frames: int | None
    reason: str | None

    @property
    def fields(self) -> tuple[str, str, str, str]:
        vendor, session, prompt, participant = self.file_id.split('_')
        return vendor, session, prompt, participant


def _header_rows(handle) -> int:
    version = np.lib.format.read_magic(handle)
    if version == (1, 0):
        shape, _, _ = np.lib.format.read_array_header_1_0(handle)
    else:
        shape, _, _ = np.lib.format.read_array_header_2_0(handle)
    return int(shape[0])


def npy_rows(path: Path) -> int:
    with open(path, 'rb') as handle:
        return _header_rows(handle)


def npz_member_rows(path: Path, member: str) -> int:
    with zipfile.ZipFile(path) as archive, archive.open(f'{member}.npy') as handle:
        return _header_rows(handle)


def read_csv(path: Path, delimiter: str = ',') -> list[dict]:
    with open(path, newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def video_frames_from_manifest(path: Path) -> dict[str, int]:
    frames: dict[str, int] = {}
    for row in read_csv(path, delimiter='\t'):
        if row['object'] == 'video' and row['frames_derived']:
            frames[row['file_id']] = int(row['frames_derived'])
    return frames


def exclusion(rows: int, keypoint_rows: int | None, video_frames: int | None,
              max_gap: float) -> str | None:
    if rows == 0:
        return 'empty on the publisher side: every array a header over zero rows'
    if keypoint_rows is not None and keypoint_rows != rows:
        return (f"SMPL-H has {rows} rows and the keypoints {keypoint_rows}: "
                f"Meta's two arrays are not on one clock")
    if video_frames and abs(rows - video_frames) > max_gap * video_frames:
        return (f'SMPL-H has {rows} rows against {video_frames} video frames '
                f'({rows / video_frames:.2f}x): the 240 Hz family of issue #34')
    return None


def _modality(config: dict, key: str, label: str, split: str, file_id: str = '') -> Path:
    template = config['modalities'][key]
    return Path(config['roots']['raw']) / template.format(
        label=label, split=split, file_id=file_id)


def screen(row: dict, config: dict, video: dict[str, int], max_gap: float) -> Recording | None:
    file_id, label, split = row['file_id'], row['label'], row['split']
    body_pose = _modality(config, 'smplh', label, split) / 'body_pose' / f'{file_id}.npy'
    if not body_pose.exists():
        return None
    keypoints = _modality(config, 'keypoints', label, split, file_id)
    rows = npy_rows(body_pose)
    keypoint_rows = npz_member_rows(keypoints, 'xy') if keypoints.exists() else None
    frames = video.get(file_id)
    return Recording(file_id, label, split, participant_key(file_id), rows, keypoint_rows,
                     frames, exclusion(rows, keypoint_rows, frames, max_gap))


def discover(config: dict, only: set[str] | None = None) -> list[Recording]:
    raw = Path(config['roots']['raw'])
    pattern = re.compile(config['file_id_pattern'])
    splits, labels = set(config['splits']), set(config['labels'])
    vendors = set(config['vendors'])

    in_scope = [row for row in read_csv(raw / config['tables']['filelist'])
                if row['split'] in splits]
    for row in in_scope:
        file_id = row['file_id']
        if not pattern.match(file_id) or file_id[:3] not in vendors or row['label'] not in labels:
            raise ValueError(
                f'{file_id} ({row["label"]}/{row["split"]}): outside the contract in '
                f'configs/seamless.yaml -- file_id_pattern, vendors or labels'
            )
    if only is not None:
        in_scope = [row for row in in_scope if participant_key(row['file_id']) in only]

    video = video_frames_from_manifest(raw / config['tables']['ingest_manifest'])
    max_gap = float(config['integrity']['max_video_frame_gap'])
    with ThreadPoolExecutor(max_workers=16) as pool:
        screened = list(pool.map(lambda row: screen(row, config, video, max_gap), in_scope))

    never_ingested = [f'{row["label"]}/{row["split"]}/{row["file_id"]}'
                      for row, rec in zip(in_scope, screened, strict=True) if rec is None]
    if never_ingested:
        raise FileNotFoundError(
            f'{len(never_ingested)} recordings in scope were never ingested, '
            f'e.g. {never_ingested[:3]}. Run the ingest over the same splits '
            f'before building; an unfetched recording is not an exclusion.'
        )
    return [rec for rec in screened if rec is not None]


def _number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def read_tables(config: dict) -> dict:
    raw = Path(config['roots']['raw'])
    tables = config['tables']

    splits_by_person: dict[str, set[str]] = defaultdict(set)
    by_interaction: dict[str, list[str]] = defaultdict(list)
    for row in read_csv(raw / tables['filelist']):
        splits_by_person[participant_key(row['file_id'])].add(row['split'])
        by_interaction[row['file_id'].rsplit('_', 1)[0]].append(row['file_id'])

    return {
        'splits': splits_by_person,
        'by_interaction': by_interaction,
        'prompts': {
            row['prompt_hash']: {'interaction_type': row['interaction_type'] or None,
                                 'ipc_a': row['ipc_a'] or None, 'ipc_b': row['ipc_b'] or None}
            for row in read_csv(raw / tables['interactions'])
        },
        'relationships': {
            f'{row["vendor_id"]}_S{row["session_id"]}': {
                'relationship': row['relationship'] or None,
                'detail': row['relationship_detail'] or None}
            for row in read_csv(raw / tables['relationships'])
        },
        'personality': {
            f'V{row["vendor_id"]}_P{row["participant_id"]}': {
                key: _number(row[key]) for key in PERSONALITY}
            for row in read_csv(raw / tables['participants'])
        },
    }


def person_context(person: str, recordings: list[Recording], tables: dict) -> dict:
    partners, prompts, relationships = {}, {}, {}
    for rec in recordings:
        vendor, session, prompt, _ = rec.fields
        partners[rec.file_id] = [f for f in tables['by_interaction'][rec.file_id.rsplit('_', 1)[0]]
                                 if f != rec.file_id]
        prompts[prompt] = tables['prompts'].get(prompt[1:])
        relationships[f'{vendor}_{session}'] = tables['relationships'].get(f'{vendor}_{session}')
    return {
        'splits_in_corpus': sorted(tables['splits'][person]),
        'personality': tables['personality'].get(person),
        'partners': partners, 'prompts': prompts, 'relationships': relationships,
    }


def _spans(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1).tolist(),
                    np.flatnonzero(edges == -1).tolist(), strict=True))


def _union(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def gates(clip, valid: np.ndarray, config: dict):
    spec = config['integrity']
    steps = wrist_flips(
        clip, threshold_deg=float(spec['step_threshold_deg']),
        pad_seconds=float(spec['cut_pad_seconds']),
        merge_seconds=float(spec['cut_merge_seconds']),


        hand_joints=[joint.name for joint in clip.skeleton.joint_list],
    )
    cut = _union(_spans(~valid[:clip.num_frames]) + steps.spans)
    cut_fraction = sum(end - start for start, end in cut) / clip.num_frames
    rigid = rigid_take(clip, threshold_deg=float(spec['rigid_threshold_deg']))

    report = {
        'invalid_frames': int((~valid[:clip.num_frames]).sum()),
        'step_events': steps.count,
        'step_joints': dict(Counter(e.joint for e in steps.events).most_common(5)),
        'cut_fraction': round(cut_fraction, 4),
        'spine_p99_deg': round(rigid.spine_p99_deg, 3),
        'arms_p99_deg': round(rigid.arms_p99_deg, 3),
    }
    reason = None
    if rigid.rigid:
        reason = (f'frozen: spine p99 {rigid.spine_p99_deg:.3f} and arms p99 '
                  f'{rigid.arms_p99_deg:.3f} deg/frame, under '
                  f'rigid_threshold_deg {spec["rigid_threshold_deg"]}')
    elif cut_fraction > float(spec['max_cut_fraction']):
        reason = (f'the gates cut {cut_fraction:.0%} of the take, more than '
                  f'max_cut_fraction {spec["max_cut_fraction"]}')
    return cut, report, reason


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()]


def read_words(path: Path, frames: int, config: dict) -> tuple[list[dict], int]:
    spans, untimed = [], 0
    for record in _jsonl(path):
        for word in record.get('words') or []:
            if word.get('start') is None or word.get('end') is None:
                untimed += 1
                continue
            spans.append((float(word['start']), float(word['end']),
                          {'text': word['word'], 'score': word.get('score')}))
    words, dropped = convert_spans(spans, float(config['target_fps']), frames,
                                   **interval_options(config))
    return words, dropped + untimed


def read_speaking(path: Path, frames: int, config: dict) -> list[list[int]]:
    spans: list[tuple[float, float, dict]] = [(float(r['start']), float(r['end']), {}) for r in _jsonl(path)]
    converted, _ = convert_spans(spans, float(config['target_fps']), frames,
                                 **interval_options(config))
    return [[span['frame_start'], span['frame_end']] for span in converted]


def take_entry(rec: Recording, start: int, clip, cut, report: dict,
               context: dict, config: dict) -> dict:
    vendor, session, prompt, spelled = rec.fields
    frames = clip.num_frames
    raw = Path(config['roots']['raw'])
    tags = clip.metadata.tags

    def relative(key: str) -> str:
        path = _modality(config, key, rec.label, rec.split, rec.file_id)
        return str(path.relative_to(raw)).replace('\\', '/')

    words, words_dropped = read_words(raw / relative('transcript'), frames, config)
    return {
        'take': rec.file_id,
        'label': rec.label,
        'split': rec.split,
        'vendor': vendor,
        'session': session,
        'prompt': prompt,
        'participant_as_spelled': spelled,
        'frame_start': int(start),
        'frame_end': int(start + frames),
        'frames': int(frames),
        'video_frames': rec.video_frames,
        'keypoint_rows': rec.keypoint_rows,
        'mask': {'need_cut': [[a, b] for a, b in cut]},
        'gates': report,


        'world_frame': {key: tags.get(key)
                        for key in ('levelling_deg', 'camera_roll_deg', 'pelvis_tilt_deg')},
        'words': words,
        'words_dropped': words_dropped,
        'speaking': read_speaking(raw / relative('vad'), frames, config),
        'interaction': context['prompts'].get(prompt),
        'relationship': context['relationships'].get(f'{vendor}_{session}'),
        'partners': [{'take': f, 'participant': participant_key(f)}
                     for f in context['partners'][rec.file_id]],
        'modalities': {key: relative(key)
                       for key in ('video_480p', 'keypoints', 'transcript', 'vad')},
    }


def build_person(person: str, recordings: list[Recording], context: dict,
                 config: dict) -> GroupResult:
    bench = Benchmark()
    out_dir = Path(config['output']) / person
    parser = PARSERS[config['parser']](
        model_path=config['smplx_model'])

    excluded = [{'take': r.file_id, 'split': r.split, 'reason': r.reason}
                for r in recordings if r.reason]
    usable = sorted((r for r in recordings if r.reason is None),
                    key=lambda r: (r.split, r.file_id))
    buffer = GroupBuffer(sum(r.smplh_rows for r in usable), float(config['target_fps']))
    entries: list[dict] = []
    errors: list[str] = []
    zeroed: list[str] = []

    for rec in usable:
        try:


            smplh = _modality(config, 'smplh', rec.label, rec.split)
            with bench('parse_smplh', frames=rec.smplh_rows):
                clip = parser.parse(smplh / rec.file_id)
            if config.get('stand_on_floor'):
                stand_on_floor(clip)
            valid = np.load(smplh / 'is_valid' / f'{rec.file_id}.npy').astype(bool)
            with bench('gates', frames=clip.num_frames):
                cut, report, reason = gates(clip, valid, config)
            if reason:
                excluded.append({'take': rec.file_id, 'split': rec.split,
                                 'reason': reason, 'gates': report})
                continue
            with bench('annotations'):
                entry = take_entry(rec, buffer.cursor, clip, cut, report, context, config)
            with bench('encode_6d', frames=clip.num_frames):
                buffer.append(clip)
            entries.append(entry)
            zeroed = clip.metadata.tags.get('zeroed_joints', zeroed)
        except Exception as exc:
            errors.append(f'{rec.file_id}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(out_dir, person, errors, config, excluded=excluded, bench=bench)

    vendor, number = person.split('_P')
    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'participant': {
            'key': person, 'vendor': vendor, 'number': number,
            'spellings': sorted({r.fields[3] for r in recordings}),
            'splits_in_corpus': context['splits_in_corpus'],
            'personality': context['personality'],
        },
        'source_format': 'smplh',
        'zeroed_source_joints': zeroed,
        'takes': entries,
        'excluded': excluded,
        'errors': errors,
    })
    return GroupResult(
        person, buffer.cursor, len(entries), bytes_out, bench, errors,
        excluded=len(excluded),
        extra={'step_events': sum(e['gates']['step_events'] for e in entries),
               'cut_frames': sum(b - a for e in entries for a, b in e['mask']['need_cut']),
               'words': sum(len(e['words']) for e in entries)},
    )


def seamless_summary(out_root: Path, config: dict, resummarise: bool = False) -> dict:
    def per_group(name: str, meta: dict) -> dict:
        participant = meta.get('participant') or {}
        return {
            'vendor': name.split('_')[0],
            'splits': sorted({t['split'] for t in meta.get('takes') or [] if 'split' in t}),
            'also_in_train': 'train' in (participant.get('splits_in_corpus') or []),
        }

    return summarise_tree(
        out_root, config, group_key='participants', per_group=per_group,
        expected=declared_groups(config, 'participants'),
        resummarise=resummarise,
        extras={'source_format': 'smplh', 'group_by': config['group_by'],
                'scope': {'splits': config['splits'], 'labels': config['labels']},
                'describes': config['describes']},
    )


def write_summary(out_root: Path, config: dict, resummarise: bool = False) -> dict:
    summary = seamless_summary(out_root, config, resummarise=resummarise)
    (out_root / 'dataset.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'seamless.yaml')
    ap.add_argument('--participants', nargs='*', default=None,
                    help='people to build, e.g. V00_P0844; default everyone in scope')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', type=Path, default=None, help='override config output')
    ap.add_argument('--force', action='store_true', help='rebuild people already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)
    out_root = Path(config['output'])

    if args.resummarise:
        if not sorted(out_root.glob('*/meta.json')):
            print(f'no participants under {out_root}')
            return 1
        totals = write_summary(out_root, config, resummarise=True)['totals']
        print(f'summarised {totals["participants"]} people, {totals["takes"]} takes, '
              f'{totals["hours"]} h, {totals["errors"]} errors, {totals["excluded"]} excluded')
        return 0

    only = set(args.participants) if args.participants else None
    started = time.time()
    print(f'config : {args.config}\noutput : {out_root}')
    print('Screening the ingested tree from headers...')
    recordings = discover(config, only)
    by_person: dict[str, list[Recording]] = defaultdict(list)
    for rec in recordings:
        by_person[rec.person].append(rec)
    reasons = Counter((r.reason or '').split(':')[0] for r in recordings if r.reason)
    print(f'  {len(recordings):,} recordings, {len(by_person)} people, '
          f'{sum(r.smplh_rows for r in recordings if not r.reason) / 30 / 3600:.1f} h buildable, '
          f'screened in {time.time() - started:.1f}s')
    for reason, count in reasons.most_common():
        print(f'  excluded at screening: {count:>4}  {reason}')

    if only is None:
        for key, actual in (('people_in_scope', len(by_person)), ('recordings', len(recordings))):
            if actual != config['expected'][key]:
                print(f'  NOTE: found {actual} {key}, config expects {config["expected"][key]}')
    elif only - set(by_person):
        print(f'  CONTRACT: requested people not in scope: {sorted(only - set(by_person))}')

    tables = read_tables(config)
    pending = pending_groups(dict(sorted(by_person.items())), out_root, args.force)
    out_root.mkdir(parents=True, exist_ok=True)
    if not pending:
        totals = write_summary(out_root, config, resummarise=True)['totals']
        print(f'Nothing to build -- every requested person is present (--force to redo). '
              f'Tree: {totals["participants"]} people, {totals["hours"]} h.')
        return 0

    print(f'\nBuilding {len(pending)} people on {args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_person, person, group,
                               person_context(person, group, tables), config): person
                   for person, group in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  {result.group:>10}  {result.takes:>3} takes  {result.frames:>9,} frames  '
                  f'{result.bytes_out / 2**20:>7.1f} MB  {result.excluded} excluded'
                  + (f'  {len(result.errors)} ERRORS' if result.errors else ''))
            for error in result.errors[:3]:
                print(f'        {error}')

    account(written=sum(r.takes for r in results),
            errors=sum(r.excluded + len(r.errors) for r in results),
            screened=sum(len(group) for group in pending.values()),
            partial=only is not None)

    totals = write_summary(out_root, config)['totals']
    print(f'\n  {totals["participants"]}/{config["expected"]["participants"]} people, '
          f'{totals["takes"]} takes, {totals["hours"]} h, '
          f'{totals["bytes_out"] / 2**30:.2f} GB, {totals["excluded"]} excluded, '
          f'{totals["errors"]} errors, in {(time.time() - started) / 60:.1f} min')
    print(f'  gates: {sum(r.extra.get("step_events", 0) for r in results):,} step events, '
          f'{sum(r.extra.get("cut_frames", 0) for r in results):,} frames cut; '
          f'{sum(r.extra.get("words", 0) for r in results):,} words placed')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
