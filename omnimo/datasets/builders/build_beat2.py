"""Build beat2 from user-supplied inputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np


from omnimo.datasets.audio import wav_info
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
    read_emotion,
    summarise_tree,
)
from omnimo.datasets.intervals import convert_spans
from omnimo.datasets.textgrid import read_textgrid
from omnimo.parsers.datasets import PARSERS


@dataclass
class Take:
    stem:       str
    speaker_id: str
    speaker:    str
    rec_type:   int
    npz:        Path
    frames:     int = 0
    fps:        float = 30.0
    duration:   float = 0.0
    audio_duration: float = 0.0
    drift:      float = 0.0
    npz_bytes:  int = 0
    excluded:   str | None = None


def _npz_header(path: Path, width: int) -> tuple[int, float] | None:
    try:
        with np.load(path, allow_pickle=False) as take:
            shape = take['poses'].shape
            rate = float(take['mocap_frame_rate']) if 'mocap_frame_rate' in take \
                else 30.0
    except Exception:
        return None
    if len(shape) != 2 or not shape[0] or shape[1] != width or not np.isclose(rate, 30):
        return None
    return int(shape[0]), rate


def screen(config: dict, only: set[str] | None) -> list[Take]:
    raw = Path(config['roots']['raw'])
    pattern = re.compile(config['filename'])
    width = int(config['integrity']['pose_width'])
    tol = config['integrity']['max_drift']
    excluded_ids = set(config['integrity'].get('exclude') or [])
    padding = float(config['integrity'].get('audio_padding_s', 0.0))
    speakers: dict[str, str] = {}

    paths = sorted(raw.glob(config['discover']))
    if not paths:
        raise FileNotFoundError(
            f'No files matching {config["discover"]!r} under {raw}'
        )


    beat_v1 = Path(config['roots'].get('beat_v1', ''))
    if not beat_v1.is_dir():
        raise FileNotFoundError(
            f'roots.beat_v1 is {beat_v1} which is not a directory. BEAT2 ships '
            f'no emotion labels, so building it needs BEAT v1 present for its '
            f'per-take csv.'
        )

    takes: list[Take] = []
    for path in paths:
        match = pattern.fullmatch(path.stem)
        if not match:
            raise ValueError(
                f'{path.name}: does not match the filename contract '
                f'{config["filename"]!r}'
            )
        fields = match.groupdict()
        speaker_id = fields['speaker_id']

        declared = speakers.setdefault(speaker_id, fields['speaker'])
        if declared != fields['speaker']:
            raise ValueError(
                f'{path.name}: speaker {speaker_id} is {declared!r} in the '
                f'other local files but {fields["speaker"]!r} in the filename'
            )

        if only is not None and speaker_id not in only:
            continue

        take = Take(stem=path.stem, speaker_id=speaker_id,
                    speaker=fields['speaker'], rec_type=int(fields['rec_type']),
                    npz=path, npz_bytes=path.stat().st_size)

        if take.stem in excluded_ids:
            take.excluded = 'listed in config integrity.exclude'
            takes.append(take)
            continue

        header = _npz_header(path, width)
        if header is None:
            take.excluded = (
                f'unreadable, or poses is not (T, {width}) for 55 axis-angle '
                f'joints — a file storing hand pose as PCA would land here'
            )
            takes.append(take)
            continue

        take.frames, take.fps = header
        take.duration = take.frames / take.fps

        label = beat_v1 / speaker_id / f"{take.stem}.csv"
        if not label.is_file():
            raise ValueError("Supply --beat-v1 with a matching <speaker_id>/<stem>.csv.")
        audio_path = Path(_expand(config['modalities']['audio']['path'],
                                  config, take.stem))
        if audio_path.exists():
            try:
                info = wav_info(audio_path)
                take.audio_duration = info.duration


                earliest_end = take.audio_duration - padding
                take.drift = max(0.0, earliest_end - take.duration)
                if take.duration > take.audio_duration:
                    take.drift = take.duration - take.audio_duration

                limit = max(tol['absolute'], tol['relative'] * take.audio_duration)
                if take.drift > limit:
                    take.excluded = (
                        f'motion {take.duration:.2f}s against audio '
                        f'{take.audio_duration:.2f}s; drift {take.drift:.2f}s '
                        f'beyond {padding:.0f}s padding exceeds {limit:.2f}s'
                    )
            except Exception as exc:
                take.excluded = f'audio unreadable: {type(exc).__name__}'

        takes.append(take)

    return takes


def _expand(template: str, config: dict, stem: str, speaker_id: str = '') -> str:
    return template.format(
        raw=config['roots']['raw'],
        beat_v1=config['roots'].get('beat_v1', ''),
        speaker_id=speaker_id,
        stem=stem,
    )


def read_semantic(path: Path, config: dict, frames: int,
                  fps: float) -> tuple[list, list, int]:
    vocabulary = config['semantic_types']
    raw_spans: list[tuple[float, float, dict]] = []
    raw_mask: list[tuple[float, float, dict]] = []

    with open(path, encoding='utf-8', errors='replace') as handle:
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 4 or not parts[0].strip():
                continue
            kind = parts[0].strip()
            known = vocabulary.get(kind)
            if known is None:
                raise ValueError(
                    f'{path.name}: semantic type {kind!r} is not in '
                    f'configs/beat2.yaml. Known: {sorted(vocabulary)}'
                )
            start, end = float(parts[1]), float(parts[2])
            score = float(parts[4]) if len(parts) > 4 and parts[4].strip() else None
            word = parts[5].strip() if len(parts) > 5 and parts[5].strip() else None

            payload = {'type': kind, 'class_id': known['id'],
                       'category': known['category'], 'score': score}
            if word:
                payload['word'] = word

            (raw_mask if known['kind'] == 'mask' else raw_spans).append(
                (start, end, payload))

    options = interval_options(config)
    spans, dropped_a = convert_spans(raw_spans, fps, frames, **options)
    mask, dropped_b = convert_spans(raw_mask, fps, frames, **options)
    return spans, mask, dropped_a + dropped_b


def read_transcript(path: Path, config: dict, frames: int,
                    fps: float) -> tuple[dict, int]:
    tiers = read_textgrid(path)
    options = interval_options(config)
    out: dict[str, list] = {}
    dropped = 0
    for tier in config['modalities']['transcript']['tiers']:
        spans = [(i.start, i.end, {'text': i.text})
                 for i in tiers.get(tier, []) if i.text]
        converted, lost = convert_spans(spans, fps, frames, **options)
        out[tier] = converted
        dropped += lost
    return out, dropped


def build_speaker(speaker_id: str, takes: list[Take], config: dict,
                  split: dict[str, str]) -> GroupResult:
    bench = Benchmark()
    fps = float(config['target_fps'])
    out_dir = Path(config['output']) / speaker_id

    parser = PARSERS[config['parser']](
        model_path=config['smplx_model'])

    usable = [t for t in takes if t.excluded is None]
    skipped = [t for t in takes if t.excluded is not None]

    buffer = GroupBuffer(sum(t.frames for t in usable), fps)
    entries: list[dict] = []
    errors: list[str] = []

    for take in usable:
        try:
            with bench('parse_smplx', frames=take.frames, bytes=take.npz_bytes):
                clip = parser.parse(take.npz)

            if clip.num_frames != take.frames:
                raise ValueError(
                    f'screening saw {take.frames} frames, the parse gave '
                    f'{clip.num_frames}'
                )

            with bench('encode_6d', frames=clip.num_frames):
                start, _ = buffer.append(clip)

            with bench('annotations'):
                entries.append(_take_entry(take, clip.num_frames, start, fps,
                                           config, split))

        except Exception as exc:
            errors.append(f'{take.stem}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(
            out_dir, speaker_id, errors, config, bench=bench,
            excluded=[{'sequence_id': t.stem, 'reason': t.excluded,
                       'drift_s': round(t.drift, 3) if t.drift else None}
                      for t in skipped])


    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'speaker': {'id': speaker_id, 'name': takes[0].speaker},
        'source_format': 'smplx',
        'takes': entries,
        'excluded': [{'sequence_id': t.stem, 'reason': t.excluded,
                      'drift_s': round(t.drift, 3) if t.drift else None}
                     for t in skipped],
        'errors': errors,
    })
    return GroupResult(speaker_id, buffer.cursor, len(entries), bytes_out,
                       bench, errors, excluded=len(skipped))


def _take_entry(take: Take, frames: int, offset: int, fps: float,
                config: dict, split: dict[str, str]) -> dict:
    stem = take.stem
    raw = Path(config['roots']['raw'])
    audio_path = Path(_expand(config['modalities']['audio']['path'], config, stem))
    grid_path = Path(_expand(config['modalities']['transcript']['path'], config, stem))
    sem_path = Path(_expand(config['modalities']['semantic']['path'], config, stem))
    emo_path = Path(_expand(config['modalities']['emotion']['path'], config, stem,
                            take.speaker_id))

    spans: list = []
    mask: list = []
    dropped_sem = 0
    if sem_path.exists():
        spans, mask, dropped_sem = read_semantic(sem_path, config, frames, fps)

    transcript: dict[str, list] = {}
    dropped_txt = 0
    if grid_path.exists():
        transcript, dropped_txt = read_transcript(grid_path, config, frames, fps)

    audio = wav_info(audio_path) if audio_path.exists() else None


    emotion = read_emotion(emo_path, config, frames, fps)
    emotion['source'] = config['modalities']['emotion']['source']

    def relative(path: Path) -> str | None:
        return str(path.relative_to(raw.parent)).replace('\\', '/') \
            if path.exists() else None

    return {
        'sequence_id': stem,
        'recording_type': take.rec_type,
        'frame_start': int(offset),
        'frame_end': int(offset + frames),
        'split': split.get(stem),
        'source': {
            'fps': take.fps,
            'frames': take.frames,
            'duration_s': round(take.duration, 3),
            'drift_s': round(take.drift, 3),
            'format': 'smplx',
        },
        'emotion': emotion,
        'semantic': spans,
        'mask': {'need_cut': [[m['frame_start'], m['frame_end']] for m in mask]},
        'words': transcript.get('words', []),
        'phones': transcript.get('phones', []),
        'dropped_intervals': dropped_sem + dropped_txt,
        'modalities': {
            'audio': {
                'path': relative(audio_path),
                'sample_rate': audio.sample_rate if audio else None,
                'format': audio.format if audio else None,
                'samples_per_frame': round(audio.sample_rate / fps, 4)
                                     if audio else None,
            },
            'transcript': {'path': relative(grid_path)},
            'semantic': {'path': relative(sem_path)},


            'emotion': {
                'path': str(emo_path.relative_to(
                    Path(config['roots']['beat_v1']).parent)).replace('\\', '/'),
                'source': config['modalities']['emotion']['source'],
            },
        },
    }


def read_split(config: dict) -> dict[str, str]:
    path = Path(_expand(config['modalities']['split']['path'], config, ''))
    if not path.exists():
        return {}
    with open(path, encoding='utf-8-sig') as handle:
        return {row['id'].strip().removesuffix('.npz'): row['type'].strip() for row in csv.DictReader(handle)
                if row.get('id')}


def cross_check_against_beat(stems: list[str], config: dict) -> list[str]:
    if not config.get('beat_v1_tree'):
        return []
    beat = Path(config['beat_v1_tree'])
    if not beat.is_dir():
        return []
    known: set[str] = set()
    for meta_path in beat.glob('*/meta.json'):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        known.update(t['sequence_id'] for t in meta['takes'])
    if not known:
        return []
    return sorted(s for s in stems if s not in known)


def written_stems(out_root: Path) -> list[str]:
    return [t['sequence_id']
            for meta_path in sorted(out_root.glob('*/meta.json'))
            for t in json.loads(meta_path.read_text(encoding='utf-8'))['takes']]


def beat2_summary(out_root: Path, config: dict,
                  orphans: list[str], resummarise: bool = False) -> dict:
    return summarise_tree(
        out_root, config, group_key='speakers',
        per_group=lambda name, meta: {'name': meta['speaker']['name']},
        expected=declared_groups(config, 'speakers'),
        resummarise=resummarise,
        extras={
            'source_format': 'smplx',
            'cross_encoding': {
                'beat_v1_tree_seen': bool(orphans) or None,
                'takes_absent_from_beat_v1': orphans,
            },
        },
    )


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no speakers under {out_root}')
        return 1

    orphans = cross_check_against_beat(written_stems(out_root), config)
    summary = beat2_summary(out_root, config, orphans=orphans,
                            resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'summarised {t["speakers"]} speakers, {t["takes"]} takes, '
          f'{t["frames"]:,} frames, {t["hours"]} h, '
          f'{t["bytes_out"] / 2**30:.2f} GB, {t["errors"]} errors')
    print(f'wrote {out_root / "dataset.json"}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'beat2.yaml')
    ap.add_argument('--speakers', nargs='*', default=None,
                    help='speaker ids to build; default all')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, default=None, help='override config output')
    ap.add_argument('--force', action='store_true', help='rebuild speakers already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)

    if args.resummarise:
        return resummarise(config)

    model = config.get('smplx_model')
    if not model or not Path(model).is_file():
        print(f'ERROR: SMPL-X model not found: {model}\n'
              f'  Joint positions are a function of `betas` and are not in the '
              f'take files, so the model is required. Set smplx_model in the '
              f'config or OMNIMO_SMPLX_MODEL in the environment.', file=sys.stderr)
        return 2

    only = set(args.speakers) if args.speakers else None
    partial = only is not None

    print(f'config  : {args.config}')
    print(f'output  : {config["output"]}')
    print(f'model   : {model}')
    print(f'speakers: {"all" if only is None else ", ".join(sorted(only, key=int))}')

    started = time.time()
    print('\nScreening...')
    takes = screen(config, only)
    usable = [t for t in takes if t.excluded is None]
    frames = sum(t.frames for t in usable)
    print(f'  {len(takes)} takes, {len(usable)} usable, '
          f'{len(takes) - len(usable)} excluded')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.1f} h)')
    print(f'  screening took {time.time() - started:.1f}s')

    orphans = cross_check_against_beat(
        [t.stem for t in usable], config)
    if orphans:
        print(f'  NOTE: {len(orphans)} takes have no BEAT v1 counterpart: '
              f'{orphans[:4]}')

    split = read_split(config)
    by_speaker: dict[str, list[Take]] = defaultdict(list)
    for take in takes:
        by_speaker[take.speaker_id].append(take)

    out_root = Path(config['output'])
    pending = pending_groups(
        dict(sorted(by_speaker.items(), key=lambda kv: int(kv[0]))),
        out_root, args.force,
    )
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = beat2_summary(out_root, config, orphans=orphans,
                                resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('Nothing to build — every requested speaker is already present '
              '(--force to redo).')
        t = summary['totals']
        print(f'  tree: {t["speakers"]}/{config["expected"]["speakers"]} speakers, '
              f'{t["takes"]} takes, {t["hours"]} hours, '
              f'{t["bytes_out"] / 2**30:.2f} GB')
        return 0

    print(f'\nBuilding {len(pending)} speakers on {args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_speaker, sid, group, config, split): sid
                   for sid, group in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  speaker {result.group:>3}  {result.takes:>4} takes  '
                  f'{result.frames:>9,} frames  '
                  f'{result.bytes_out / 2**20:>7.1f} MB'
                  + (f'  {len(result.errors)} ERRORS' if result.errors else ''))

    out_root.mkdir(parents=True, exist_ok=True)


    account(written=sum(r.takes for r in results),
            errors=sum(r.excluded + len(r.errors) for r in results),
            screened=sum(len(group) for group in pending.values()),
            partial=partial)
    if not partial and len(takes) != int(config['expected']['takes']):
        print(f'  NOTE: discovered {len(takes)} takes, config expects '
              f'{config["expected"]["takes"]}')

    summary = beat2_summary(out_root, config, orphans=orphans)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    totals = summary['totals']
    elapsed = time.time() - started
    print(f'\n  {totals["frames"]:,} frames written in {elapsed / 60:.1f} min')
    print(f'  {totals["speakers"]}/{config["expected"]["speakers"]} speakers, '
          f'{totals["takes"]} takes, {totals["hours"]} hours, '
          f'{totals["bytes_out"] / 2**30:.2f} GB on disk')
    if totals['errors']:
        print(f'  {totals["errors"]} takes failed; see meta.json errors')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
