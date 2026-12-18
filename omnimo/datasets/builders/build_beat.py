"""Build beat from user-supplied inputs."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


from omnimo.datasets.audio import wav_info
from omnimo.datasets.bench import Benchmark
from omnimo.datasets.build import (
    GroupBuffer,
    GroupResult,
    declared_groups,
    describe_code,
    failed_group,
    interval_options,
    load_config,
    pending_groups,
    read_emotion,
    stand_on_floor,
    summarise_tree,
)
from omnimo.datasets.intervals import convert_spans
from omnimo.datasets.textgrid import read_textgrid
from omnimo.parsers.datasets import PARSERS
from omnimo.pipeline.transforms import FpsResampler, resampled_length


@dataclass
class Take:
    stem:        str
    speaker_id:  str
    speaker:     str
    rec_type:    int
    start_id:    int
    bvh:         Path
    source_fps:  float
    source_frames: int
    duration:    float
    audio_duration: float
    drift:       float
    fps_repaired: bool
    bvh_bytes:   int
    excluded:    str | None = None
    frames_30:   int = 0
    truncated_by: int = 0


def _bvh_header(path: Path) -> tuple[int, float] | None:
    text = path.open('rb').read(400_000).decode('utf8', 'ignore')
    frames = re.search(r'Frames:\s*(-?\d+)', text)
    period = re.search(r'Frame Time:\s*([\d.eE+-]+)', text)
    if not frames or not period:
        return None
    count = int(frames.group(1))
    if count <= 0:
        return None
    return count, float(period.group(1))


def screen(config: dict, only: set[str] | None) -> list[Take]:
    raw = Path(config['roots']['raw'])
    pattern = re.compile(config['filename'])
    target_fps = float(config['target_fps'])
    repair = config['fps_repair']
    integrity = config['integrity']
    tol = integrity['max_drift']
    hard_excluded = set(integrity.get('exclude') or [])
    speakers: dict[str, str] = {}

    paths = sorted(raw.glob(config['discover']))
    if only:
        paths = [p for p in paths if p.parent.name in only]
    if not paths:
        raise FileNotFoundError(f'No files matching {config["discover"]!r} under {raw}')

    def inspect(bvh: Path) -> Take | None:
        stem = bvh.stem
        fields = pattern.fullmatch(stem)
        if not fields:
            raise ValueError(
                f'{stem!r} does not match the configured filename pattern. '
                f'Either the corpus changed or configs/beat.yaml is stale.'
            )
        speaker_id = fields['speaker_id']
        if bvh.parent.name != speaker_id:
            raise ValueError("Group each BVH under its numeric speaker folder.")
        if speakers.setdefault(speaker_id, fields['speaker']) != fields['speaker']:
            raise ValueError(
                f'{stem!r}: speaker {speaker_id} is {fields["speaker"]!r} in the '
                f'filename but {speakers.get(speaker_id)!r} in other local filenames.'
            )

        base = Take(
            stem=stem, speaker_id=speaker_id, speaker=fields['speaker'],
            rec_type=int(fields['rec_type']), start_id=int(fields['start']),
            bvh=bvh, source_fps=0.0, source_frames=0, duration=0.0,
            audio_duration=0.0, drift=0.0, fps_repaired=False,
            bvh_bytes=bvh.stat().st_size,
        )

        if stem in hard_excluded:
            base.excluded = 'listed in config integrity.exclude'
            return base

        header = _bvh_header(bvh)
        if header is None:
            base.excluded = 'malformed BVH header (missing or non-positive Frames)'
            return base
        base.source_frames, frame_time = header

        try:
            audio = wav_info(bvh.with_suffix('.wav'))
        except (OSError, ValueError) as exc:
            base.excluded = f'audio unreadable: {exc}'
            return base
        base.audio_duration = audio.duration
        if audio.is_empty:
            base.excluded = 'audio data chunk is empty'
            return base

        declared = 1.0 / frame_time if frame_time > 0 else 0.0
        if repair['trust_header']:
            base.source_fps = declared
        else:
            observed = base.source_frames / audio.duration
            base.source_fps = float(
                min(repair['snap_to'], key=lambda c: abs(observed - c))
            )
            base.fps_repaired = abs(base.source_fps - declared) > 0.5

        base.duration = base.source_frames / base.source_fps
        base.drift = abs(base.duration - audio.duration)
        limit = max(tol['absolute'], tol['relative'] * audio.duration)
        if base.drift > limit:
            base.excluded = (
                f'motion/audio drift {base.drift:.2f}s exceeds '
                f'max({tol["absolute"]}, {tol["relative"]:.0%}) = {limit:.2f}s'
            )
            return base

        base.frames_30 = resampled_length(base.source_frames, base.source_fps, target_fps)
        return base

    takes: list[Take] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for take in pool.map(inspect, paths):
            if take is not None:
                takes.append(take)


    takes.sort(key=lambda t: (t.speaker_id.zfill(4), t.rec_type, t.start_id, t.stem))
    return takes


def read_semantic(path: Path, config: dict, frames: int, fps: float) -> tuple[list, list, int]:
    vocabulary = config['semantic_types']
    raw_spans: list[tuple[float, float, dict]] = []
    raw_mask:  list[tuple[float, float, dict]] = []

    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 4 or not parts[0].strip():
                continue
            kind = parts[0].strip()
            known = vocabulary.get(kind)
            if known is None:
                raise ValueError(
                    f'{path.name}: semantic type {kind!r} is not in configs/beat.yaml. '
                    f'Known: {sorted(vocabulary)}'
                )
            start, end = float(parts[1]), float(parts[2])


            score = float(parts[4]) if len(parts) > 4 and parts[4].strip() else None
            word  = parts[5].strip() if len(parts) > 5 and parts[5].strip() else None

            payload = {'type': kind, 'class_id': known['id'],
                       'category': known['category'], 'score': score}
            if word:
                payload['word'] = word

            (raw_mask if known['kind'] == 'mask' else raw_spans).append(
                (start, end, payload)
            )

    options = interval_options(config)
    spans, dropped_a = convert_spans(raw_spans, fps, frames, **options)
    mask,  dropped_b = convert_spans(raw_mask,  fps, frames, **options)
    return spans, mask, dropped_a + dropped_b


def read_transcript(path: Path, config: dict, frames: int, fps: float) -> tuple[dict, int]:
    tiers = read_textgrid(path)
    options = interval_options(config)
    out: dict[str, list] = {}
    dropped = 0

    for tier in config['modalities']['transcript']['tiers']:
        intervals = tiers.get(tier, [])
        spans = [(i.start, i.end, {'text': i.text}) for i in intervals if i.text]
        converted, lost = convert_spans(spans, fps, frames, **options)
        out[tier] = converted
        dropped += lost

    return out, dropped


def build_speaker(speaker_id: str, takes: list[Take], config: dict) -> GroupResult:
    bench = Benchmark()
    target_fps = float(config['target_fps'])
    out_dir = Path(config['output']) / speaker_id

    raw = Path(config['roots']['raw'])
    sem = Path(config['roots']['sem'])

    parser = PARSERS[config['parser']]()


    setattr(parser, "ON_FRAME_MISMATCH", config.get('on_frame_mismatch', 'raise'))
    resampler = FpsResampler(target_fps=target_fps)
    tol = config['integrity']['max_drift']

    stand = bool(config.get('stand_on_floor'))

    usable  = [t for t in takes if t.excluded is None]
    skipped = [t for t in takes if t.excluded is not None]

    buffer = GroupBuffer(sum(t.frames_30 for t in usable), target_fps)
    entries: list[dict] = []
    errors: list[str] = []

    for take in usable:
        try:
            with bench('parse_bvh', frames=take.source_frames, bytes=take.bvh_bytes):
                clip = parser.parse(take.bvh)


            if abs(clip.fps - take.source_fps) > 0.5:
                clip.fps = take.source_fps


            actual = clip.num_frames
            if actual != take.source_frames:
                take.truncated_by = take.source_frames - actual
                take.source_frames = actual
                take.duration = actual / take.source_fps
                take.drift = abs(take.duration - take.audio_duration)
                limit = max(tol['absolute'], tol['relative'] * take.audio_duration)
                if take.drift > limit:
                    take.excluded = (
                        f'motion block short by {take.truncated_by} frames; drift '
                        f'{take.drift:.2f}s then exceeds {limit:.2f}s'
                    )
                    skipped.append(take)
                    continue
                take.frames_30 = resampled_length(actual, take.source_fps, target_fps)

            with bench('resample', frames=take.frames_30):
                clip = resampler._apply(clip)

            if clip.num_frames > take.frames_30:
                raise ValueError(
                    f'predicted at most {take.frames_30} frames after resampling but '
                    f'got {clip.num_frames}; the length formula and FpsResampler disagree'
                )


            if stand and 'root_retarget_policy' not in clip.metadata.tags:
                stand_on_floor(clip)

            with bench('encode_6d', frames=clip.num_frames):
                start, _ = buffer.append(clip)

            with bench('annotations'):
                entry = _take_entry(take, clip.num_frames, start, target_fps,
                                    config, raw, sem)
            entries.append(entry)

        except Exception as exc:
            errors.append(f'{take.stem}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(
            out_dir, speaker_id, errors, config, bench=bench,
            excluded=[
                {'sequence_id': t.stem, 'reason': t.excluded,
                 'drift_s': round(t.drift, 3) if t.drift else None}
                for t in skipped
            ])


    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'speaker': {'id': speaker_id, 'name': takes[0].speaker},
        'takes': entries,
        'excluded': [
            {'sequence_id': t.stem, 'reason': t.excluded,
             'drift_s': round(t.drift, 3) if t.drift else None}
            for t in skipped
        ],
        'errors': errors,
    })
    return GroupResult(speaker_id, buffer.cursor, len(entries), bytes_out,
                       bench, errors, excluded=len(skipped))


def _take_entry(take: Take, frames: int, offset: int, fps: float,
                config: dict, raw: Path, sem: Path) -> dict:
    stem = take.stem
    audio_path = raw / take.speaker_id / f'{stem}.wav'
    face_path  = raw / take.speaker_id / f'{stem}.json'
    grid_path  = raw / take.speaker_id / f'{stem}.TextGrid'

    spans, mask, dropped_sem = read_semantic(
        sem / take.speaker_id / f'{stem}.txt', config, frames, fps
    )
    emotion = read_emotion(
        sem / take.speaker_id / f'{stem}.csv', config, frames, fps
    )

    transcript: dict[str, list] = {}
    dropped_txt = 0
    if grid_path.exists():
        transcript, dropped_txt = read_transcript(grid_path, config, frames, fps)

    audio = wav_info(audio_path)
    return {
        'sequence_id': stem,
        'recording_type': take.rec_type,
        'frame_start': int(offset),
        'frame_end': int(offset + frames),
        'source': {
            'fps': take.source_fps, 'frames': take.source_frames,
            'duration_s': round(take.duration, 3),
            'drift_s': round(take.drift, 3),
            'fps_repaired': take.fps_repaired,
            'truncated_by': take.truncated_by,
        },
        'emotion': emotion,
        'semantic': spans,
        'mask': {'need_cut': [[m['frame_start'], m['frame_end']] for m in mask]},
        'words': transcript.get('words', []),
        'phones': transcript.get('phones', []),
        'dropped_intervals': dropped_sem + dropped_txt,
        'modalities': {
            'audio': {
                'path': str(audio_path.relative_to(raw.parent)).replace('\\', '/'),
                'sample_rate': audio.sample_rate,
                'format': audio.format,
                'samples_per_frame': round(audio.sample_rate / fps, 4),
            },
            'face': {
                'path': str(face_path.relative_to(raw.parent)).replace('\\', '/'),
                'source_fps': config['modalities']['face']['rate'],
                'frames_per_motion_frame': config['modalities']['face']['rate'] / fps,
            },
            'transcript': {
                'path': str(grid_path.relative_to(raw.parent)).replace('\\', '/')
                        if grid_path.exists() else None,
            },
        },
    }


def validate_totals(takes: list[Take], config: dict, partial: bool) -> None:
    if partial:
        return
    expected = config['expected']
    speakers = {t.speaker_id for t in takes}
    problems = []
    if len(speakers) != expected['speakers']:
        problems.append(f'{len(speakers)} speakers, config expects {expected["speakers"]}')
    if len(takes) != expected['takes']:
        problems.append(f'{len(takes)} takes, config expects {expected["takes"]}')
    if problems:
        raise SystemExit(
            'Corpus does not match configs/beat.yaml:\n  ' + '\n  '.join(problems)
            + '\nUpdate the config deliberately, or check the download.'
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'beat.yaml')
    ap.add_argument('--speakers', nargs='*', default=None,
                    help='subset of speaker ids; omit for all')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, default=None, help='override config output')
    ap.add_argument('--force', action='store_true', help='rebuild speakers already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)
    out_root = Path(config['output'])

    if args.resummarise:
        return resummarise(config)

    only = set(args.speakers) if args.speakers else None
    print(f'config  : {args.config}')
    print(f'output  : {out_root}')
    print(f'speakers: {"all" if only is None else sorted(only, key=int)}')
    print(f'code    : {describe_code(config)}')

    started = time.perf_counter()
    print('\nScreening headers (fps repair + drift)...')
    takes = screen(config, only)
    validate_totals(takes, config, partial=only is not None)

    usable = [t for t in takes if t.excluded is None]
    by_speaker: dict[str, list[Take]] = defaultdict(list)
    for take in takes:
        by_speaker[take.speaker_id].append(take)

    repaired = sum(1 for t in usable if t.fps_repaired)
    print(f'  {len(takes)} takes, {len(usable)} usable, '
          f'{len(takes) - len(usable)} excluded, {repaired} fps-repaired')
    print(f'  {sum(t.frames_30 for t in usable):,} frames at {config["target_fps"]} fps '
          f'from {sum(t.bvh_bytes for t in usable) / 1e9:.1f} GB of BVH')
    print(f'  screening took {time.perf_counter() - started:.1f}s\n')

    pending = pending_groups(
        dict(sorted(by_speaker.items(), key=lambda kv: int(kv[0]))),
        out_root, args.force,
    )
    if not pending:


        summary = summarise(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8'
        )
        print('Nothing to build — every requested speaker is already present '
              '(--force to redo).')
        print(f'  tree: {summary["totals"]["speakers"]}/{config["expected"]["speakers"]} speakers, '
              f'{summary["totals"]["takes"]:,} takes, {summary["totals"]["hours"]} hours, '
              f'{summary["totals"]["bytes_out"] / 1e9:.2f} GB')
        return 0

    build_started = time.perf_counter()
    total = Benchmark()
    results: list[GroupResult] = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(build_speaker, sid, group, config): sid
            for sid, group in pending.items()
        }
        for done in as_completed(futures):
            sid = futures[done]
            try:
                result = done.result()
            except Exception as exc:
                print(f'  speaker {sid:>2}  FAILED: {type(exc).__name__}: {exc}')
                continue
            results.append(result)
            total.merge(result.bench)
            print(f'  speaker {sid:>2}  {result.takes:>3} takes  '
                  f'{result.frames:>9,} frames  {result.bytes_out / 1e6:>7.1f} MB'
                  + (f'  {len(result.errors)} errors' if result.errors else ''))

    wall = time.perf_counter() - build_started
    frames = sum(r.frames for r in results)
    bytes_in = sum(t.bvh_bytes for t in usable
                   if t.speaker_id in pending and t.excluded is None)

    print(f'\n{total.report(total_wall=wall)}')
    print(f'\n  {frames:,} frames written from {bytes_in / 1e9:.1f} GB '
          f'in {wall / 60:.1f} min  '
          f'({frames / wall:,.0f} output frames/s, {bytes_in / 1e6 / wall:,.0f} MB/s in)')

    out_root.mkdir(parents=True, exist_ok=True)
    summary = summarise(out_root, config)
    (out_root / 'dataset.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    total.save(out_root / 'benchmark.json')
    print(f'\n  {summary["totals"]["speakers"]}/{config["expected"]["speakers"]} speakers, '
          f'{summary["totals"]["takes"]:,} takes, {summary["totals"]["hours"]} hours, '
          f'{summary["totals"]["bytes_out"] / 1e9:.2f} GB on disk')
    print(f'  wrote {out_root / "dataset.json"} and benchmark.json')

    failures = sum(len(r.errors) for r in results)
    if failures:
        print(f'  WARNING: {failures} take(s) failed to process; see meta.json errors')
    if summary['partial']:
        print(f'  NOTE: tree is incomplete — {summary["totals"]["speakers"]} of '
              f'{config["expected"]["speakers"]} speakers present')
    return 0


def summarise(out_root: Path, config: dict, resummarise: bool = False) -> dict:
    return summarise_tree(
        out_root, config, group_key='speakers',
        per_group=lambda name, meta: {'name': meta['speaker']['name']},
        expected=declared_groups(config, 'speakers'),
        resummarise=resummarise,
    )


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no speakers under {out_root}')
        return 1

    summary = summarise(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'summarised {t["speakers"]} speakers, {t["takes"]:,} takes, '
          f'{t["frames"]:,} frames, {t["hours"]} h, '
          f'{t["bytes_out"] / 1e9:.2f} GB, {t["errors"]} errors')
    print(f'wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
