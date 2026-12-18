"""Build trinity from user-supplied inputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


from omnimo.datasets.bench import Benchmark
from omnimo.datasets.build import (
    GroupBuffer,
    GroupResult,
    account,
    declared_groups,
    failed_group,
    load_config,
    pending_groups,
    read_whisper_words,
    rest_floor_offset,
    stand_on_floor,
    summarise_tree,
)
from omnimo.datasets.intervals import convert_spans
from omnimo.parsers.datasets import PARSERS
from omnimo.pipeline.transforms import FpsResampler, resampled_length


def bvh_header(path: Path) -> tuple[int, int, float, str]:
    joints, frames, frame_time, root = 0, 0, 0.0, ''
    with open(path, encoding='utf-8', errors='replace') as handle:
        for line in handle:
            text = line.strip()
            if text.startswith('ROOT'):
                joints += 1
                root = text.split(None, 1)[1]
            elif text.startswith('JOINT'):
                joints += 1
            elif text.startswith('Frames:'):
                frames = int(text.split(':')[1])
            elif text.startswith('Frame Time:'):
                frame_time = float(text.split(':')[1])
                break
    return joints, frames, (1.0 / frame_time if frame_time else 0.0), root


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as handle:
        return handle.getnframes() / handle.getframerate()


def read_strokes(path: Path) -> tuple[list[tuple[float, float, dict]], float]:
    spans: list[tuple[float, float, dict]] = []
    offset = 0.0
    with open(path, encoding='utf-8', errors='replace') as handle:
        for line in handle:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'TimeOffset':
                offset = float(parts[1])
                continue
            if parts[0] == 'start':
                continue
            if len(parts) < 3:
                continue
            try:
                start, end = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            payload = {'lexeme': parts[2]}
            if len(parts) > 3:
                payload['handedness'] = parts[3]
            spans.append((start, end, payload))
    return spans, offset


@dataclass
class Take:
    release:     str
    key:         str
    bvh:         Path
    audio:       Path | None
    joints:      int
    frames:      int
    fps:         float
    source_root: str = ''
    frames_out:  int = 0
    audio_s:     float = 0.0
    audio_start: float | None = None
    motion_start: float | None = None
    offset_s:    float | None = None
    audio_note:  str | None = None
    root_fix_deg: float | None = None
    root_motion: dict = field(default_factory=dict)
    fields:      dict = field(default_factory=dict)


def read_transcript(config: dict, take: Take, frames: int) -> tuple[list, dict]:
    spec = config['modalities'].get('transcript') or {}
    root = config['roots'].get('transcripts')
    if not root or not spec:
        return read_whisper_words(config, None, frames,
                                  float(config['target_fps']),
                                  unavailable='no transcripts configured')
    if take.offset_s is None:
        return read_whisper_words(
            config, None, frames, float(config['target_fps']),
            unavailable='no clapper offset, so audio times cannot be placed')

    path = Path(str(spec['path']).format(
        transcripts=root, release=take.release, take=take.key))
    return read_whisper_words(config, path, frames,
                              float(config['target_fps']),
                              offset=take.offset_s,
                              extra={'offset_s': round(take.offset_s, 4)})


def read_alignment(path: Path, columns: list[str]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    with open(path, encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            if 'Day' in columns:
                key = f"{int(row['Day'])}-{int(row['Take'])}"
            else:
                key = str(int(row['Take']))
            out[key] = (float(row['AudioStart']), float(row['MotionStart']))
    return out


def screen(config: dict, only: set[str] | None) -> list[Take]:
    raw = Path(config['roots']['raw'])
    target_fps = float(config['target_fps'])
    coverage = float(config['integrity']['min_audio_coverage'])
    truncated = set(config['known'].get('truncated_audio') or [])

    takes: list[Take] = []
    for name, spec in config['releases'].items():
        if only is not None and name not in only:
            continue
        base = raw / spec['dir']
        align = read_alignment(base / 'AlignmentTimes.csv', spec['alignment_columns'])
        pattern = re.compile(spec['filename'])

        for path in sorted(base.glob(spec['motion_glob'])):
            stem = path.stem
            if stem.endswith('.bvh'):
                stem = stem[:-4]
            match = pattern.match(stem)
            if not match:
                raise ValueError(f'{path.name}: does not match {spec["filename"]!r}')
            fields = {k: v for k, v in match.groupdict().items() if v is not None}

            key = (f"{int(fields['day'])}-{int(fields['seq'])}" if 'day' in fields
                   else str(int(fields['take'])))
            joints, frames, fps, source_root = bvh_header(path)

            audio_name = spec['audio_name'].format(
                take=int(fields.get('take', 0)),
                day=int(fields.get('day', 0)), seq=int(fields.get('seq', 0)))
            audio = base / 'Audio' / audio_name
            take = Take(release=name, key=key, bvh=path,
                        audio=audio if audio.exists() else None,
                        joints=joints, frames=frames, fps=fps, fields=fields,
                        source_root=source_root)

            if take.audio is None:
                take.audio_note = f'no audio file named {audio_name}'
            else:
                take.audio_s = wav_seconds(take.audio)

            clap = align.get(key)
            if clap is None:
                take.audio_note = f'no AlignmentTimes row for {key}'
            else:
                take.audio_start, take.motion_start = clap

                take.offset_s = -take.audio_start + (
                    0.0 if spec['motion_precut'] else take.motion_start)

            motion_s = frames / fps if fps else 0.0
            if take.audio is not None and motion_s > 0:
                if stem in truncated or take.audio_s < coverage * motion_s:
                    take.audio_note = (
                        f'audio {take.audio_s:.1f}s covers less than '
                        f'{coverage:.0%} of motion {motion_s:.1f}s; dropped')
                    take.audio = None
                    take.offset_s = None

            take.frames_out = resampled_length(frames, fps, target_fps)
            takes.append(take)

    return takes


def prepare_root_frame(clip, take: Take, spec: dict) -> None:
    index = clip.skeleton.root.index
    rotations_root = clip.poses[:, index]
    constant = rotations_root[0].copy()
    if spec.get('remove_constant_root_rotation') or spec.get('synthetic_standing_height'):
        drift = np.degrees(np.arccos(np.clip(
            (np.trace(rotations_root @ constant.T, axis1=1, axis2=2)-1)/2,
            -1.0, 1.0))).max()
        if drift > 1.0:
            raise ValueError(f'root rotation is not constant (drifts {drift:.1f} deg); '
                             'the declared unobserved-root policy no longer applies')

    if (spec.get('remove_constant_root_rotation')
            and take.source_root == spec.get('mapped_root_name')):
        inverse = constant.T
        clip.poses[:, index] = inverse @ rotations_root
        clip.positions = clip.positions @ inverse.T
        take.root_fix_deg = float(np.degrees(np.arccos(np.clip(
            (np.trace(constant)-1)/2, -1.0, 1.0))))
    if spec.get('synthetic_standing_height'):
        if not np.all(np.abs(clip.positions[:, index]) < 1e-6):
            raise ValueError('expected an absent, zero root translation; '
                             'refusing observed motion or a second height application')
        policy = clip.metadata.tags.get('root_retarget_policy')
        if policy is None:
            height = stand_on_floor(clip)
        else:


            source = clip.source_root
            if source is None or not np.all(np.abs(source) < 1e-6):
                raise ValueError('synthetic root height requires retained absent zero source roots')
            height = rest_floor_offset(clip.skeleton)
            clip.positions[:, :, 1] += height
            clip.metadata.tags['floor_offset'] = height
            policy['offset_metres'][1] += height
            policy['origin'] = 'unobserved-static-standing-height'
            policy['source_floor_y_metres'] = None
            policy['ground_status'] = 'synthetic'
            policy['source_root_availability'] = 'absent'
        take.root_motion = {
            'translation_observed': False,
            'rotation_observed': False,
            'vertical_origin': 'synthetic SJS rest-floor height',
            'height_offset_m': height,
            'horizontal_trajectory': 'unavailable',
            'heading_and_sway': 'unobserved; source root rotation is constant',
        }
        clip.metadata.tags['root_motion'] = take.root_motion.copy()


def build_release(name: str, takes: list[Take], config: dict) -> GroupResult:
    bench = Benchmark()
    target_fps = float(config['target_fps'])
    out_dir = Path(config['output']) / name

    spec = config['releases'][name]
    parser = PARSERS[config['parser']]()
    resampler = FpsResampler(target_fps=target_fps)
    takes = sorted(takes, key=lambda t: [int(x) for x in t.key.split('-')])

    buffer = GroupBuffer(sum(t.frames_out for t in takes), target_fps)
    entries: list[dict] = []
    errors: list[str] = []
    stroke_total = 0

    for take in takes:
        try:
            with bench('parse_bvh', frames=take.frames,
                       bytes=take.bvh.stat().st_size):
                clip = parser.parse(take.bvh)
            if abs(clip.fps - config['integrity']['expected_source_fps']) < 0.5:
                clip.fps = float(config['integrity']['expected_source_fps'])

            prepare_root_frame(clip, take, spec)

            with bench('resample', frames=take.frames_out):
                clip = resampler._apply(clip)
            if clip.num_frames > take.frames_out:
                raise ValueError(f'predicted {take.frames_out} frames, '
                                 f'got {clip.num_frames}')

            with bench('encode_6d', frames=clip.num_frames):
                start, _ = buffer.append(clip)

            with bench('annotations'):
                entry = take_entry(take, clip.num_frames, start, config)
            stroke_total += len(entry['strokes'])
            entries.append(entry)
        except Exception as exc:
            errors.append(f'{take.release} {take.key}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(out_dir, name, errors, config, bench=bench)

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'release': {'id': name, 'label': spec['label'],
                    'motion_precut': spec['motion_precut'],
                    'source_joints': spec['expected_joints']},
        'source_format': 'bvh',
        'alignment': {
            'source': 'clapperboard',
            'note': 'AlignmentTimes.csv. offset_s is added to an AUDIO time to '
                    'get a motion time. Release I motion is pre-cut at the '
                    'clapper, release II is not; the flag is release.motion_precut.',
        },
        'takes': entries,
        'errors': errors,
    })
    return GroupResult(name, buffer.cursor, len(entries), bytes_out, bench,
                       errors, extra={'strokes': stroke_total})


def take_entry(take: Take, frames: int, offset: int, config: dict) -> dict:
    raw = Path(config['roots']['raw'])
    target_fps = float(config['target_fps'])
    spec = config['releases'][take.release]

    strokes: list = []
    stroke_note = None
    ann = config['annotations']['strokes']
    if take.release in ann['releases']:
        name = ann['name'].format(day=int(take.fields.get('day', 0)),
                                  seq=int(take.fields.get('seq', 0)))
        path = raw / spec['dir'] / ann['dir'] / name
        if path.exists():
            spans, time_offset = read_strokes(path)
            if time_offset:
                stroke_note = f'TimeOffset {time_offset} applied'
                spans = [(s + time_offset, e + time_offset, p) for s, e, p in spans]


            strokes, dropped = convert_spans(
                spans, target_fps, frames,
                rounding=config['intervals']['rounding'],
                min_length=int(config['intervals']['min_length']),
                clamp=bool(config['intervals']['clamp']))
            if dropped:
                stroke_note = f'{dropped} strokes outside the motion'
        else:
            stroke_note = f'{name} does not exist'

    words, transcript = read_transcript(config, take, frames)
    return {
        'take': take.key,
        'release': take.release,
        'words': words,
        'transcript': transcript,
        'frame_start': int(offset),
        'frame_end': int(offset + frames),
        'source': {
            'file': take.bvh.name,
            'joints': take.joints,
            'source_root': take.source_root,
            'root_rotation_removed_deg': (round(take.root_fix_deg, 2)
                                          if take.root_fix_deg else None),
            'fps': take.fps,
            'frames': take.frames,
            'duration_s': round(take.frames / take.fps, 3) if take.fps else None,
        },
        **({'root_motion': take.root_motion.copy()} if take.root_motion else {}),
        'clapper': {
            'audio_start_s': take.audio_start,
            'motion_start_s': take.motion_start,
            'offset_s': round(take.offset_s, 4) if take.offset_s is not None else None,
            'motion_precut': spec['motion_precut'],
            'note': take.audio_note,
        },
        'strokes': strokes,
        'strokes_note': stroke_note,
        'modalities': {
            'audio': {
                'path': str(take.audio.relative_to(raw.parent)).replace('\\', '/')
                        if take.audio else None,
                'duration_s': round(take.audio_s, 3) if take.audio_s else None,
            },
        },
    }


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no releases under {out_root}')
        return 1

    summary = trinity_summary(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'summarised {t["releases"]} releases, {t["takes"]} takes, '
          f'{t["frames"]:,} frames, {t["hours"]} h, {t["strokes"]:,} strokes, '
          f'{t["bytes_out"] / 2**20:.1f} MB, {t["errors"]} errors')
    return 0


def trinity_summary(out_root: Path, config: dict,
                    resummarise: bool = False) -> dict:
    offsets: list[float] = []
    without_audio: list[str] = []

    def per_group(name: str, meta: dict) -> dict:
        strokes = 0
        for take in meta['takes']:
            strokes += len(take.get('strokes') or [])
            value = (take.get('clapper') or {}).get('offset_s')
            if value is None:
                without_audio.append(f"{meta['release']['id']}:{take['take']}")
            else:
                offsets.append(float(value))
        return {'label': meta['release'].get('label'), 'strokes': strokes}

    summary = summarise_tree(
        out_root, config, group_key='releases', per_group=per_group,
        expected=declared_groups(config, 'releases'), resummarise=resummarise,
        extras={'source_format': 'bvh', 'genea': config.get('genea')},
    )
    summary['totals']['strokes'] = sum(
        row['strokes'] for row in summary['releases'].values())
    summary['alignment'] = {
        'source': 'clapperboard',
        'offset_s': {
            'min': round(min(offsets), 3) if offsets else None,
            'max': round(max(offsets), 3) if offsets else None,
            'takes_without_audio': sorted(without_audio),
        },
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'trinity.yaml')
    ap.add_argument('--releases', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--force', action='store_true', help='rebuild releases already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)

    only = set(args.releases) if args.releases else None
    partial = only is not None

    if args.resummarise:
        return resummarise(config)

    print(f'config  : {args.config}')
    print(f'output  : {config["output"]}')
    started = time.time()

    print('\nScreening...')
    takes = screen(config, only)
    frames = sum(t.frames_out for t in takes)
    print(f'  {len(takes)} takes over {len({t.release for t in takes})} releases')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.2f} h)')
    for take in takes:
        if take.audio_note:
            print(f'  {take.release} {take.key}: {take.audio_note}')

    for name, spec in config['releases'].items():
        if only is not None and name not in only:
            continue
        got = [t for t in takes if t.release == name]
        if len(got) != spec['expected_takes']:
            print(f'  CONTRACT: {name} expected {spec["expected_takes"]} takes, '
                  f'found {len(got)}')
        allowed = spec['expected_joints']
        allowed = set(allowed if isinstance(allowed, list) else [allowed])
        odd = {t.joints for t in got} - allowed
        if odd:
            print(f'  CONTRACT: {name} expected {sorted(allowed)} joints, '
                  f'also saw {sorted(odd)}')
    print(f'  screening took {time.time() - started:.1f}s')

    by_release: dict[str, list[Take]] = {}
    for take in takes:
        by_release.setdefault(take.release, []).append(take)

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_release.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = trinity_summary(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('Nothing to build — every requested release is already present '
              '(--force to redo).')
        t = summary['totals']
        print(f'  tree: {t["releases"]} releases, {t["takes"]} takes, '
              f'{t["hours"]} hours, {t["bytes_out"] / 2**20:.1f} MB')
        return 0

    print(f'\nBuilding {len(pending)} releases on {args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_release, n, g, config): n
                   for n, g in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  {result.group:>5}  {result.takes:>3} takes  '
                  f'{result.frames:>9,} frames  '
                  f'{result.extra.get("strokes", 0):>6} strokes  '
                  f'{result.bytes_out / 2**20:>7.1f} MB'
                  + (f'  {len(result.errors)} ERRORS' if result.errors else ''))
            for error in result.errors:
                print(f'        {error}')

    out_root.mkdir(parents=True, exist_ok=True)


    account(written=sum(r.takes for r in results),
            errors=sum(len(r.errors) for r in results),
            screened=sum(len(group) for group in pending.values()),
            partial=partial)

    summary = trinity_summary(out_root, config)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    totals = summary['totals']
    print(f'\n  {totals["frames"]:,} frames written in '
          f'{(time.time() - started) / 60:.1f} min')
    print(f'  {totals["releases"]} releases, {totals["takes"]} takes, '
          f'{totals["hours"]} hours, {totals["strokes"]:,} strokes, '
          f'{totals["bytes_out"] / 2**20:.1f} MB')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
