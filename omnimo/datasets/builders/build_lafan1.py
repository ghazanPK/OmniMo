"""Build lafan1 motion groups from local inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from omnimo.datasets.bench import Benchmark
from omnimo.datasets.build import (
    GroupBuffer,
    GroupResult,
    account,
    declared_groups,
    failed_group,
    load_config,
    pending_groups,
    summarise_tree,
)
from omnimo.parsers.datasets import PARSERS
from .bvh_observation import observation_header_sha


def observation_profile() -> dict:
    """Body channels verified on each input; fingers are absent placeholders."""
    captured = {'state': 'observed', 'origin': 'captured'}
    absent = {'state': 'absent', 'origin': 'none'}
    families = {name: dict(captured) for name in (
        'root_translation', 'root_rotation', 'trunk', 'neck_head', 'arms', 'legs')}
    families.update({name: dict(absent) for name in ('fingers_left', 'fingers_right')})
    return {'schema': 1, 'families': families, 'joints_override': {}}

# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------

@dataclass
class Take:
    """One BVH file, before parsing. Nothing here is ever excluded — a file
    that fails to parse becomes an entry in `errors`, not in a skip list,
    because LAFAN1 has no known-bad records and no soft-exclusion rule at all.
    """
    stem:       str
    theme:      str
    take_num:   int
    subject:    int
    bvh:        Path
    joints:     int = 0
    frames:     int = 0
    fps:        float = 0.0
    frames_out: int = 0
    bvh_bytes:  int = 0


def bvh_header(path: Path) -> tuple[int, int, float]:
    """(joint count, frame count, fps) from the HIERARCHY/MOTION headers alone."""
    joints, frames, frame_time = 0, 0, 0.0
    with open(path, encoding='utf-8', errors='replace') as handle:
        for line in handle:
            text = line.strip()
            if text.startswith(('ROOT', 'JOINT')):
                joints += 1
            elif text.startswith('Frames:'):
                frames = int(text.split(':')[1])
            elif text.startswith('Frame Time:'):
                frame_time = float(text.split(':')[1])
                break
    if not (frames > 0 and frames <= path.stat().st_size and frame_time > 0):
        raise ValueError(f'{path.name}: invalid BVH header. Check frame count, rate and LFS content.')
    return joints, frames, 1.0 / frame_time


def screen(config: dict, only: set[int] | None = None) -> list[Take]:
    """Screen filenames, declared vocabulary and motion headers."""
    raw = Path(config['roots']['raw'])
    pattern = re.compile(config['filename'])
    themes = config['themes']
    subjects = set(config['subjects'])
    target_fps = float(config['target_fps'])

    paths = sorted(raw.glob(config['discover']))
    if not paths:
        raise FileNotFoundError(f'No files matching {config["discover"]!r} under {raw}')

    takes: list[Take] = []
    for path in paths:
        stem = path.stem
        match = pattern.fullmatch(stem)
        if not match:
            raise ValueError(
                f'{stem!r} does not match the configured filename pattern '
                f'{config["filename"]!r}. Either the corpus changed or '
                f'recipes/lafan1.yaml is stale.'
            )
        theme = match['theme']
        subject = int(match['subject'])
        if theme not in themes:
            raise ValueError(
                f'{path.name}: theme {theme!r} is not in recipes/lafan1.yaml. '
                f'Known: {sorted(themes)}'
            )
        if subject not in subjects:
            raise ValueError(
                f'{path.name}: subject {subject} is not in recipes/lafan1.yaml. '
                f'Known: {sorted(subjects)}'
            )
        if only is not None and subject not in only:
            continue

        joints, frames, fps = bvh_header(path)
        expected = config['integrity']
        if joints != expected['expected_joints'] or abs(fps - expected['expected_source_fps']) > 0.5:
            raise ValueError(f'{path.name}: expected {expected["expected_joints"]} joints at '
                             f'{expected["expected_source_fps"]} fps, got {joints} at {fps:.2f} fps.')

        takes.append(Take(
            stem=stem, theme=theme, take_num=int(match['take']), subject=subject,
            bvh=path, joints=joints, frames=frames, fps=target_fps,
            frames_out=frames, bvh_bytes=path.stat().st_size,
        ))

    return takes


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def build_subject(subject: int, takes: list[Take], config: dict) -> GroupResult:
    """Parse and concatenate one subject's takes. No resampling: the source
    is already at target_fps, so there is nothing for FpsResampler to do."""
    bench = Benchmark()
    out_dir = Path(config['output']) / str(subject)

    parser_class = PARSERS[config['parser']]
    parser = parser_class()
    takes = sorted(takes, key=lambda t: (t.theme, t.take_num))

    buffer = GroupBuffer(sum(t.frames_out for t in takes), config['target_fps'])
    entries: list[dict] = []
    errors: list[str] = []

    source_headers = {}
    for take in takes:
        try:
            header_sha = observation_header_sha(take.bvh, parser.SJS_MAPPING)
            with bench('parse_bvh', frames=take.frames, bytes=take.bvh_bytes):
                clip = parser.parse(take.bvh)
            if abs(clip.fps - take.fps) > 0.5:
                clip.fps = take.fps

            with bench('encode_6d', frames=clip.num_frames):
                start, end = buffer.append(clip)

            entries.append({
                'sequence_id':  'file:' + take.bvh.name,
                'theme':        take.theme,
                'theme_id':     config['themes'][take.theme]['id'],
                'take':         take.take_num,
                'frame_start':  int(start),
                'frame_end':    int(end),
                'source': {
                    'file':      take.bvh.name,
                    'joints':    take.joints,
                    'fps':       take.fps,
                    'frames':    take.frames,
                    'duration_s': round(take.frames / take.fps, 3),
                },
            })
            source_headers[take.bvh.name] = header_sha
        except Exception as exc:                     # noqa: BLE001
            errors.append(f'{take.stem}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(out_dir, str(subject), errors, config, bench=bench)

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'subject': {'id': subject},
        'source_format': 'bvh',
        'observation_profile': {
            **observation_profile(),
            'derived': {'method': 'per-take-BVH-channel-schema-v1',
                        'source_headers_sha256': hashlib.sha256(
                            json.dumps(source_headers, sort_keys=True).encode()).hexdigest(),
                        'takes': len(source_headers)},
        },
        'anatomical_frame_policy': {
            'method': 'declared-hinge-foot-axes-v1',
            'source_basis': 'mirrored bone-local',
            'hinge_axes': parser.ANATOMICAL_HINGE_AXES,
            'foot_axes': parser.ANATOMICAL_FOOT_AXES,
            'outgoing_directions': 'preserved',
            'source_temporal_rotations': 'preserved',
        },
        'audio': None,
        'audio_note': 'LAFAN1 has no audio; there is no reference clock',
        'takes': entries,
        'excluded': [],
        'errors': errors,
    })
    return GroupResult(str(subject), buffer.cursor, len(entries), bytes_out, bench, errors)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def lafan1_summary(out_root: Path, config: dict,
                   resummarise: bool = False) -> dict:
    """The tree as LAFAN1 describes it -- see `omnimo.datasets.build`."""
    return summarise_tree(
        out_root, config, group_key='subjects',
        per_group=lambda name, meta: {'subject_id': meta['subject']['id']},
        expected=declared_groups(config, 'subjects'),
        resummarise=resummarise,
        extras={
            'source_format': 'bvh',
            'observation_profile': observation_profile(),
            'group_by': config['group_by'],
            'audio': None,
            'audio_note': 'LAFAN1 has no audio; there is no reference clock',
        },
    )


def resummarise(config: dict) -> int:
    """Rewrite dataset.json by reading the output tree back."""
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no subjects under {out_root}')
        return 1

    summary = lafan1_summary(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'summarised {t["subjects"]} subjects, {t["takes"]} takes, '
          f'{t["frames"]:,} frames, {t["hours"]:.2f} h, '
          f'{t["bytes_out"] / 2**20:.1f} MB, {t["excluded"]} excluded')
    print(f'wrote {out_root / "dataset.json"}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--subjects', nargs='*', type=int, default=None,
                    help='subset of subject numbers to build; omit for all 5')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', type=Path, default=None, help='override config output')
    ap.add_argument('--force', action='store_true', help='rebuild subjects already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)

    if args.resummarise:
        return resummarise(config)

    only = set(args.subjects) if args.subjects else None
    partial = only is not None

    print(f'config: {args.config}')
    print(f'output: {config["output"]}')
    started = time.time()

    print('\nScreening...')
    takes = screen(config, only)
    by_subject: dict[int, list[Take]] = defaultdict(list)
    for take in takes:
        by_subject[take.subject].append(take)

    frames = sum(t.frames_out for t in takes)
    print(f'  {len(takes)} files over {len(by_subject)} subjects, '
          f'{len({t.theme for t in takes})} themes')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.2f} h)')

    if not by_subject or (only and only - set(by_subject)):
        raise ValueError('No matches for one or more requested subjects. Check names and --raw.')
    if not partial:
        if len(by_subject) != config['expected']['subjects']:
            print(f'  CONTRACT: expected {config["expected"]["subjects"]} subjects, '
                  f'found {len(by_subject)}')
        if len(takes) != config['expected']['takes']:
            print(f'  CONTRACT: expected {config["expected"]["takes"]} takes, '
                  f'found {len(takes)}')
    print(f'  screening took {time.time() - started:.1f}s')

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_subject.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = lafan1_summary(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('Nothing to build — every requested subject is already present '
              '(--force to redo).')
        t = summary['totals']
        print(f'  tree: {t["subjects"]} subjects, {t["takes"]} takes, '
              f'{t["hours"]:.2f} h, {t["bytes_out"] / 2**20:.1f} MB')
        return 0

    print(f'\nBuilding {len(pending)} subjects on {args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_subject, subject, group, config): subject
                   for subject, group in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  subject {result.group:<3} {result.takes:>2} takes  '
                  f'{result.frames:>8,} frames  {result.bytes_out / 2**20:>6.1f} MB'
                  + (f'  {len(result.errors)} ERRORS' if result.errors else ''))
            for error in result.errors:
                print(f'        {error}')

    out_root.mkdir(parents=True, exist_ok=True)

    # Skipped subjects were screened but not submitted this run, so they must
    # not count against what this run's own accounting closes over.
    account(written=sum(r.takes for r in results),
            errors=sum(len(r.errors) for r in results),
            screened=sum(len(group) for group in pending.values()),
            partial=partial)

    summary = lafan1_summary(out_root, config)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    totals = summary['totals']
    print(f'\n  {totals["frames"]:,} frames written in '
          f'{(time.time() - started) / 60:.1f} min')
    print(f'  {totals["subjects"]} subjects, {totals["takes"]} takes, '
          f'{totals["hours"]:.2f} h, {totals["bytes_out"] / 2**20:.1f} MB, '
          f'{totals["excluded"]} excluded')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
