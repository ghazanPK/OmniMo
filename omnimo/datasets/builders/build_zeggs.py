"""Build zeggs motion groups from local inputs."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from omnimo.datasets.audio import wav_info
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
from omnimo.pipeline.transforms import FpsResampler, resampled_length

# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------

@dataclass
class Take:
    """One file found under `clean/`, before parsing.

    A mirror is a `Take` like any other -- it has a style, an index, a real
    file on disk -- with `excluded` set rather than being dropped from the
    list, so the count of what was *found* never silently disagrees with what
    was *built*.
    """
    stem:           str
    take:           int
    style:          str
    index:          int
    is_mirror:      bool
    bvh:            Path
    joints:         int = 0
    frames:         int = 0
    fps:            float = 0.0
    frames_out:     int = 0
    bvh_bytes:      int = 0
    audio_duration: float = 0.0
    sample_rate:    int = 0
    drift:          float = 0.0
    excluded:       str | None = None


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


def screen(config: dict, only: set[str] | None = None) -> list[Take]:
    """Screen filenames, declared vocabulary and motion headers."""
    raw = Path(config['roots']['raw'])
    pattern = re.compile(config['filename'])
    target_fps = float(config['target_fps'])
    tol = config['integrity']['max_drift']
    styles = config['styles']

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
                f'recipes/zeggs.yaml is stale.'
            )
        style = match['style']
        if style not in styles:
            raise ValueError(
                f'{path.name}: style {style!r} is not in recipes/zeggs.yaml. '
                f'Known: {sorted(styles)}'
            )
        if only is not None and style not in only:
            continue

        joints, frames, fps = bvh_header(path)
        expected = config['integrity']
        if joints != expected['expected_joints'] or abs(fps - expected['expected_source_fps']) > 0.5:
            raise ValueError(f'{path.name}: expected {expected["expected_joints"]} joints at '
                             f'{expected["expected_source_fps"]} fps, got {joints} at {fps:.2f} fps.')
        is_mirror = match['mirror'] is not None
        take = Take(
            stem=stem, take=int(match['take']), style=style,
            index=int(match['index']), is_mirror=is_mirror, bvh=path,
            joints=joints, frames=frames, fps=fps, bvh_bytes=path.stat().st_size,
        )

        if abs(take.fps - config['integrity']['expected_source_fps']) < 0.5:
            take.fps = float(config['integrity']['expected_source_fps'])

        if is_mirror:
            # The base (non-mirror) stem this file duplicates, for the reason
            # string only -- never used to look anything up.
            base = stem[:match.start('mirror')] + stem[match.end('mirror'):]
            take.excluded = (
                f'mirrored augmentation copy of {base!r} -- ZEGGS ships a '
                f'pre-mirrored duplicate of every take; OmniMo mirrors source '
                f'data into the SJS basis itself (SOURCE_BASIS_MIRROR), so a '
                f'pre-mirrored take would retarget reflected, and keeping it '
                f'would double-count the performance'
            )
            takes.append(take)
            continue

        try:
            audio = wav_info(raw / 'clean' / f'{stem}.wav')
        except (OSError, ValueError) as exc:
            take.excluded = f'audio unreadable: {exc}'
            takes.append(take)
            continue
        if audio.is_empty or audio.sample_rate <= 0:
            take.excluded = 'empty or invalid audio'
            takes.append(take)
            continue
        take.sample_rate = audio.sample_rate
        take.audio_duration = audio.duration

        duration = take.frames / take.fps if take.fps else 0.0
        take.drift = abs(duration - audio.duration)
        limit = max(tol['absolute'], tol['relative'] * audio.duration)
        if take.drift > limit:
            take.excluded = (
                f'motion/audio drift {take.drift:.2f}s exceeds '
                f'max({tol["absolute"]}, {tol["relative"]:.0%}) = {limit:.2f}s'
            )
            takes.append(take)
            continue

        take.frames_out = resampled_length(take.frames, take.fps, target_fps)
        takes.append(take)

    return takes


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def build_style(style: str, takes: list[Take], config: dict) -> GroupResult:
    """Parse, resample and concatenate one style's usable takes."""
    bench = Benchmark()
    target_fps = float(config['target_fps'])
    out_dir = Path(config['output']) / style

    parser = PARSERS[config['parser']]()
    resampler = FpsResampler(target_fps=target_fps)

    takes = sorted(takes, key=lambda t: (t.take, t.index))
    usable  = [t for t in takes if t.excluded is None]
    skipped = [t for t in takes if t.excluded is not None]

    buffer = GroupBuffer(sum(t.frames_out for t in usable), target_fps)
    entries: list[dict] = []
    errors: list[str] = []

    for take in usable:
        try:
            with bench('parse_bvh', frames=take.frames, bytes=take.bvh_bytes):
                clip = parser.parse(take.bvh)
            clip.fps = take.fps

            with bench('resample', frames=take.frames_out):
                clip = resampler._apply(clip)

            with bench('encode_6d', frames=clip.num_frames):
                start, end = buffer.append(clip)

            entries.append({
                'take': take.take,
                'index': take.index,
                'frame_start': int(start),
                'frame_end': int(end),
                'source': {
                    'file': take.bvh.name,
                    'joints': take.joints,
                    'fps': take.fps,
                    'frames': take.frames,
                    'duration_s': round(take.frames / take.fps, 3),
                },
                'modalities': {'audio': {'path': f'clean/{take.stem}.wav',
                                         'sample_rate': take.sample_rate}},
                'audio': {
                    'file': f'{take.stem}.wav',
                    'duration_s': round(take.audio_duration, 3),
                    'drift_s': round(take.drift, 3),
                },
            })
        except Exception as exc:                     # noqa: BLE001
            errors.append(f'{take.stem}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(
            out_dir, style, errors, config, bench=bench,
            excluded=[
                {'sequence_id': t.stem, 'reason': t.excluded}
                for t in skipped
            ])

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'style': {'name': style, 'id': config['styles'][style]['id']},
        'source_format': 'bvh',
        'audio': {'present': True, 'container': 'wav'},
        'takes': entries,
        'excluded': [
            {'sequence_id': t.stem, 'reason': t.excluded}
            for t in skipped
        ],
        'errors': errors,
    })
    return GroupResult(style, buffer.cursor, len(entries), bytes_out, bench,
                       errors, excluded=len(skipped))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def zeggs_summary(out_root: Path, config: dict,
                  resummarise: bool = False) -> dict:
    """The tree as ZEGGS describes it -- see `omnimo.datasets.build`."""
    return summarise_tree(
        out_root, config, group_key='styles',
        per_group=lambda name, meta: {'style_id': meta['style']['id']},
        expected=declared_groups(config, 'styles'),
        resummarise=resummarise,
        extras={
            'source_format': 'bvh',
            'group_by': config['group_by'],
            'audio_base': 'raw',
            'audio': {'present': True, 'container': 'wav'},
        },
    )


def resummarise(config: dict) -> int:
    """Rewrite dataset.json by reading the output tree back."""
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no styles under {out_root}')
        return 1

    summary = zeggs_summary(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'summarised {t["styles"]} styles, {t["takes"]} takes, '
          f'{t["frames"]:,} frames, {t["hours"]:.2f} h, '
          f'{t["bytes_out"] / 2**20:.1f} MB, {t["excluded"]} excluded')
    print(f'wrote {out_root / "dataset.json"}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--styles', nargs='*', default=None,
                    help='subset of style labels to build; omit for all 19')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', type=Path, default=None, help='override config output')
    ap.add_argument('--force', action='store_true', help='rebuild styles already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)

    if args.resummarise:
        return resummarise(config)

    only = set(args.styles) if args.styles else None
    partial = only is not None

    print(f'config: {args.config}')
    print(f'output: {config["output"]}')
    started = time.time()

    print('\nScreening...')
    takes = screen(config, only)
    by_style: dict[str, list[Take]] = defaultdict(list)
    for take in takes:
        by_style[take.style].append(take)

    usable  = [t for t in takes if t.excluded is None]
    mirrors = [t for t in takes if t.is_mirror]
    other_excluded = [t for t in takes if t.excluded is not None and not t.is_mirror]
    frames = sum(t.frames_out for t in usable)

    print(f'  {len(takes)} files over {len(by_style)} styles: '
          f'{len(usable)} usable, {len(mirrors)} mirrors excluded'
          + (f', {len(other_excluded)} other exclusions' if other_excluded else ''))
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.2f} h)')
    for take in other_excluded:
        print(f'    excluded {take.stem}: {take.excluded}')

    if not by_style or (only and only - set(by_style)):
        raise ValueError('No matches for one or more requested styles. Check names and --raw.')
    if not partial:
        if len(by_style) != config['expected']['styles']:
            print(f'  CONTRACT: expected {config["expected"]["styles"]} styles, '
                  f'found {len(by_style)}')
        if len(usable) != config['expected']['takes']:
            print(f'  CONTRACT: expected {config["expected"]["takes"]} usable takes, '
                  f'found {len(usable)}')
        if len(mirrors) != config['expected']['mirror_takes']:
            print(f'  CONTRACT: expected {config["expected"]["mirror_takes"]} mirror '
                  f'takes, found {len(mirrors)}')
    print(f'  screening took {time.time() - started:.1f}s')

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_style.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = zeggs_summary(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('Nothing to build — every requested style is already present '
              '(--force to redo).')
        t = summary['totals']
        print(f'  tree: {t["styles"]} styles, {t["takes"]} takes, '
              f'{t["hours"]:.2f} h, {t["bytes_out"] / 2**20:.1f} MB')
        return 0

    print(f'\nBuilding {len(pending)} styles on {args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_style, name, group, config): name
                   for name, group in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  {result.group:<14} {result.takes:>2} takes  '
                  f'{result.frames:>8,} frames  {result.bytes_out / 2**20:>6.1f} MB'
                  + (f'  {len(result.errors)} ERRORS' if result.errors else ''))
            for error in result.errors:
                print(f'        {error}')

    out_root.mkdir(parents=True, exist_ok=True)

    # `screened` is the usable (non-mirror) candidate pool restricted to the
    # styles actually submitted this run: every one of those must end up
    # written or erred, nothing vanishing without a reason. Skipped styles'
    # takes are not a gap this invariant should have to explain, any more than
    # the mirrors -- checked separately, above, against `expected.mirror_takes`.
    account(written=sum(r.takes for r in results),
            errors=sum(len(r.errors) for r in results),
            screened=sum(1 for t in usable if t.style in pending),
            partial=partial)

    summary = zeggs_summary(out_root, config)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    totals = summary['totals']
    print(f'\n  {totals["frames"]:,} frames written in '
          f'{(time.time() - started) / 60:.1f} min')
    print(f'  {totals["styles"]} styles, {totals["takes"]} takes, '
          f'{totals["hours"]:.2f} h, {totals["bytes_out"] / 2**20:.1f} MB, '
          f'{totals["excluded"]} excluded')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
