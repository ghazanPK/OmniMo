"""Build 100style from user-supplied inputs."""

from __future__ import annotations

import argparse
import csv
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
from omnimo.pipeline.transforms import FpsResampler, resampled_length


_CUT_SUFFIXES = ('BR', 'BW', 'FR', 'FW', 'ID', 'SR', 'SW', 'TR1', 'TR2', 'TR3')


def read_frame_cuts(path: Path) -> dict[tuple[str, str], tuple[int, int]]:
    cuts: dict[tuple[str, str], tuple[int, int]] = {}
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[0] != 'STYLE_NAME':
            raise ValueError(f'{path}: unexpected header {header[:1]}, corpus may have changed')
        for row in reader:
            style = row[0]
            for i, suffix in enumerate(_CUT_SUFFIXES):
                start_s, stop_s = row[1 + 2 * i], row[2 + 2 * i]
                if start_s != 'N/A' and stop_s != 'N/A':
                    cuts[(style, suffix)] = (int(start_s), int(stop_s))
    return cuts


@dataclass
class Take:
    stem:       str
    style:      str
    suffix:     str
    bvh:        Path
    joints:     int = 0
    frames_raw: int = 0
    fps:        float = 0.0
    cut_start:  int = 0
    cut_stop:   int = 0
    frames_out: int = 0
    bvh_bytes:  int = 0


def bvh_header(path: Path) -> tuple[int, int, float]:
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
    return joints, frames, (1.0 / frame_time if frame_time else 0.0)


def screen(config: dict, only: set[str] | None) -> list[Take]:
    raw = Path(config['roots']['raw'])
    pattern = re.compile(config['filename'])
    styles = config['styles']
    suffixes = config['suffixes']
    target_fps = float(config['target_fps'])
    cuts = read_frame_cuts(raw / config['cuts_file'])

    paths = sorted(p for p in raw.glob(config["discover"]) if "__MACOSX" not in p.parts
                   and not p.name.startswith("._"))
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
                f'configs/100style.yaml is stale.'
            )
        style, suffix = match['style'], match['suffix']
        if style not in styles:
            raise ValueError(
                f'{path.name}: style {style!r} is not in configs/100style.yaml. '
                f'Known: {sorted(styles)}'
            )
        if suffix not in suffixes:
            raise ValueError(
                f'{path.name}: suffix {suffix!r} is not in configs/100style.yaml. '
                f'Known: {sorted(suffixes)}'
            )
        if only is not None and style not in only:
            continue

        joints, frames, fps = bvh_header(path)
        if joints != config["integrity"]["expected_joints"]:
            raise ValueError("Expected 23 joints in the raw 100STYLE hierarchy.")
        if abs(fps - config['integrity']['expected_source_fps']) > 0.5:
            raise ValueError(
                f'{path.name}: declares {fps:.2f} fps, expected '
                f'{config["integrity"]["expected_source_fps"]:.0f}. 100STYLE is '
                f'native 60 fps on every file at this release; a different '
                f'rate means the corpus changed.'
            )
        fps = float(config['integrity']['expected_source_fps'])

        cut = cuts.get((style, suffix))
        if cut is None:
            raise ValueError(
                f'{path.name}: no Frame_Cuts.csv entry for ({style!r}, {suffix!r}). '
                f'Either the corpus changed or configs/100style.yaml points at a '
                f'different release.'
            )
        start, stop = cut
        if not (0 <= start < stop <= frames):
            raise ValueError(
                f'{path.name}: Frame_Cuts.csv gives [{start}, {stop}) against '
                f'{frames} raw frames — out of range. Either the corpus changed '
                f'or this file is corrupt.'
            )

        takes.append(Take(
            stem=stem, style=style, suffix=suffix, bvh=path,
            joints=joints, frames_raw=frames, fps=fps,
            cut_start=start, cut_stop=stop,
            frames_out=resampled_length(stop - start, fps, target_fps),
            bvh_bytes=path.stat().st_size,
        ))

    return takes


_SUFFIX_ORDER = {s: i for i, s in enumerate(_CUT_SUFFIXES)}


def build_style(style: str, takes: list[Take], config: dict) -> GroupResult:
    bench = Benchmark()
    target_fps = float(config['target_fps'])
    out_dir = Path(config['output']) / style

    parser = PARSERS[config['parser']]()
    resampler = FpsResampler(target_fps=target_fps)

    takes = sorted(takes, key=lambda t: _SUFFIX_ORDER[t.suffix])
    buffer = GroupBuffer(sum(t.frames_out for t in takes), target_fps)
    entries: list[dict] = []
    errors: list[str] = []

    for take in takes:
        try:
            with bench('parse_bvh', frames=take.frames_raw, bytes=take.bvh_bytes):
                clip = parser.parse(take.bvh)
            if abs(clip.fps - take.fps) > 0.5:
                clip.fps = take.fps


            with bench('cut', frames=take.cut_stop - take.cut_start):
                clip = clip[take.cut_start:take.cut_stop]

            with bench('resample', frames=take.frames_out):
                clip = resampler._apply(clip)

            with bench('encode_6d', frames=clip.num_frames):
                start, end = buffer.append(clip)

            entries.append({


                'sequence_id':  take.suffix,
                'suffix':       take.suffix,
                'suffix_name':  config['suffixes'][take.suffix]['name'],
                'frame_start':  int(start),
                'frame_end':    int(end),
                'source': {
                    'file':        take.bvh.name,
                    'joints':      take.joints,
                    'fps':         take.fps,
                    'frames':      take.frames_raw,
                    'cut_start':   take.cut_start,
                    'cut_stop':    take.cut_stop,
                    'duration_s':  round((take.cut_stop - take.cut_start) / take.fps, 3),
                },
            })
        except Exception as exc:
            errors.append(f'{take.stem}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(out_dir, style, errors, config, bench=bench)

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'style': {'name': style, 'id': config['styles'][style]['id']},
        'source_format': 'bvh',
        'audio': None,
        'audio_note': '100STYLE has no audio; there is no reference clock',
        'takes': entries,
        'excluded': [],
        'errors': errors,
    })
    return GroupResult(style, buffer.cursor, len(entries), bytes_out, bench, errors)


def style100_summary(out_root: Path, config: dict,
                     resummarise: bool = False) -> dict:
    return summarise_tree(
        out_root, config, group_key='styles',
        per_group=lambda name, meta: {'style_id': meta['style']['id']},
        expected=declared_groups(config, 'styles'),
        resummarise=resummarise,
        extras={
            'source_format': 'bvh',
            'group_by': config['group_by'],
            'audio': None,
            'audio_note': '100STYLE has no audio; there is no reference clock',
        },
    )


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no styles under {out_root}')
        return 1

    summary = style100_summary(out_root, config, resummarise=True)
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
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / '100style.yaml')
    ap.add_argument('--styles', nargs='*', default=None,
                    help='subset of style labels to build; omit for all 100')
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

    frames = sum(t.frames_out for t in takes)
    print(f'  {len(takes)} files over {len(by_style)} styles')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.2f} h)')

    odd = {t.joints for t in takes} - {config['integrity']['expected_joints']}
    if odd:
        print(f'  CONTRACT: expected {config["integrity"]["expected_joints"]} '
              f'joints, also saw {sorted(odd)}')
    if not partial:
        if len(by_style) != config['expected']['styles']:
            print(f'  CONTRACT: expected {config["expected"]["styles"]} styles, '
                  f'found {len(by_style)}')
        if len(takes) != config['expected']['takes']:
            print(f'  CONTRACT: expected {config["expected"]["takes"]} takes, '
                  f'found {len(takes)}')
    print(f'  screening took {time.time() - started:.1f}s')

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_style.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = style100_summary(out_root, config, resummarise=True)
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
            print(f'  {result.group:<20} {result.takes:>2} takes  '
                  f'{result.frames:>8,} frames  {result.bytes_out / 2**20:>6.1f} MB'
                  + (f'  {len(result.errors)} ERRORS' if result.errors else ''))
            for error in result.errors:
                print(f'        {error}')

    out_root.mkdir(parents=True, exist_ok=True)


    account(written=sum(r.takes for r in results),
            errors=sum(len(r.errors) for r in results),
            screened=sum(len(group) for group in pending.values()),
            partial=partial)

    summary = style100_summary(out_root, config)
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
