"""Build amass from user-supplied inputs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    load_config,
    pending_groups,
    summarise_tree,
)
from omnimo.parsers.datasets import PARSERS
from omnimo.pipeline.transforms import FpsResampler, resampled_length

POSE_WIDTH = 165


@dataclass
class Take:
    group:      str
    path:       Path
    relative:   str


    subject:    str
    frames_in:  int = 0
    fps:        float = 30.0
    frames_out: int = 0
    npz_bytes:  int = 0
    excluded:   str | None = None


def _relative_id(path: Path, group_root: Path, split_prefix: str | None) -> str:
    rel = str(path.relative_to(group_root)).replace('\\', '/')
    if rel.endswith('_stageii.npz'):
        rel = rel[: -len('_stageii.npz')]
    elif rel.endswith('.npz'):
        rel = rel[: -len('.npz')]
    return f'{split_prefix}/{rel}' if split_prefix else rel


def discover_records(config: dict) -> list[Take]:
    raw = Path(config['roots']['raw'])
    if not raw.is_dir():
        raise FileNotFoundError(f'{raw}: raw root does not exist')

    groups = set(config['groups'])
    moyo_dirs = set(config['moyo_split_dirs'])
    non_group = set(config.get('non_group_entries') or [])
    pattern = config['discover_pattern']

    takes: list[Take] = []
    for entry in sorted(raw.iterdir()):
        name = entry.name
        if name in non_group or name.startswith('.extracted_'):
            continue
        if not entry.is_dir():
            raise ValueError(
                f'{entry}: not a directory, and not in configs/amass.yaml '
                f'non_group_entries. Known non-group entries: '
                f'{sorted(non_group)}'
            )

        if name in moyo_dirs:
            for path in sorted(entry.rglob(pattern)):
                takes.append(Take(
                    group='MOYO', path=path,
                    relative=_relative_id(path, entry, split_prefix=name),
                    subject=path.parent.name,
                ))
        elif name in groups:
            for path in sorted(entry.rglob(pattern)):
                takes.append(Take(
                    group=name, path=path,
                    relative=_relative_id(path, entry, split_prefix=None),
                    subject=path.parent.name,
                ))
        else:
            raise ValueError(
                f'{entry}: not a declared group, not a MOYO split directory, '
                f'and not a known non-group entry. Known groups: '
                f'{sorted(groups)}. Known MOYO split dirs: {sorted(moyo_dirs)}.'
            )

    return takes


def _npz_header(path: Path) -> tuple[int, float] | None:
    try:
        with np.load(path, allow_pickle=False) as take:
            shape = take['poses'].shape
            rate = float(take['mocap_frame_rate']) \
                if 'mocap_frame_rate' in take else None
    except Exception:
        return None
    if len(shape) != 2 or shape[1] != POSE_WIDTH or not shape[0] or rate is None or not np.isfinite(rate):
        return None
    return int(shape[0]), rate


def screen(config: dict, only: set[str] | None) -> list[Take]:
    takes = discover_records(config)
    if only is not None:
        takes = [t for t in takes if t.group in only]
    if not takes:
        raise FileNotFoundError(
            f'No {config["discover_pattern"]!r} files found under '
            f'{config["roots"]["raw"]} for the requested groups'
        )

    target_fps = float(config['target_fps'])
    lo = float(config['integrity']['min_source_fps'])
    hi = float(config['integrity']['max_source_fps'])

    for take in takes:
        take.npz_bytes = take.path.stat().st_size
        header = _npz_header(take.path)
        if header is None:
            take.excluded = (
                f'unreadable, or poses is not (T, {POSE_WIDTH}) for 55 '
                f'axis-angle joints, or mocap_frame_rate is missing'
            )
            continue
        take.frames_in, take.fps = header
        if not (lo <= take.fps <= hi):
            take.excluded = (
                f'mocap_frame_rate {take.fps} outside the sane range '
                f'[{lo}, {hi}] -- configs/amass.yaml integrity block'
            )
            continue
        take.frames_out = resampled_length(take.frames_in, take.fps, target_fps)

    return takes


def build_group(group: str, takes: list[Take], config: dict) -> GroupResult:
    bench = Benchmark()
    target_fps = float(config['target_fps'])
    out_dir = Path(config['output']) / group

    parser = PARSERS[config['parser']](
        model_path=config['smplx_model'])
    resampler = FpsResampler(target_fps=target_fps)

    usable = [t for t in takes if t.excluded is None]
    skipped = [t for t in takes if t.excluded is not None]

    buffer = GroupBuffer(sum(t.frames_out for t in usable), target_fps)
    entries: list[dict] = []
    errors: list[str] = []
    fps_seen: set[float] = set()

    for take in usable:
        try:
            with bench('parse_smplx', frames=take.frames_in, bytes=take.npz_bytes):
                clip = parser.parse(take.path)

            if clip.num_frames != take.frames_in:
                raise ValueError(
                    f'screening saw {take.frames_in} frames, the parse gave '
                    f'{clip.num_frames}'
                )


            fps_seen.add(round(take.fps, 3))

            with bench('resample', frames=take.frames_out):
                clip = resampler._apply(clip)
            if clip.num_frames != take.frames_out:
                raise ValueError(
                    f'resampled_length predicted {take.frames_out} frames, '
                    f'FpsResampler produced {clip.num_frames}'
                )

            with bench('encode_6d', frames=clip.num_frames):
                start, end = buffer.append(clip)

            entries.append({
                'sequence_id': take.relative,
                'subject': take.subject,
                'frame_start': int(start),
                'frame_end': int(end),
                'frames': int(end - start),
                'source': {
                    'fps': take.fps, 'frames': take.frames_in,
                    'format': 'smplx',
                },
            })

        except Exception as exc:
            errors.append(f'{take.relative}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(
            out_dir, group, errors, config, bench=bench,
            excluded=[{'sequence_id': t.relative, 'reason': t.excluded}
                      for t in skipped])

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'constituent_dataset': group,
        'source_format': 'smplx',
        'source_fps_seen': sorted(fps_seen),
        'takes': entries,
        'excluded': [{'sequence_id': t.relative, 'reason': t.excluded}
                     for t in skipped],
        'errors': errors,
    })
    return GroupResult(group, buffer.cursor, len(entries), bytes_out, bench,
                       errors, excluded=len(skipped))


def amass_summary(out_root: Path, config: dict, resummarise: bool = False) -> dict:
    return summarise_tree(
        out_root, config, group_key='constituent_datasets',
        per_group=lambda name, meta: {
            'subjects': len({t['subject'] for t in meta.get('takes') or []}),
            'source_fps_seen': meta.get('source_fps_seen') or [],
        },
        expected=declared_groups(config, 'constituent_datasets'),
        resummarise=resummarise,
        extras={'source_format': 'smplx', 'group_by': config['group_by']},
    )


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no groups under {out_root}')
        return 1

    summary = amass_summary(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'summarised {t["constituent_datasets"]} constituent datasets, '
          f'{t["takes"]} takes, {t["frames"]:,} frames, {t["hours"]} h, '
          f'{t["bytes_out"] / 2**30:.2f} GB, {t["errors"]} errors')
    print(f'wrote {out_root / "dataset.json"}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'amass.yaml')
    ap.add_argument('--datasets', nargs='*', default=None,
                    help='constituent dataset names to build; default all ~23')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', type=Path, default=None, help='override config output')
    ap.add_argument('--force', action='store_true',
                    help='rebuild datasets already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)

    if args.resummarise:
        return resummarise(config)

    model = config.get('smplx_model')
    if not model or not Path(model).is_file():
        print(f'ERROR: SMPL-X model not found: {model}\n'
              f'  Joint positions are a function of `betas` and are not in '
              f'the take files, so the model is required. Set smplx_model '
              f'in the config or OMNIMO_SMPLX_MODEL in the environment.',
              file=sys.stderr)
        return 2

    only = set(args.datasets) if args.datasets else None
    partial = only is not None

    print(f'config  : {args.config}')
    print(f'output  : {config["output"]}')
    print(f'model   : {model}')
    print(f'datasets: {"all" if only is None else ", ".join(sorted(only))}')

    started = time.time()
    print('\nScreening...')
    takes = screen(config, only)
    usable = [t for t in takes if t.excluded is None]
    frames = sum(t.frames_out for t in usable)
    print(f'  {len(takes)} takes, {len(usable)} usable, '
          f'{len(takes) - len(usable)} excluded')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.1f} h after resampling)')
    print(f'  screening took {time.time() - started:.1f}s')

    by_group: dict[str, list[Take]] = defaultdict(list)
    for take in takes:
        by_group[take.group].append(take)

    if not partial:
        expected_datasets = config['expected']['constituent_datasets']
        if len(by_group) != expected_datasets:
            print(f'  NOTE: discovered {len(by_group)} constituent datasets, '
                  f'config expects {expected_datasets}')
        expected_takes = config['expected']['takes']
        if len(takes) != expected_takes:
            print(f'  NOTE: discovered {len(takes)} takes, config expects '
                  f'{expected_takes}')

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_group.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = amass_summary(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('Nothing to build — every requested dataset is already present '
              '(--force to redo).')
        t = summary['totals']
        print(f'  tree: {t["constituent_datasets"]}/'
              f'{config["expected"]["constituent_datasets"]} datasets, '
              f'{t["takes"]} takes, {t["hours"]} hours, '
              f'{t["bytes_out"] / 2**30:.2f} GB')
        return 0

    print(f'\nBuilding {len(pending)} constituent dataset(s) on {args.workers} '
          f'workers: {", ".join(sorted(pending))}')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_group, name, group, config): name
                  for name, group in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  {result.group:<20} {result.takes:>5} takes  '
                  f'{result.frames:>10,} frames  '
                  f'{result.bytes_out / 2**20:>8.1f} MB'
                  + (f'  {len(result.errors)} ERRORS' if result.errors else ''))
            for error in result.errors[:3]:
                print(f'        {error}')

    out_root.mkdir(parents=True, exist_ok=True)
    account(written=sum(r.takes for r in results),
            errors=sum(r.excluded + len(r.errors) for r in results),
            screened=sum(len(group) for group in pending.values()),
            partial=partial)

    summary = amass_summary(out_root, config)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    totals = summary['totals']
    elapsed = time.time() - started
    print(f'\n  {totals["frames"]:,} frames written in {elapsed / 60:.1f} min')
    print(f'  {totals["constituent_datasets"]}/'
          f'{config["expected"]["constituent_datasets"]} constituent datasets, '
          f'{totals["takes"]} takes, {totals["hours"]} hours, '
          f'{totals["bytes_out"] / 2**30:.2f} GB on disk')
    if totals['errors']:
        print(f'  {totals["errors"]} takes failed; see meta.json errors')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
