"""Build cmu from user-supplied inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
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
from omnimo.parsers.asfamc_parser import read_asf
from omnimo.parsers.datasets import CMUParser, PARSERS
from omnimo.parsers.datasets.cmu import UnknownCMURate
from omnimo.pipeline.transforms import FpsResampler, resampled_length


@dataclass
class Take:
    stem:       str
    subject:    str
    take_num:   int
    amc:        Path
    frames:     int = 0
    fps:        float = 0.0
    frames_out: int = 0
    amc_bytes:  int = 0
    excluded:   str | None = None
    timing:     dict = field(default_factory=dict)


def amc_frame_count(path: Path) -> int:
    count = 0
    with open(path, encoding='utf-8', errors='replace') as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.isdigit():
                count += 1
    return count


def screen(config: dict, only: set[str] | None) -> list[Take]:
    raw = Path(config['roots']['raw'])
    pattern = re.compile(config['filename'])
    subjects = {p.name for p in raw.iterdir() if p.is_dir() and re.fullmatch(r'[0-9]+',p.name)}
    target_fps = float(config['target_fps'])
    expected_bones = int(config['integrity']['expected_bones'])

    paths = sorted(raw.glob(config['discover']))
    if not paths:
        raise FileNotFoundError(f'No files matching {config["discover"]!r} under {raw}')

    checked_asf: set[str] = set()
    takes: list[Take] = []
    parser = PARSERS[config['parser']](rate_table=config['rate_table'])
    if not isinstance(parser, CMUParser):
        raise ValueError('Expected a CMU parser with per-take timing.')

    for path in paths:
        stem = path.stem
        match = pattern.match(stem)
        if not match:
            raise ValueError(
                f'{stem!r} does not match the configured filename pattern '
                f'{config["filename"]!r}. Either the corpus changed or '
                f'configs/cmu.yaml is stale.'
            )
        subject = match['subject']
        if subject not in subjects:
            raise ValueError(
                f'{path.name}: subject {subject!r} is not in configs/cmu.yaml. '
                f'Known: {sorted(subjects)}'
            )
        if only is not None and subject not in only:
            continue

        if subject not in checked_asf:
            asf_path = path.parent / f'{subject}.asf'
            if not asf_path.exists():
                raise FileNotFoundError(
                    f'{path.name}: expected a skeleton at {asf_path}, matching '
                    f'the subject-directory-is-the-rig layout every subject '
                    f'here uses. See CMUParser.resolve_skeleton_path.'
                )
            bones = len(read_asf(asf_path).bones)
            if bones != expected_bones:
                raise ValueError(
                    f'{asf_path.name}: declares {bones} bones, expected '
                    f'{expected_bones}. A different rig needs the mapping in '
                    f'omnimo/parsers/datasets/cmu.py re-checked, not silently built.'
                )
            checked_asf.add(subject)

        frames = amc_frame_count(path)
        try:
            timing = parser.source_timing(path)
            if frames != timing['frames']:
                raise UnknownCMURate(
                    f'timing evidence has {timing["frames"]} frames, AMC has {frames}')
            fps, excluded = float(timing['fps']), None
        except UnknownCMURate as error:
            fps, excluded, timing = 0.0, str(error), {}
        takes.append(Take(
            stem=stem, subject=subject, take_num=int(match['take']), amc=path,
            frames=frames, fps=fps, excluded=excluded, timing=timing,
            frames_out=resampled_length(frames, fps, target_fps) if excluded is None else 0,
            amc_bytes=path.stat().st_size,
        ))

    return takes


def observation_profile() -> dict:
    captured = {'state': 'observed', 'origin': 'captured'}
    absent = {'state': 'absent', 'origin': 'none'}
    return {'schema': 1, 'families': {
        **{name: dict(captured) for name in
           ('root_translation', 'root_rotation', 'trunk', 'neck_head', 'arms', 'legs')},
        'fingers_left': dict(absent), 'fingers_right': dict(absent)}, 'joints_override': {}}


def build_subject(subject: str, takes: list[Take], config: dict) -> GroupResult:
    bench = Benchmark()
    target_fps = float(config['target_fps'])
    out_dir = Path(config['output']) / subject

    parser = PARSERS[config['parser']](rate_table=config['rate_table'])
    if not isinstance(parser, CMUParser):
        raise ValueError('Expected a CMU parser with per-take timing.')
    resampler = FpsResampler(target_fps=target_fps)
    takes = sorted(takes, key=lambda t: t.take_num)
    excluded = [{'file': t.amc.name, 'frames': t.frames, 'reason': t.excluded}
                for t in takes if t.excluded is not None]
    takes = [t for t in takes if t.excluded is None]

    buffer = GroupBuffer(sum(t.frames_out for t in takes), target_fps)
    entries: list[dict] = []
    errors: list[str] = []

    for take in takes:
        try:
            with bench('parse_amc', frames=take.frames, bytes=take.amc_bytes):
                clip = parser.parse(take.amc)
                if clip.fps != take.fps or clip.num_frames != take.frames:
                    raise ValueError(
                        'Parser clock/frame count differs from screened source evidence')

            with bench('resample', frames=take.frames_out):
                clip = resampler._apply(clip)

            if clip.num_frames > take.frames_out:
                raise ValueError(
                    f'predicted at most {take.frames_out} frames after '
                    f'resampling but got {clip.num_frames}'
                )

            with bench('encode_6d', frames=clip.num_frames):
                start, end = buffer.append(clip)

            entries.append({
                'take':         take.take_num,
                'frame_start':  int(start),
                'frame_end':    int(end),
                'source': {
                    'file':      take.amc.name,
                    'fps':       take.fps,
                    'frames':    take.frames,
                    'duration_s': round(take.frames / take.fps, 3),
                    'timing': take.timing,
                },
            })
        except Exception as exc:
            errors.append(f'{take.stem}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(out_dir, subject, errors, config, excluded=excluded, bench=bench)

    frame_meta = {}
    if parser.align_rest_pose and parser.DECLARED_ARM_FRAMES:
        axes = parser._declared_arm_axes(parser._asf_for(takes[0].amc))
        frame_meta['anatomical_frame_policy'] = {
            'method': 'per-ASF-single-rx-radius-v1',
            'source_basis': 'mirrored bone-local axial vector',
            'hinge_axes': axes,
            'foot_axes': {},
            'source_temporal_rotations': 'preserved',
        }
    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'subject': {'id': subject},
        'source_format': 'asfamc',
        'audio': None,
        'observation_profile': observation_profile(),
        'audio_note': 'CMU has no audio; source clock is independently audited from C3D headers',
        'takes': entries,
        'excluded': excluded,
        'errors': errors,
        **frame_meta,
    })
    return GroupResult(subject, buffer.cursor, len(entries), bytes_out, bench, errors,
                       excluded=len(excluded))


def cmu_summary(out_root: Path, config: dict, resummarise: bool = False) -> dict:
    summary = summarise_tree(
        out_root, config, group_key='subjects',
        per_group=lambda name, meta: {'subject_id': meta['subject']['id']},
        expected=declared_groups(config, 'subjects'),
        resummarise=resummarise,
        extras={
            'source_format': 'asfamc',
            'group_by': config['group_by'],
            'audio': None,
            'observation_profile': observation_profile(),
            'known_issues': config.get('known_issues', []),
            'audio_note': 'CMU has no audio; source clock is audited from original C3D headers',
        },
    )
    coverage = config.get('source_coverage', {'complete': True})
    summary['source_coverage'] = coverage
    summary['source_timing_manifest_sha256'] = hashlib.sha256(
        Path(config['rate_table']).read_bytes()).hexdigest()
    summary['partial'] = bool(summary['partial'] or coverage.get('complete') is False)
    return summary


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no subjects under {out_root}')
        return 1

    summary = cmu_summary(out_root, config, resummarise=True)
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
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'cmu.yaml')
    ap.add_argument('--subjects', nargs='*', type=str, default=None,
                    help='subset of subject ids to build; omit for all 112')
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
    by_subject: dict[str, list[Take]] = defaultdict(list)
    for take in takes:
        by_subject[take.subject].append(take)

    frames = sum(t.frames_out for t in takes)
    print(f'  {len(takes)} files over {len(by_subject)} subjects')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.2f} h)')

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
        summary = cmu_summary(out_root, config, resummarise=True)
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
            print(f'  subject {result.group:<4} {result.takes:>3} takes  '
                  f'{result.frames:>9,} frames  {result.bytes_out / 2**20:>7.1f} MB'
                  + (f'  {len(result.errors)} ERRORS' if result.errors else ''))
            for error in result.errors:
                print(f'        {error}')

    out_root.mkdir(parents=True, exist_ok=True)


    account(written=sum(r.takes for r in results),
            errors=sum(len(r.errors) + r.excluded for r in results),
            screened=sum(len(group) for group in pending.values()),
            partial=partial)

    summary = cmu_summary(out_root, config)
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
