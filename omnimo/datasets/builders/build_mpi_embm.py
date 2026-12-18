"""Build mpi_embm from user-supplied inputs."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


from omnimo.datasets.bench import Benchmark
from omnimo.datasets.build import (
    GroupBuffer,
    GroupResult,
    account,
    failed_group,
    load_config,
    pending_groups,
    summarise_tree,
)
from omnimo.parsers.datasets import MPIEmbmParser
from omnimo.pipeline.transforms import FpsResampler, resampled_length


def identity(path: Path, labels: list[str]) -> dict:
    tokens = path.stem.split('_')
    matches = [token for token in tokens if token.lower() in labels]
    if len(matches) != 1 or not tokens[0] or tokens[0] in (".","..") or any(c in tokens[0] for c in (chr(92),":")):
        raise ValueError(f'{path.name}: expected one literal emotion token and an actor')
    return {'sequence_id': path.stem, 'actor': tokens[0],
            'emotion': matches[0].lower(), 'emotion_raw': matches[0]}


def declared_frames(path: Path) -> int:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip().startswith('Frames:'):
                frames = int(line.split(':', 1)[1])
                if frames <= 0:
                    break
                return frames
    raise ValueError(f'{path.name}: missing positive frame declaration')


def build_actor(actor: str, paths: list[Path], config: dict) -> GroupResult:
    bench = Benchmark()
    out = Path(config['output']) / actor


    capacity = sum(resampled_length(declared_frames(path), config['source_fps'],
                                    config['target_fps']) for path in paths)
    buffer = GroupBuffer(capacity, config['target_fps'])
    parser = MPIEmbmParser()
    resampler = FpsResampler(target_fps=config['target_fps'])
    entries, errors = [], []
    for path in sorted(paths):
        try:
            fields = identity(path, config['labels'])
            clip = parser.parse(path)
            source_frames, source_fps = clip.num_frames, clip.fps
            if abs(source_fps - config['source_fps']) > .1:
                raise ValueError(f'unexpected source fps {source_fps}')
            clip.fps = float(config['source_fps'])
            clip = resampler._apply(clip)
            start, end = buffer.append(clip)
            entries.append({**fields, 'frame_start': start, 'frame_end': end,
                            'source': {'file': path.name, 'frames': source_frames,
                                       'fps': source_fps},
                            'has_hands': False, 'has_wrist_rotation': True})
        except Exception as exc:
            errors.append(f'{path.name}: {type(exc).__name__}: {exc}')
    if buffer.is_empty:
        return failed_group(out, actor, errors, config, bench=bench)
    size, _ = buffer.write(out, config=config, bench=bench, meta={
        'actor': {'id': actor}, 'source_format': 'bvh', 'has_hands': False,
        'source_coverage': config['source_coverage'],
        'takes': entries, 'errors': errors, 'excluded': [],
    })
    return GroupResult(actor, buffer.cursor, len(entries), size, bench, errors)


def summary(out: Path, config: dict, resummarise: bool = False) -> dict:
    record = summarise_tree(out, config, group_key='actors',
                            expected=None,
                            extras={'source_coverage': config['source_coverage']},
                            resummarise=resummarise)

    record['partial'] = record['partial'] or not config['source_coverage']['complete']
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'mpi_embm.yaml')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--actors', nargs='+')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    config = load_config(args.config, __file__, args.out, for_build=True)
    groups: dict[str, list[Path]] = defaultdict(list)
    paths = sorted(Path(config['roots']['raw']).glob('*.bvh'))
    if not paths:
        raise ValueError("Expected BVH files under --raw.")
    for path in paths:
        groups[identity(path, config['labels'])['actor']].append(path)
    if args.actors:
        missing = set(args.actors) - groups.keys()
        if missing:
            raise ValueError(f'unknown actors: {sorted(missing)}')
        groups = {key: value for key, value in groups.items() if key in args.actors}
    out = Path(config['output'])
    pending = pending_groups(dict(sorted(groups.items())), out, args.force)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(build_actor, actor, paths, config) for actor, paths in pending.items()]
        results = [job.result() for job in jobs]
    account(written=sum(r.takes for r in results), errors=sum(len(r.errors) for r in results),
            screened=sum(len(paths) for paths in pending.values()), partial=bool(args.actors))
    out.mkdir(parents=True, exist_ok=True)
    record = summary(out, config)
    (out / 'dataset.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record['totals']), 'partial=', record['partial'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
