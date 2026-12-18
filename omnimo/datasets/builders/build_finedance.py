"""Build finedance from user-supplied inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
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
    load_config,
    pending_groups,
    rest_floor_offset,
    stand_on_floor,
    summarise_tree,
)
from omnimo.parsers.datasets.finedance import FineDanceParser


@dataclass
class Take:
    stem:     str
    genre:    str
    family:   str
    name:     str
    shipped:  dict
    path:     Path | None
    frames:   int = 0
    audio:    dict = field(default_factory=dict)
    excluded: str | None = None


def _template(config: dict, key: str, stem: str) -> Path:
    return Path(config['modalities'][key]['path'].format(
        raw=config['roots']['raw'], stem=stem))


def _relative(path: Path, config: dict) -> str | None:
    if not path.exists():
        return None
    parent = Path(config['roots']['raw']).parent
    return str(path.relative_to(parent)).replace('\\', '/')


def publisher_split(stem: str, scheme: dict) -> str:
    for part in ('ignore', 'test', 'val'):
        if stem in (scheme.get(part) or []):
            return part
    return 'train'


def screen(config: dict, only: set[str] | None) -> list[Take]:
    raw = Path(config['roots']['raw'])
    genres = config['genres']
    aliases = config.get('label_aliases') or {}
    rules = config['integrity']
    fps = float(config['target_fps'])

    motion = {p.stem: p for p in sorted(raw.glob(config['discover']))}
    labels = sorted((raw / 'label_json').glob('*.json'))
    if not labels:
        raise FileNotFoundError(f'no label_json/*.json under {raw}')
    unlabelled = sorted(set(motion) - {p.stem for p in labels})
    if unlabelled:
        raise ValueError(f'motion with no label: {unlabelled}. Every take is '
                         f'grouped by its label, so the corpus has changed.')

    takes: list[Take] = []
    for label_path in labels:
        shipped = json.loads(label_path.read_text(encoding='utf-8'))
        family = aliases.get('style1', {}).get(shipped['style1'], shipped['style1'])
        genre = aliases.get('style2', {}).get(shipped['style2'], shipped['style2'])
        if genre not in genres:
            raise ValueError(
                f'{label_path.name}: genre {shipped["style2"]!r} is not in '
                f'configs/finedance.yaml. Known: {sorted(genres)}')
        if genres[genre] != family:
            raise ValueError(
                f'{label_path.name}: {genre} is {genres[genre]} in the config '
                f'but {shipped["style1"]!r} in the label')
        if only is not None and genre not in only:
            continue

        take = Take(label_path.stem, genre, family, shipped['name'], shipped,
                    motion.get(label_path.stem))
        takes.append(take)
        if take.path is None:
            take.excluded = ('label shipped without motion: not in the '
                             'released part of the corpus')
            continue

        array = np.load(take.path, mmap_mode='r')
        if array.ndim != 2 or array.shape[1] != rules['pose_width']:
            take.excluded = (f'array is {array.shape}, expected '
                             f'(T, {rules["pose_width"]})')
            continue
        take.frames = int(array.shape[0])
        if int(shipped['frames']) != take.frames + rules['label_frames_offset']:
            take.excluded = (f'label says {shipped["frames"]} frames against '
                             f'{take.frames} in the motion, where every other '
                             f'take is motion {rules["label_frames_offset"]:+d}')
            continue

        wav = _template(config, 'audio', take.stem)
        if wav.exists():
            info = wav_info(wav)
            drift = take.frames / fps - info.duration
            tol = rules['audio_alignment']
            limit = max(tol['absolute'], tol['relative'] * info.duration)
            take.audio = {
                'path':        _relative(wav, config),
                'sample_rate': info.sample_rate,
                'channels':    info.channels,
                'duration_s':  round(info.duration, 3),
                'drift_s':     round(drift, 3),
                'aligned':     bool(abs(drift) <= limit),
            }
    return takes


def floor_offset(parser, clip) -> float:
    pelvis_rest_height = float(parser.rest_joints(None)[0][1])
    return rest_floor_offset(clip.skeleton) - pelvis_rest_height


def take_entry(take: Take, start: int, end: int, config: dict,
               floor: float | None) -> dict:
    assert take.path is not None
    features = _template(config, 'music_features', take.stem)
    return {
        'sequence_id': take.stem,
        'name':        take.name,
        'genre':       take.genre,
        'family':      take.family,
        'label':       take.shipped,
        'frame_start': int(start),
        'frame_end':   int(end),
        'split': {scheme: publisher_split(take.stem, parts)
                  for scheme, parts in config['splits'].items()} or None,
        'source': {
            'fps':            float(config['target_fps']),
            'frames':         take.frames,
            'format':         'smplh',
            'floor_offset_m': round(floor, 4) if floor is not None else None,
        },
        'modalities': {
            'audio':          take.audio or None,
            'music_features': {'path': _relative(features, config)},
        },
    }


def observation_declaration(config: dict) -> dict:
    profile = config.get('observation_profile')
    if not isinstance(profile, dict) or profile.get('schema') != 1:
        raise ValueError('FineDance requires an explicit schema1 observation_profile')
    return profile


def build_genre(genre: str, takes: list[Take], config: dict) -> GroupResult:
    bench = Benchmark()
    fps = float(config['target_fps'])
    out_dir = Path(config['output']) / genre

    model_path = Path(config['smplx_model'])
    binding = config.get('model_binding')
    if binding:
        with model_path.open('rb') as stream:
            actual_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual_hash != binding['sha256']:
            raise ValueError('FineDance model does not match the declared renderer binding')
    if config['parser'] != 'finedance':
        raise ValueError('FineDance builder requires parser=finedance')
    profile = observation_declaration(config)
    parser = FineDanceParser(model_path=model_path)

    usable = [t for t in takes if t.excluded is None]
    skipped = [t for t in takes if t.excluded is not None]
    excluded = [{'sequence_id': t.stem, 'name': t.name, 'reason': t.excluded}
                for t in skipped]

    buffer = GroupBuffer(sum(t.frames for t in usable), fps)
    entries: list[dict] = []
    errors: list[str] = []
    floor: float | None = None

    for take in usable:
        assert take.path is not None
        try:
            with bench('parse_smplh', frames=take.frames):
                clip = parser.parse(take.path)
            if clip.num_frames != take.frames:
                raise ValueError(f'screening saw {take.frames} frames, the '
                                 f'parse gave {clip.num_frames}')

            if config.get('stand_on_floor') and 'root_retarget_policy' not in clip.metadata.tags:
                if floor is None:
                    floor = floor_offset(parser, clip)
                stand_on_floor(clip, floor)

            with bench('encode_6d', frames=clip.num_frames):
                start, end = buffer.append(clip)
            entry = take_entry(take, start, end, config, floor)
            if config.get('quality_hold'):
                entry['quality_hold'] = config['quality_hold']
            entries.append(entry)

        except Exception as exc:
            errors.append(f'{take.stem}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(out_dir, genre, errors, config, bench=bench,
                            excluded=excluded)

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'genre':         {'name': genre, 'family': config['genres'][genre]},
        'source_format': 'smplh',
        'takes':         entries,
        'excluded':      excluded,
        'errors':        errors,
        'quality_hold':  config.get('quality_hold'),
        'model_binding': binding,
        'observation_profile': profile,
    })
    return GroupResult(genre, buffer.cursor, len(entries), bytes_out, bench,
                       errors, excluded=len(skipped))


def finedance_summary(out_root: Path, config: dict,
                      resummarise: bool = False) -> dict:
    return summarise_tree(
        out_root, config, group_key='genres',
        per_group=lambda name, meta: {'family': meta['genre']['family']},
        expected=declared_groups(config, 'genres'),
        resummarise=resummarise,
        extras={'source_format': 'smplh', 'group_by': config['group_by'],
                'quality_hold': config.get('quality_hold'),
                'model_binding': config.get('model_binding'),
                'observation_profile': observation_declaration(config)},
    )


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no genres under {out_root}')
        return 1
    summary = finedance_summary(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')
    t = summary['totals']
    print(f'summarised {t["genres"]} genres, {t["takes"]} takes, '
          f'{t["frames"]:,} frames, {t["hours"]} h, {t["errors"]} errors')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'finedance.yaml')
    ap.add_argument('--genres', nargs='*', default=None,
                    help='genres to build; default all 16')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, default=None, help='override config output')
    ap.add_argument('--force', action='store_true',
                    help='rebuild genres already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)
    if args.resummarise:
        return resummarise(config)

    model = config.get('smplx_model')
    if not model or not Path(model).is_file():
        print(f'ERROR: SMPL-X model not found: {model}', file=sys.stderr)
        return 2

    only = set(args.genres) if args.genres else None
    partial = only is not None
    print(f'config : {args.config}')
    print(f'output : {config["output"]}')
    print(f'model  : {model}')
    print(f'genres : {"all" if only is None else ", ".join(sorted(only))}')

    started = time.time()
    print('\nScreening...')
    takes = screen(config, only)
    usable = [t for t in takes if t.excluded is None]
    unaligned = [t.stem for t in usable if t.audio and not t.audio['aligned']]
    frames = sum(t.frames for t in usable)
    print(f'  {len(takes)} labels, {len(usable)} takes with motion, '
          f'{len(takes) - len(usable)} excluded')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.2f} h)')
    print(f'  music not aligned with its motion: {unaligned}')

    if not partial:
        expected = config['expected']
        if len(takes) != expected['labels'] or len(usable) != expected['takes']:
            print(f'  NOTE: {len(takes)} labels and {len(usable)} takes; the '
                  f'config expects {expected["labels"]} and {expected["takes"]}')

    by_genre: dict[str, list[Take]] = defaultdict(list)
    for take in takes:
        by_genre[take.genre].append(take)

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_genre.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = finedance_summary(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('Nothing to build -- every requested genre is already present '
              '(--force to redo).')
        return 0

    print(f'\nBuilding {len(pending)} genres on {args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_genre, genre, group, config): genre
                   for genre, group in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  {result.group:<13} {result.takes:>4} takes  '
                  f'{result.frames:>9,} frames  '
                  f'{result.bytes_out / 2**20:>7.1f} MB'
                  + (f'  {len(result.errors)} ERRORS' if result.errors else ''))
            for error in result.errors[:3]:
                print(f'        {error}')

    out_root.mkdir(parents=True, exist_ok=True)
    account(written=sum(r.takes for r in results),
            errors=sum(r.excluded + len(r.errors) for r in results),
            screened=sum(len(group) for group in pending.values()),
            partial=partial)

    summary = finedance_summary(out_root, config)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'\n  {t["genres"]}/{config["expected"]["genres"]} genres, '
          f'{t["takes"]} takes, {t["frames"]:,} frames, {t["hours"]} h, '
          f'{t["bytes_out"] / 2**30:.2f} GB, {t["excluded"]} excluded, '
          f'{t["errors"]} errors, in {(time.time() - started) / 60:.1f} min')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
