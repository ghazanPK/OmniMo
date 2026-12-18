"""Build audio2photoreal from user-supplied inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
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
    load_config,
    pending_groups,
    read_whisper_words,
    summarise_tree,
)
from omnimo.parsers.datasets import PARSERS


def ensure_rig(person: str, config: dict) -> Path:
    out = Path(config['roots']['rigs']) / f'{person}.npz'
    if out.exists():
        return out

    raise FileNotFoundError("Provide precomputed local rig NPZ files in --rigs.")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Take:
    person:   str
    scene:    str
    path:     Path
    frames:   int = 0
    audio:    dict | None = None
    face:     dict | None = None
    excluded: str | None = None


def _template(config: dict, key: str, field: str, person: str, scene: str) -> Path:
    return Path(config['modalities'][key][field].format(
        raw=config['roots']['raw'], person=person, scene=scene))


def _relative(path: Path, config: dict) -> str:
    return str(path.relative_to(Path(config['roots']['raw']).parent)).replace('\\', '/')


def screen(config: dict, only: set[str] | None) -> list[Take]:
    raw = Path(config['roots']['raw'])
    persons = config["persons"]
    for folder in raw.iterdir():
        if folder.is_dir() and folder.name.isalnum():
            persons.setdefault(folder.name, {"partner": None})
    rules = config['integrity']

    paths = sorted(raw.glob(config['discover']))
    if not paths:
        raise FileNotFoundError(f'no {config["discover"]!r} under {raw}')

    takes: list[Take] = []
    for path in paths:
        person = path.parent.name
        if person not in persons:
            raise ValueError(f'{path}: person {person!r} is not in '
                             f'configs/audio2photoreal.yaml. Known: {sorted(persons)}')
        if only is not None and person not in only:
            continue
        take = Take(person, path.name.removesuffix('_body_pose.npy'), path)
        takes.append(take)

        shape = np.load(path, mmap_mode='r').shape
        if len(shape) != 2 or shape[1] != rules['pose_width']:
            take.excluded = f'body pose is {shape}, expected (T, {rules["pose_width"]})'
            continue
        take.frames = int(shape[0])

        wav = _template(config, 'audio', 'path', person, take.scene)
        if not wav.exists():
            take.excluded = 'no audio file'
            continue
        info = wav_info(wav)
        samples = round(info.duration * info.sample_rate)
        want = take.frames * rules['audio_samples_per_frame']
        if samples != want or info.channels != rules['audio_channels']:
            take.excluded = (f'audio is {samples} samples x {info.channels} ch, '
                             f'expected {want} x {rules["audio_channels"]}')
            continue
        take.audio = {
            'path':        _relative(wav, config),
            'sample_rate': info.sample_rate,
            'channels':    info.channels,
            'channel_0':   config['modalities']['audio']['channel_0'],
            'channel_1':   config['modalities']['audio']['channel_1'],
        }

        face = _template(config, 'face', 'path', person, take.scene)
        missing = _template(config, 'face', 'missing', person, take.scene)
        take.face = {
            'path':           _relative(face, config) if face.exists() else None,
            'missing_frames': (int(np.load(missing, mmap_mode='r').shape[0])
                               if missing.exists() else None),
        }
    return takes


def read_transcript(config: dict, person: str, scene: str, frames: int,
                    fps: float) -> tuple[list, dict]:
    spec = config['modalities']['transcript']
    root = config['roots'].get('transcripts')
    path = Path(str(spec['path']).format(
        transcripts=root, person=person, scene=scene)) if root else None
    return read_whisper_words(config, path, frames, fps, frames / fps)


def build_person(person: str, takes: list[Take], config: dict) -> GroupResult:
    bench = Benchmark()
    fps = float(config['target_fps'])
    out_dir = Path(config['output']) / person
    usable = [t for t in takes if t.excluded is None]
    skipped = [t for t in takes if t.excluded is not None]
    excluded = [{'sequence_id': t.scene, 'reason': t.excluded} for t in skipped]
    errors: list[str] = []

    try:
        rig = ensure_rig(person, config)
    except Exception as exc:
        return failed_group(out_dir, person,
                            [f'{person}: rig: {type(exc).__name__}: {exc}'],
                            config, bench=bench, excluded=excluded)
    parser = PARSERS[config['parser']](rig_path=rig)


    good = usable
    buffer = GroupBuffer(sum(t.frames for t in good), fps)
    entries: list[dict] = []
    for take in good:
        try:
            with bench('parse_momentum', frames=take.frames):
                clip = parser.parse(take.path)
            if clip.num_frames != take.frames:
                raise ValueError(f'screening saw {take.frames} frames, the '
                                 f'parse gave {clip.num_frames}')
            policy = clip.metadata.tags.get('root_retarget_policy')
            if not policy or policy.get('ground_status') != 'unknown':
                raise ValueError('A2P requires preserved source origin with ground UNKNOWN')
            policy['scene_world'] = f'audio2photoreal/{person}/{take.scene}'
            policy['person'] = person
            with bench('encode_6d', frames=clip.num_frames):
                start, end = buffer.append(clip)
            words, transcript = read_transcript(
                config, person, take.scene, take.frames, fps)
            entries.append({
                'sequence_id': take.scene,
                'frame_start': int(start),
                'frame_end':   int(end),
                'source': {'fps': fps, 'frames': take.frames, 'format': 'momentum',
                           'ground': 'unknown; no declared capture-floor calibration'},
                'modalities': {'audio': take.audio, 'face': take.face},
                'words': words,
                'transcript': transcript,
            })
        except Exception as exc:
            errors.append(f'{take.scene}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(out_dir, person, errors, config, bench=bench,
                            excluded=excluded)

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'person':        {'id': person,
                          'partner': config['persons'][person]['partner']},
        'source_format': 'momentum',
        'rig':           {'path': _relative(rig, config), 'sha256': _sha256(rig)},
        'ground': {'state': 'unknown', 'origin': 'preserved dome capture coordinates',
                   'cleaning_owner': 'MotionMix', 'training_status': 'HOLD until grounded'},
        'takes':         entries,
        'excluded':      excluded,
        'errors':        errors,
    })
    return GroupResult(person, buffer.cursor, len(entries), bytes_out, bench,
                       errors, excluded=len(skipped))


def audio2photoreal_summary(out_root: Path, config: dict,
                            resummarise: bool = False) -> dict:
    summary = summarise_tree(
        out_root, config, group_key='persons',
        per_group=lambda name, meta: {
            'partner': meta['person']['partner'],
            'words': sum(len(t.get('words') or []) for t in meta['takes']),
        },
        expected=declared_groups(config, 'persons'),
        resummarise=resummarise,
        extras={
            'source_format': 'momentum', 'group_by': config['group_by'],
            'transcripts': {
                'source': 'asr',
                'model': config['modalities']['transcript'].get('model'),
                'channel': config['modalities']['transcript'].get('channel'),
                'note': 'Audio2Photoreal ships no text; these are derived by '
                        'local transcription from channel 0, this person. '
                        'Channel 1 is the partner and is not ingested.',
            },
        },
    )
    summary['totals']['words'] = sum(
        row['words'] for row in summary['persons'].values())
    return summary


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no persons under {out_root}')
        return 1
    summary = audio2photoreal_summary(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(json.dumps(summary, indent=2),
                                           encoding='utf-8')
    t = summary['totals']
    print(f'summarised {t["persons"]} persons, {t["takes"]} takes, '
          f'{t["hours"]} h, {t["errors"]} errors')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path,
                    default=Path(__file__).parent.parent / 'recipes' / 'audio2photoreal.yaml')
    ap.add_argument('--persons', nargs='*', default=None,
                    help='persons to build; default all four')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, default=None, help='override config output')
    ap.add_argument('--force', action='store_true',
                    help='rebuild persons already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)
    if args.resummarise:
        return resummarise(config)

    only = set(args.persons) if args.persons else None
    partial = only is not None
    print(f'config  : {args.config}')
    print(f'output  : {config["output"]}')
    print(f'persons : {"all" if only is None else ", ".join(sorted(only))}')

    started = time.time()
    takes = screen(config, only)
    usable = [t for t in takes if t.excluded is None]
    frames = sum(t.frames for t in usable)
    print(f'  {len(takes)} scenes, {len(usable)} usable, '
          f'{len(takes) - len(usable)} excluded; {frames:,} frames '
          f'({frames / float(config["target_fps"]) / 3600:.2f} h)')
    if not partial and len(takes) != config['expected']['takes']:
        print(f'  NOTE: {len(takes)} scenes; the config expects '
              f'{config["expected"]["takes"]}')

    by_person: dict[str, list[Take]] = defaultdict(list)
    for take in takes:
        by_person[take.person].append(take)

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_person.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = audio2photoreal_summary(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(json.dumps(summary, indent=2),
                                               encoding='utf-8')
        print('Nothing to build -- every requested person is already present '
              '(--force to redo).')
        return 0

    print(f'\nBuilding {len(pending)} persons on {args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_person, person, group, config): person
                   for person, group in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  {result.group:<8} {result.takes:>3} takes  '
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

    summary = audio2photoreal_summary(out_root, config)
    (out_root / 'dataset.json').write_text(json.dumps(summary, indent=2),
                                           encoding='utf-8')
    t = summary['totals']
    print(f'\n  {t["persons"]}/{config["expected"]["persons"]} persons, '
          f'{t["takes"]} takes, {t["frames"]:,} frames, {t["hours"]} h, '
          f'{t["bytes_out"] / 2**30:.2f} GB, {t["excluded"]} excluded, '
          f'{t["errors"]} errors, in {(time.time() - started) / 60:.1f} min')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
