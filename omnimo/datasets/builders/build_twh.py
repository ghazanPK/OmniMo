"""Build twh from user-supplied inputs."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
import stat
import zipfile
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
    read_whisper_words,
    summarise_tree,
)
from omnimo.parsers.datasets import PARSERS
from omnimo.pipeline.transforms import FpsResampler, resampled_length


def observation_profile(has_fingers: bool = True) -> dict:
    if type(has_fingers) is not bool:
        raise ValueError('TWH requires an explicit has_fingers boolean')
    captured = {'state': 'observed', 'origin': 'captured'}
    absent = {'state': 'absent', 'origin': 'none'}
    families = {name: dict(captured) for name in
                ('root_translation', 'root_rotation', 'trunk', 'neck_head', 'arms')}
    families['legs'] = {'state': 'unknown', 'origin': 'none'}
    families.update({name: dict(captured if has_fingers else absent)
                     for name in ('fingers_left', 'fingers_right')})
    overrides = {side + joint: dict(captured) for side in ('Left', 'Right')
                 for joint in ('UpperLeg', 'LowerLeg', 'Foot')}
    overrides.update({side + 'Toes': dict(absent) for side in ('Left', 'Right')})
    return {'schema': 1, 'families': families, 'joints_override': overrides,
            'note': 'Finger availability follows the source hasFingers/noFingers member flag; '
                    'wrist orientation remains captured; absent fingers/toes are rest fills.'}


@dataclass
class Record:
    session:     str
    take:        int
    participant: str
    ptype:       str
    has_fingers: bool
    zip_path:    Path
    member:      str
    scale:       str = 'scale_local'
    joints:      int = 0
    frames:      int = 0
    fps:         float = 90.0
    frames_out:  int = 0
    truncated_by: int = 0
    partner:     str | None = None
    excluded:    str | None = None


def checked_members(archive):
    names = set()
    for member in archive.infolist():
        if not member.filename.lower().endswith(".bvh"):
            continue
        name = member.filename
        mode = stat.S_IFMT(member.external_attr >> 16)
        if (Path(name).name != name or chr(92) in name or ":" in name
                or name.casefold() in names or mode not in (0, stat.S_IFREG)
                or not 0 < member.file_size <= 2**30 or member.flag_bits & 1):
            raise ValueError("Use unique, regular BVH files at the ZIP root, each under 1 GiB.")
        names.add(name.casefold())
        yield name


def bvh_header_from_zip(archive: zipfile.ZipFile, member: str) -> tuple[int, int, float]:
    joints, frames, frame_time = 0, 0, 0.0
    with archive.open(member) as handle:
        for raw in handle:
            text = raw.decode('utf-8', 'replace').strip()
            if text.startswith(('ROOT', 'JOINT')):
                joints += 1
            elif text.startswith('Frames:'):
                frames = int(text.split(':')[1])
            elif text.startswith('Frame Time:'):
                frame_time = float(text.split(':')[1])
                break
    return joints, frames, (1.0 / frame_time if frame_time else 0.0)


def screen(config: dict, only: set[str] | None) -> list[Record]:
    raw = Path(config['roots']['raw'])
    pattern = re.compile(config['member'])
    target_fps = float(config['target_fps'])
    missing = set(config['known']['missing_shallow'])

    records: list[Record] = []
    by_take: dict[tuple[str, int], list[Record]] = defaultdict(list)

    for zip_path in sorted(raw.glob(config['discover'])):
        session = zip_path.parent.name
        try:
            with zipfile.ZipFile(zip_path) as archive:
                members = list(checked_members(archive))
                if not members:
                    raise ValueError("Expected BVH motion inside each take ZIP.")
                for member in sorted(members):
                    match = pattern.search(Path(member).stem)
                    if not match:
                        raise ValueError(f'{zip_path.name}/{member}: does not '
                                         f'match {config["member"]!r}')
                    fields = match.groupdict()
                    record = Record(
                        session=session, take=int(fields['take']),
                        participant=f"{fields['ptype']}{fields['pid']}",
                        ptype=fields['ptype'],
                        has_fingers=fields['fingers'] == 'hasFingers',
                        scale=fields['scale'],
                        zip_path=zip_path, member=member)
                    record.joints, record.frames, record.fps = \
                        bvh_header_from_zip(archive, member)
                    record.frames_out = resampled_length(
                        record.frames, record.fps, target_fps)
                    records.append(record)
                    by_take[(session, record.take)].append(record)
        except zipfile.BadZipFile:
            raise ValueError("Repair the unreadable take ZIP before building.") from None


    for (session, take), group in by_take.items():
        key = f'{session}/take{take}'
        if len(group) == 2:
            group[0].partner, group[1].partner = \
                group[1].participant, group[0].participant
        elif len(group) == 1 and key in missing:
            group[0].partner = None


    if only is not None:
        records = [r for r in records if r.participant in only]
    return records


def read_transcript(config: dict, record: Record, frames: int,
                    audio_seconds: float) -> tuple[list, dict]:
    spec = config['modalities']['transcript']
    root = config['roots'].get('transcripts')
    path = Path(str(spec['path']).format(
        transcripts=root, session=record.session, take=record.take,
        participant=record.participant)) if root else None
    return read_whisper_words(config, path, frames,
                              float(config['target_fps']), audio_seconds)


def read_conversations(config: dict) -> dict[str, dict[str, str]]:
    path = Path(str(config['modalities']['conversations']['path'])
                .format(raw=config['roots']['raw']))
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def build_participant(name: str, records: list[Record], config: dict,
                      conversations: dict) -> GroupResult:
    bench = Benchmark()
    target_fps = float(config['target_fps'])
    out_dir = Path(config['output']) / name
    scratch = Path(config['scratch'])
    scratch.mkdir(parents=True, exist_ok=True)

    parser = PARSERS[config['parser']]()

    setattr(parser, "ON_FRAME_MISMATCH", config['integrity'].get('on_frame_mismatch', 'raise'))
    min_frames = int(config['integrity'].get('min_frames_out', 0))
    resampler = FpsResampler(target_fps=target_fps)
    records = sorted(records, key=lambda r: (r.session, r.take))

    buffer = GroupBuffer(sum(r.frames_out for r in records), target_fps)
    entries: list[dict] = []
    errors: list[str] = []
    skipped: list[Record] = []
    no_fingers = 0

    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        tmp_dir = Path(tmp)
        for record in records:
            extracted = None
            try:
                with bench('extract', bytes=record.zip_path.stat().st_size):
                    with zipfile.ZipFile(record.zip_path) as archive:
                        info = archive.getinfo(record.member)
                        if (Path(info.filename).name != info.filename or chr(92) in info.filename
                                or ":" in info.filename or info.file_size > 2**30
                                or not info.filename.lower().endswith(".bvh")):
                            raise ValueError("Expected a single BVH member under 1 GiB")
                        archive.extract(info, tmp_dir)
                    extracted = tmp_dir / record.member

                with bench('parse_bvh', frames=record.frames,
                           bytes=extracted.stat().st_size):
                    clip = parser.parse(extracted)
                policy = clip.metadata.tags.get('root_retarget_policy')
                if policy is not None:
                    policy['scene_world'] = f'twh/session{record.session}/take{record.take}'
                    policy['person'] = name
                if abs(clip.fps - config['integrity']['expected_source_fps']) < 0.5:
                    clip.fps = float(config['integrity']['expected_source_fps'])


                if clip.num_frames != record.frames:
                    record.truncated_by = record.frames - clip.num_frames
                    record.frames = clip.num_frames
                    record.frames_out = resampled_length(
                        clip.num_frames, clip.fps, target_fps)

                with bench('resample', frames=record.frames_out):
                    clip = resampler._apply(clip)
                if clip.num_frames > record.frames_out:
                    raise ValueError(f'predicted {record.frames_out} frames, '
                                     f'got {clip.num_frames}')

                if clip.num_frames < min_frames:
                    record.excluded = (
                        f'only {clip.num_frames} frames after truncation '
                        f'({record.truncated_by} lost to a short MOTION block); '
                        f'below the {min_frames}-frame floor')
                    skipped.append(record)
                    continue

                with bench('encode_6d', frames=clip.num_frames):
                    start, end = buffer.append(clip)

                if not record.has_fingers:
                    no_fingers += 1
                is_conv = str(record.take) in (
                    conversations.get(record.session) or {}) or \
                    f'take{record.take}' in (conversations.get(record.session) or {})

                motion_seconds = clip.num_frames / target_fps
                words, transcript = read_transcript(
                    config, record, clip.num_frames, motion_seconds)

                entries.append({
                    'session': record.session,
                    'take': record.take,
                    'participant': record.participant,
                    'participant_type': record.ptype,
                    'partner': record.partner,
                    'has_fingers': record.has_fingers,
                    'observation_profile': observation_profile(record.has_fingers),
                    'scale': record.scale,
                    'truncated_by': record.truncated_by or None,
                    'conversation': bool(is_conv),
                    'frame_start': int(start),
                    'frame_end': int(end),
                    'source': {
                        'zip': str(record.zip_path.relative_to(
                            Path(config['roots']['raw']))).replace('\\', '/'),
                        'member': record.member,
                        'joints': record.joints,
                        'fps': record.fps,
                        'frames': record.frames,
                        'duration_s': round(record.frames / record.fps, 3),
                    },
                    'words': words,
                    'transcript': transcript,
                    'modalities': {
                        'audio': {
                            'path': _audio_path(config, record),
                            'note': config['modalities']['audio']['note'],
                        },
                    },
                })
            except Exception as exc:
                errors.append(f'{record.session}/take{record.take} '
                              f'{record.participant}: {type(exc).__name__}: {exc}')
            finally:
                if extracted is not None and extracted.exists():
                    extracted.unlink()

    if buffer.is_empty:
        return failed_group(
            out_dir, name, errors, config, bench=bench,
            excluded=[{'session': r.session, 'take': r.take,
                       'reason': r.excluded} for r in skipped])

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'participant': {
            'id': name,
            'type': records[0].ptype,
            'sessions': sorted({r.session for r in records}),
        },
        'source_format': 'bvh',
        'geometry': config['geometry'],
        'anatomical_frame_policy': {
            'method': 'declared-hinge-foot-axes-v1',
            'source_basis': 'mirrored bone-local',
            'hinge_axes': parser.ANATOMICAL_HINGE_AXES,
            'foot_axes': parser.ANATOMICAL_FOOT_AXES,
            'source_temporal_rotations': 'preserved',
        },
        'palm_frame_policy': {
            'method': 'declared-palm-landmarks-v1',
            'hands': sorted(parser.PALM_FRAME_HANDS),
            'source_temporal_rotations': 'preserved',
        },
        'fingers_note': 'has_fingers is a data property, not a defect. Where false, '
                        'dense finger joints use rest fills; wrist orientation remains captured.',
        'takes': entries,
        'excluded': [{'session': r.session, 'take': r.take,
                      'reason': r.excluded} for r in skipped],
        'errors': errors,
    })
    return GroupResult(name, buffer.cursor, len(entries), bytes_out, bench,
                       errors, excluded=len(skipped),
                       extra={'no_fingers': no_fingers})


def _audio_path(config: dict, record: Record) -> str | None:
    path = Path(str(config['modalities']['audio']['path']).format(
        raw=config['roots']['raw'], session=record.session, take=record.take))
    if not path.exists():
        return None
    return str(path.relative_to(Path(config['roots']['raw']))).replace('\\', '/')


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no participants under {out_root}')
        return 1

    summary = twh_summary(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'summarised {t["participants"]} participants, {t["takes"]} records, '
          f'{t["frames"]:,} frames, {t["hours"]} h, '
          f'{t["bytes_out"] / 2**30:.2f} GB, {t["excluded"]} excluded, '
          f'{t["errors"]} errors')
    print(f'wrote {out_root / "dataset.json"}')
    return 0


def twh_summary(out_root: Path, config: dict,
                resummarise: bool = False) -> dict:
    summary = summarise_tree(
        out_root, config, group_key='participants',
        per_group=lambda name, meta: {
            'type': meta['participant'].get('type'),
            'no_fingers': sum(1 for t in meta['takes'] if not t.get('has_fingers')),
        },
        expected=declared_groups(config, 'participants'),
        resummarise=resummarise,
        extras={
            'source_format': 'bvh',
            'group_by': config['group_by'],
            'geometry': config['geometry'],
            'observation_profile': observation_profile(),
            'transcripts': {
                'source': 'asr',
                'model': config['modalities']['transcript'].get('model'),
                'note': 'TWH ships no text; these are derived by '
                        'local transcription for '
                        'records that have audio',
            },
        },
    )
    summary['totals']['no_fingers'] = sum(
        row['no_fingers'] for row in summary['participants'].values())
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'twh.yaml')
    ap.add_argument('--participants', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--force', action='store_true',
                    help='rebuild participants already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)

    only = set(args.participants) if args.participants else None
    partial = only is not None

    if args.resummarise:
        return resummarise(config)

    print(f'config: {args.config}')
    print(f'output: {config["output"]}')
    started = time.time()

    print('\nScreening 516 zips...')
    records = screen(config, only)
    by_participant: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_participant[record.participant].append(record)
    frames = sum(r.frames_out for r in records)
    print(f'  {len(records)} records over {len(by_participant)} participants, '
          f'{len({r.session for r in records})} sessions')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.2f} h)')

    with_fingers = sum(1 for r in records if r.has_fingers)
    print(f'  fingers: {with_fingers} hasFingers, '
          f'{len(records) - with_fingers} noFingers')
    noscale = [r for r in records if r.scale != 'scale_local']
    if not partial and len(noscale) != config['known']['noscale_expected']:
        print(f'  CONTRACT: expected {config["known"]["noscale_expected"]} '
              f'noscale_local record, found {len(noscale)}')
    for r in noscale:
        print(f'  unscaled source: {r.session}/take{r.take} {r.participant}')
    solo = [r for r in records if r.partner is None]
    print(f'  {len(solo)} records with no partner')

    odd = {r.joints for r in records} - {config['integrity']['expected_joints']}
    if odd:
        print(f'  CONTRACT: expected {config["integrity"]["expected_joints"]} '
              f'joints, also saw {sorted(odd)}')
    if not partial:
        expected = config['expected']
        if len(records) != expected['records']:
            print(f'  CONTRACT: expected {expected["records"]} records, '
                  f'found {len(records)}')
        if len(by_participant) != expected['participants']:
            print(f'  CONTRACT: expected {expected["participants"]} '
                  f'participants, found {len(by_participant)}')
        if with_fingers != config['known']['has_fingers_expected']:
            print(f'  CONTRACT: expected '
                  f'{config["known"]["has_fingers_expected"]} hasFingers, '
                  f'found {with_fingers}')
    print(f'  screening took {time.time() - started:.1f}s')

    conversations = read_conversations(config)
    print(f'  conversations.json covers {len(conversations)} sessions')

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_participant.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = twh_summary(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('Nothing to build — every requested participant is already '
              'present (--force to redo).')
        t = summary['totals']
        print(f'  tree: {t["participants"]} participants, {t["takes"]} records, '
              f'{t["hours"]} hours, {t["bytes_out"] / 2**30:.2f} GB')
        return 0

    print(f'\nBuilding {len(pending)} participants on '
          f'{args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_participant, n, g, config, conversations): n
                   for n, g in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  {result.group:>11}  {result.takes:>3} takes  '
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

    summary = twh_summary(out_root, config)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    totals = summary['totals']
    print(f'\n  {totals["frames"]:,} frames written in '
          f'{(time.time() - started) / 60:.1f} min')
    print(f'  {totals["participants"]} participants, {totals["takes"]} records, '
          f'{totals["hours"]} hours, {totals["bytes_out"] / 2**30:.2f} GB, '
          f'{totals["no_fingers"]} without fingers')
    if totals['errors']:
        print(f'  {totals["errors"]} records failed')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
