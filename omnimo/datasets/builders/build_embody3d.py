"""Build embody3d from user-supplied inputs."""

from __future__ import annotations

import argparse
import json
import re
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
    read_whisper_words,
    summarise_tree,
)
from omnimo.parsers.datasets import PARSERS


CHUNK_FRAMES = 300

_NON_PARTICIPANT_DIRS = frozenset(
    {'videos', 'audio_raw', 'text_annotations_holistic'}
)


_STRUCTURED_ANNOTATION_FIELDS = (
    'describe_person_posture_multiple_select',
    'describe_person_mood_multiple_select',
    'is_active_or_passive_person',
    'is_person_touching_objects',
    'is_person_touching_people',
    'describe_person_rhythm_of_motion',
    'describe_touched_object',
    'describe_touched_person',
    'job_id',
)


@dataclass
class Capture:
    name: str
    section: str
    session: str
    named_participants: tuple[str, ...]
    project: str
    prompt: str
    short_name: str


    source_start: int
    source_end: int
    frames: int

    path: Path


@dataclass
class Record:
    capture: Capture
    pid: str
    partners: tuple[str, ...]

    person_dir: Path


def parse_capture_name(section: str, path: Path, config: dict) -> Capture:
    pid_re = re.compile(config['participant_id_pattern'])
    tag = config['tag']
    projects = set(config['projects'])

    fields = path.name.split('--')
    if len(fields) < 7 or fields[0] != 'c':
        raise ValueError(
            f"{path.name}: does not start 'c--<date>--<time>--...' as the "
            f"capture grammar in configs/embody3d.yaml requires"
        )
    date, clock = fields[1], fields[2]
    rest = fields[3:]

    i = 0
    pids: list[str] = []
    while i < len(rest) and pid_re.match(rest[i]):
        pids.append(rest[i])
        i += 1
    if not pids:
        raise ValueError(
            f'{path.name}: no participant id matching '
            f'{config["participant_id_pattern"]!r} after the time field'
        )

    found_tag = rest[i] if i < len(rest) else None
    if found_tag != tag:
        raise ValueError(
            f'{path.name}: expected tag {tag!r} after the participant ids '
            f'{pids}, found {found_tag!r}'
        )
    i += 1

    project = rest[i] if i < len(rest) else None
    if project is None or project not in projects:
        raise ValueError(
            f'{path.name}: project {project!r} not in configs/embody3d.yaml. '
            f'Known: {sorted(projects)}'
        )
    i += 1

    remainder = rest[i:]
    if len(remainder) < 2:
        raise ValueError(
            f'{path.name}: nothing left for a prompt and a frame range after '
            f'the ids, tag and project'
        )
    range_field = remainder[-1]
    prompt = '--'.join(remainder[:-1])

    match = re.fullmatch(r'(\d+)-(\d+)', range_field)
    if not match:
        raise ValueError(
            f'{path.name}: last field {range_field!r} is not "<start>-<end>"'
        )
    start, end = int(match.group(1)), int(match.group(2))
    if end < start:
        raise ValueError(f'{path.name}: range end {end} precedes start {start}')

    return Capture(
        name=path.name, section=section, session=f'{date}--{clock}',
        named_participants=tuple(pids), project=project, prompt=prompt,
        short_name=f'{prompt}--{range_field}',
        source_start=start, source_end=end,
        frames=(end - start + 1) if config.get('source_range_inclusive', True)
               else (end - start),
        path=path,
    )


def discover_sections(config: dict) -> list[Path]:
    raw = Path(config['roots']['raw'])
    if not raw.is_dir():
        raise FileNotFoundError(f'{raw}: raw root does not exist')
    known = set(config['sections'])
    found = []
    for entry in sorted(raw.iterdir()):
        if not entry.is_dir() or entry.name == '_zips':
            continue
        if entry.name not in known:
            raise ValueError(
                f'{entry}: not a section configs/embody3d.yaml declares. '
                f'Known: {sorted(known)}.'
            )
        found.append(entry)
    return found


def discover_records(config: dict) -> list[Record]:
    pid_re = re.compile(config['participant_id_pattern'])
    records: list[Record] = []

    for section_dir in discover_sections(config):
        section = section_dir.name
        for cap_dir in sorted(section_dir.iterdir()):
            if not cap_dir.is_dir() or not cap_dir.name.startswith('c--'):
                continue
            capture = parse_capture_name(section, cap_dir, config)

            present: list[str] = []
            for entry in sorted(cap_dir.iterdir()):
                if not entry.is_dir() or entry.name in _NON_PARTICIPANT_DIRS:
                    continue
                if not pid_re.match(entry.name):
                    raise ValueError(
                        f'{cap_dir}: {entry.name!r} is neither a known shared '
                        f'directory {sorted(_NON_PARTICIPANT_DIRS)} nor a '
                        f'participant id matching '
                        f'{config["participant_id_pattern"]!r}'
                    )
                present.append(entry.name)

            for pid in present:
                records.append(Record(
                    capture=capture, pid=pid,
                    partners=tuple(p for p in present if p != pid),
                    person_dir=cap_dir / pid,
                ))

    return records


def _spans(mask: np.ndarray) -> list[tuple[int, int]]:
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _read_masks(
    person_dir: Path, capture: Capture,
) -> tuple[np.ndarray, list[tuple[int, int]], dict[str, int]]:
    stem = capture.name
    global_orient = np.load(person_dir / 'smplx_mesh_global_orient' / f'{stem}.npy')
    transl = np.load(person_dir / 'smplx_mesh_transl' / f'{stem}.npy')

    if global_orient.shape[0] != capture.frames:
        raise ValueError(
            f'capture name declares {capture.frames} frames (inclusive range '
            f'{capture.source_start}-{capture.source_end}), '
            f'smplx_mesh_global_orient has {global_orient.shape[0]}'
        )

    missing_path = person_dir / 'missing' / f'{stem}.npy'
    missing_bad = (np.load(missing_path)[:, 0] == 0 if missing_path.exists()
                  else np.zeros(capture.frames, dtype=bool))

    degenerate = np.all(global_orient == 0, axis=1) & np.all(transl == 0, axis=1)
    counts = {
        'degenerate_zero': int(degenerate.sum()),
        'missing': int((missing_bad & ~degenerate).sum()),
    }
    return global_orient, _spans(degenerate | missing_bad), counts


def _read_chunk_annotations(
    path: Path, capture: Capture, config: dict,
) -> tuple[list[dict], int, set[str]]:
    data = json.loads(path.read_text(encoding='utf-8'))
    known = (set(config['annotation_fields']['always'])
             | set(config['annotation_fields']['conditional']))
    structured = set(_STRUCTURED_ANNOTATION_FIELDS)

    entries = []
    dropped = 0
    unknown_fields: set[str] = set()
    for key, chunk in data.items():
        absolute = int(key)
        if not (capture.source_start <= absolute <= capture.source_end):
            dropped += 1
            continue
        unknown_fields |= set(chunk) - known
        local_start = absolute - capture.source_start
        local_end = min(local_start + CHUNK_FRAMES, capture.frames)
        entries.append({
            'frame_start': local_start,
            'frame_end': local_end,
            **{k: chunk[k] for k in structured if k in chunk},
        })

    entries.sort(key=lambda e: e['frame_start'])
    return entries, dropped, unknown_fields


_MARKER = bytes([0x24, 0x1a, 0x9c, 0x92, 0x6d, 0x85, 0xce, 0x6d,
                 0x6f, 0x93, 0x4c, 0xd2, 0x44, 0xfc, 0xdc, 0x3b])


def damaged_files(config: dict) -> set[str]:
    spec = config.get('damaged_inventory')
    if not spec:
        return set()
    path = Path(spec)
    if not path.is_absolute():
        path = Path(config["roots"]["raw"]) / path
    if not path.exists():
        return set()

    raw = str(config['roots']['raw']).rstrip('/') + '/'
    out = set()
    for line in path.read_text(encoding='utf-8').strip().splitlines()[1:]:
        offset, _size, hit = line.split('\t')


        if '/Embody3D/' not in hit:
            continue
        candidate = Path(raw + hit.split('/Embody3D/', 1)[1])


        try:
            with candidate.open('rb') as handle:
                handle.seek(int(offset))
                if handle.read(len(_MARKER)) == _MARKER:
                    out.add(str(candidate))
        except OSError:
            continue
    return out


def _modality_path(config: dict, key: str, **fields: str) -> Path:
    template = config['modalities'][key]['path']
    return Path(template.format(raw=config['roots']['raw'], **fields))


def _relative(path: Path, raw_root: Path,
              damaged: set[str] | None = None) -> str | None:
    if not path.exists() or (damaged and str(path) in damaged):
        return None
    return str(path.relative_to(raw_root)).replace('\\', '/')


def read_transcript(config: dict, capture, pid: str, frames: int,
                    has_audio: bool) -> tuple[list, dict]:
    spec = config['modalities']['transcript']
    declared = bool(config['sections'][capture.section]['has_audio'])
    if has_audio and not declared:
        raise ValueError(
            f'{capture.name}: section {capture.section!r} has per-person '
            f'separated audio but is declared has_audio: false. The raw tree '
            f'has changed shape; check configs/embody3d.yaml.')

    fps = float(config['target_fps'])
    root = config['roots'].get('transcripts')
    if not has_audio:
        reason = ('no separated audio for this person' if declared
                  else 'section has no per-person separated audio')
        return read_whisper_words(config, None, frames, fps, unavailable=reason)

    path = Path(str(spec['path']).format(
        transcripts=root, pid=pid, capture=capture.name)) if root else None
    return read_whisper_words(config, path, frames, fps, frames / fps)


def build_participant(pid: str, records: list, config: dict) -> GroupResult:
    bench = Benchmark()
    fps = float(config['target_fps'])
    out_dir = Path(config['output']) / pid
    raw_root = Path(config['roots']['raw'])
    damaged = damaged_files(config)

    parser = PARSERS[config['parser']](
        model_path=config['smplx_model'])

    records = sorted(records, key=lambda r: (r.capture.session, r.capture.name))

    buffer = GroupBuffer(sum(r.capture.frames for r in records), fps)
    entries: list[dict] = []
    errors: list[str] = []
    need_cut_totals = {'degenerate_zero': 0, 'missing': 0}
    unknown_annotation_fields: set[str] = set()
    sessions: dict[str, np.ndarray] = {}

    for record in records:
        capture = record.capture
        label = f'{capture.name}/{record.pid}'
        try:


            with bench('read_masks', frames=capture.frames):
                global_orient, cut_spans, cut_counts = _read_masks(
                    record.person_dir, capture)

            with bench('parse_smplx', frames=capture.frames):
                clip = parser.parse(record.person_dir)

            if clip.num_frames != capture.frames:
                raise ValueError(
                    f'capture declares {capture.frames} frames, the parse '
                    f'gave {clip.num_frames}'
                )

            session_betas = None
            if capture.session not in sessions:
                valid = np.flatnonzero(np.any(global_orient != 0, axis=1))
                row = int(valid[0]) if len(valid) else 0
                betas_path = (record.person_dir / 'smplx_mesh_betas' /
                             f'{capture.name}.npy')
                with bench('read_betas'):
                    session_betas = np.array(
                        np.load(betas_path, mmap_mode='r')[row],
                        dtype=np.float32)


            start = buffer.cursor
            end = start + clip.num_frames
            with bench('annotations'):
                entry = _take_entry(record, start, end, cut_spans, config,
                                    raw_root, unknown_annotation_fields,
                                    damaged)


            with bench('encode_6d', frames=clip.num_frames):
                buffer.append(clip)
            if session_betas is not None:
                sessions[capture.session] = session_betas
            for source, n in cut_counts.items():
                need_cut_totals[source] += n
            entries.append(entry)

        except Exception as exc:
            errors.append(f'{label}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(out_dir, pid, errors, config, bench=bench)

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'participant': {'id': pid, 'sessions': sorted(sessions)},
        'source_format': 'smplx',
        'takes': entries,
        'excluded': [],
        'errors': errors,
    })
    shape_bytes = _write_shape(out_dir, sessions)

    return GroupResult(
        pid, buffer.cursor, len(entries), bytes_out + shape_bytes, bench,
        errors,
        extra={
            **need_cut_totals,
            'unknown_annotation_fields': len(unknown_annotation_fields),
        },
    )


def _write_shape(out_dir: Path, sessions: dict[str, np.ndarray]) -> int:
    names = sorted(sessions)
    betas = (np.stack([sessions[s] for s in names]) if names
            else np.zeros((0, 300), dtype=np.float32))
    path = out_dir / 'shape.npz'
    np.savez(path, betas=betas, sessions=np.array(names))
    return path.stat().st_size


def _take_entry(
    record: Record, start: int, end: int, cut_spans: list[tuple[int, int]],
    config: dict, raw_root: Path, unknown_fields: set[str],
    damaged: set[str] | None = None,
) -> dict:
    capture = record.capture
    section_spec = config['sections'][capture.section]

    text = None
    dropped_annotations = 0
    if section_spec['has_text']:
        text_path = _modality_path(config, 'text', section=capture.section,
                                   capture=capture.name, pid=record.pid)
        if text_path.exists():
            chunks, dropped_annotations, extra = _read_chunk_annotations(
                text_path, capture, config)
            unknown_fields |= extra
            text = {'path': _relative(text_path, raw_root), 'chunks': chunks}

    text_holistic = None
    if section_spec['has_holistic']:
        holistic_path = _modality_path(
            config, 'text_holistic', section=capture.section,
            capture=capture.name, short_name=capture.short_name)
        if holistic_path.exists():
            text_holistic = {'path': _relative(holistic_path, raw_root)}

    audio_path = _modality_path(config, 'audio', section=capture.section,
                                capture=capture.name, pid=record.pid)
    audio_relative = _relative(audio_path, raw_root, damaged)
    words, transcript = read_transcript(
        config, capture, record.pid, int(end - start),
        has_audio=audio_relative is not None)
    audio_mixed_path = _modality_path(
        config, 'audio_mixed', section=capture.section,
        capture=capture.name, short_name=capture.short_name)
    video_path = _modality_path(config, 'video', section=capture.section,
                                capture=capture.name, short_name=capture.short_name)

    return {
        'capture': capture.name,
        'section': capture.section,
        'session': capture.session,
        'project': capture.project,
        'prompt': capture.prompt,
        'source_range': [capture.source_start, capture.source_end],
        'frame_start': int(start),
        'frame_end': int(end),
        'frames': int(end - start),
        'named_participants': list(capture.named_participants),
        'partners': list(record.partners),
        'mask': {'need_cut': [[a, b] for a, b in cut_spans]},
        'dropped_annotations': dropped_annotations,
        'text': text,
        'text_holistic': text_holistic,
        'words': words,
        'transcript': transcript,
        'modalities': {
            'audio':       {'path': audio_relative, 'rate': 48000},
            'audio_mixed': {'path': _relative(audio_mixed_path, raw_root, damaged),
                            'rate': 48000},
            'video':       {'path': _relative(video_path, raw_root, damaged)},
        },
    }


def build_captures_index(out_root: Path) -> dict:
    captures: dict[str, dict] = {}

    for meta_path in sorted(out_root.glob('*/meta.json')):
        pid = meta_path.parent.name
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        for take in meta.get('takes') or []:
            name = take['capture']
            entry = captures.setdefault(name, {
                'section': take['section'], 'session': take['session'],
                'project': take['project'], 'prompt': take['prompt'],
                'source_range': take['source_range'],
                'frames': take['frame_end'] - take['frame_start'],
                'has': {
                    'audio':       take['modalities']['audio']['path'] is not None,
                    'audio_mixed': take['modalities']['audio_mixed']['path'] is not None,
                    'video':       take['modalities']['video']['path'] is not None,
                    'text':        take['text'] is not None,
                    'text_holistic': take['text_holistic'] is not None,
                },
                'people': {},
            })
            entry['people'][pid] = {
                'frame_start': take['frame_start'], 'frame_end': take['frame_end'],
            }

    return captures


def embody3d_summary(out_root: Path, config: dict,
                     resummarise: bool = False) -> dict:
    summary = summarise_tree(
        out_root, config, group_key='participants',
        per_group=lambda name, meta: {
            'sessions': len(meta.get('participant', {}).get('sessions') or []),
            'words': sum(len(t.get('words') or []) for t in meta['takes']),
        },
        expected=declared_groups(config, 'participants'),
        resummarise=resummarise,
        extras={
            'source_format': 'smplx', 'group_by': config['group_by'],
            'transcripts': {
                'source': 'asr',
                'model': config['modalities']['transcript'].get('model'),
                'sections': sorted(
                    name for name, spec in config['sections'].items()
                    if spec['has_audio']),
                'note': 'Embody 3D ships no speech text; these are derived by '
                        'local transcription for '
                        'sections with per-person separated audio. `location` '
                        'is deliberately noisy audio -- threshold on the '
                        'per-word probability rather than trusting it.',
            },
        },
    )
    summary['totals']['words'] = sum(
        row['words'] for row in summary['participants'].values())
    return summary


def resummarise(config: dict) -> int:
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no participants under {out_root}')
        return 1

    captures = build_captures_index(out_root)
    (out_root / 'captures.json').write_text(
        json.dumps(captures, separators=(',', ':')), encoding='utf-8')

    summary = embody3d_summary(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'summarised {t["participants"]} participants, {t["takes"]} takes, '
          f'{t["frames"]:,} frames, {t["hours"]} h, '
          f'{t["bytes_out"] / 2**30:.2f} GB, {t["errors"]} errors')
    print(f'{len(captures)} captures in captures.json')
    print(f'wrote {out_root / "dataset.json"}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, default=Path(__file__).parent.parent / 'recipes' / 'embody3d.yaml')
    ap.add_argument('--participants', nargs='*', default=None,
                    help='participant ids to build; default all 439')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', type=Path, default=None, help='override config output')
    ap.add_argument('--force', action='store_true',
                    help='rebuild participants already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json and captures.json from the '
                         'tree without rebuilding')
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

    only = set(args.participants) if args.participants else None
    partial = only is not None

    print(f'config  : {args.config}')
    print(f'output  : {config["output"]}')
    print(f'model   : {model}')
    print(f'participants: {"all" if only is None else ", ".join(sorted(only))}')

    started = time.time()
    print('\nDiscovering the raw tree (16 sections)...')
    records = discover_records(config)
    by_participant: dict[str, list] = defaultdict(list)
    for record in records:
        by_participant[record.pid].append(record)

    captures = {r.capture.name for r in records}
    frames = sum(r.capture.frames for r in records)
    print(f'  {len(captures):,} captures, {len(records):,} person-takes, '
          f'{len(by_participant):,} participants')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 3600:.2f} h, before any '
          f'record fails to open or read)')
    print(f'  discovery took {time.time() - started:.1f}s')

    if not partial:
        expected = config['expected']
        for key, actual in (('captures', len(captures)),
                            ('person_takes', len(records)),
                            ('participants', len(by_participant))):
            if actual != expected.get(key):
                print(f'  NOTE: discovered {actual:,} {key}, config expects '
                      f'{expected.get(key):,}')

    if only is not None:
        by_participant = {pid: g for pid, g in by_participant.items() if pid in only}
        missing = only - set(by_participant)
        if missing:
            print(f'  CONTRACT: requested participant(s) not found: '
                  f'{sorted(missing)}')

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_participant.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        captures_index = build_captures_index(out_root)
        (out_root / 'captures.json').write_text(
            json.dumps(captures_index, separators=(',', ':')), encoding='utf-8')
        summary = embody3d_summary(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('Nothing to build — every requested participant is already '
              'present (--force to redo).')
        t = summary['totals']
        print(f'  tree: {t["participants"]}/{config["expected"]["participants"]} '
              f'participants, {t["takes"]} takes, {t["hours"]} hours, '
              f'{t["bytes_out"] / 2**30:.2f} GB')
        return 0

    print(f'\nBuilding {len(pending)} participants on {args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_participant, pid, group, config): pid
                  for pid, group in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'  {result.group:>8}  {result.takes:>4} takes  '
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

    captures_index = build_captures_index(out_root)
    (out_root / 'captures.json').write_text(
        json.dumps(captures_index, separators=(',', ':')), encoding='utf-8')

    summary = embody3d_summary(out_root, config)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    totals = summary['totals']
    elapsed = time.time() - started
    degenerate = sum(r.extra.get('degenerate_zero', 0) for r in results)
    missing_flagged = sum(r.extra.get('missing', 0) for r in results)
    unknown = sum(r.extra.get('unknown_annotation_fields', 0) for r in results)
    print(f'\n  {totals["frames"]:,} frames written in {elapsed / 60:.1f} min')
    print(f'  {totals["participants"]}/{config["expected"]["participants"]} '
          f'participants, {totals["takes"]} takes, {totals["hours"]} hours, '
          f'{totals["bytes_out"] / 2**30:.2f} GB on disk')
    print(f'  need_cut: {degenerate:,} frames degenerate, '
          f'{missing_flagged:,} frames flagged by `missing` alone')
    if unknown:
        print(f'  NOTE: {unknown} unrecognised annotation field(s) seen; '
              f'see configs/embody3d.yaml annotation_fields')
    if totals['errors']:
        print(f'  {totals["errors"]} takes failed; see meta.json errors')
    print(f'  {len(captures_index)} captures in captures.json')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
