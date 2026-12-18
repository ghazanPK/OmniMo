"""Join BABEL annotations to a validated AMASS tree using take-local frames."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ..amass_annotations import Reject, find_take
from ..build import interval_options
from ..intervals import convert_spans
from . import _overlay


def read_babel(raw: Path, files: dict) -> dict[str, dict]:
    """Every sequence across the five files, with its passes merged.

    A primary file stores one pass as `seq_ann`/`frame_ann`, an extra file a
    list as `seq_anns`/`frame_anns`; both land in the lists here, each pass
    tagged with where it came from. A sequence that two files describe
    differently -- another path, another duration, another split -- aborts
    the build to avoid merging conflicting labels.
    """
    seqs: dict[str, dict] = {}
    for name, spec in files.items():
        data = json.loads((raw / f'{name}.json').read_text(encoding='utf-8'))
        for sid, entry in data.items():
            record = seqs.setdefault(sid, {
                'babel_sid': entry['babel_sid'], 'feat_p': entry['feat_p'],
                'dur': entry['dur'], 'split': spec['split'],
                'seq_anns': [], 'frame_anns': []})
            seen = (record['feat_p'], record['dur'], record['split'])
            if seen != (entry['feat_p'], entry['dur'], spec['split']):
                raise ValueError('Conflicting BABEL records across files. Check release and splits.')

            if spec['origin'] == 'primary':
                seq_passes = [entry.get('seq_ann')]
                frame_passes = [entry.get('frame_ann')]
            else:
                seq_passes = entry.get('seq_anns') or []
                frame_passes = entry.get('frame_anns') or []
            record['seq_anns'] += [{'origin': spec['origin'], **p}
                                   for p in seq_passes if p]
            record['frame_anns'] += [{'origin': spec['origin'], **p}
                                     for p in frame_passes if p]
    return seqs


def is_labelled(record: dict) -> bool:
    """Whether any pass of this sequence carries a label at all."""
    return any(label.get('proc_label') is not None
               for passes in (record['seq_anns'], record['frame_anns'])
               for p in passes for label in p['labels'])


def build(config: dict, only: set[str] | None) -> tuple[dict, list[dict]]:
    """{group: [record]}, and every excluded sequence with its reason."""
    seqs = read_babel(Path(config['roots']['raw']), config['files'])
    amass = config['__amass__']
    fps = float(config['target_fps'])
    limit = float(config['integrity']['max_duration_ratio'])
    options = interval_options(config)

    groups: dict[str, list[dict]] = defaultdict(list)
    excluded: list[dict] = []

    def drop(sid: str, why: Reject) -> None:
        excluded.append({'babel_sid': int(sid), 'reason': why.category,
                         'detail': why.detail})

    for sid, record in sorted(seqs.items(), key=lambda kv: int(kv[0])):
        if not is_labelled(record):
            drop(sid, Reject('labels withheld by the publisher',
                             f'{record["split"]}: every label is null'))
            continue

        parts = record['feat_p'].split('/')
        group = config['amass_group'].get(parts[0])
        if group is None:
            drop(sid, Reject('unknown source dataset', parts[0]))
            continue
        takes = amass.get(group)
        if takes is None:
            drop(sid, Reject('group absent from processed/amass', group))
            continue
        sequence = '/'.join(parts[2:]).removesuffix('.npz').removesuffix('_poses')
        sequence_id = find_take(takes, sequence)
        if sequence_id is None:
            drop(sid, Reject('sequence absent from processed/amass',
                             f'{group}/{sequence}'))
            continue
        if only is not None and group not in only:
            continue

        frames = int(takes[sequence_id]['frames'])
        ratio = frames / fps / record['dur'] if record['dur'] > 0 else 0.0
        if not 1.0 / limit <= ratio <= limit:
            drop(sid, Reject('source frame rates disagree',
                             f'take {frames / fps:.2f} s against BABEL '
                             f'{record["dur"]:.2f} s, ratio {ratio:.3f}'))
            continue

        frame_anns, dropped = [], 0
        for p in record['frame_anns']:
            segments = [(s['start_t'], s['end_t'], s) for s in p['labels']]
            converted, lost = convert_spans(segments, fps, frames, **options)
            frame_anns.append({**p, 'labels': converted})
            dropped += lost

        groups[group].append({
            'babel_sid':        record['babel_sid'],
            'sequence_id':      sequence_id,
            'split':            record['split'],
            'feat_p':           record['feat_p'],
            'dur':              record['dur'],
            'take_frames':      frames,
            'seq_anns':         record['seq_anns'],
            'frame_anns':       frame_anns,
            'dropped_segments': dropped,
        })

    return dict(groups), excluded


def write(config: dict, groups: dict[str, list[dict]],
          excluded: list[dict], partial: bool) -> dict:
    """Write every group's meta.json and the tree's dataset.json."""
    out = Path(config['output'])
    _overlay.check_groups(groups)
    fps = float(config['target_fps'])

    summary: dict[str, dict] = {}
    for group, records in sorted(groups.items()):
        meta = {
            'dataset':  config['name'],
            'version':  config['version'],
            'built_by': config['__stamp__'],
            'group':    group,
            'motion': {
                'dataset':    'amass',
                'group':      group,
                'fps':        fps,
                'frames_are': 'take-local; global is take.frame_start + this',
            },
            'records':  records,
        }
        _overlay.write_json(out / group / 'meta.json', meta)

        passes = [p for r in records for p in r['seq_anns'] + r['frame_anns']]
        summary[group] = {
            'records':          len(records),
            'seq_passes':       sum(len(r['seq_anns']) for r in records),
            'frame_passes':     sum(len(r['frame_anns']) for r in records),
            'seq_labels':       sum(len(p['labels']) for r in records
                                    for p in r['seq_anns']),
            'segments':         sum(len(p['labels']) for r in records
                                    for p in r['frame_anns']),
            'dropped_segments': sum(r['dropped_segments'] for r in records),
            'frames':           sum(r['take_frames'] for r in records),
            'split':            dict(Counter(r['split'] for r in records)),
            'origin':           dict(Counter(p['origin'] for p in passes)),
        }

    keys = ('records', 'seq_passes', 'frame_passes', 'seq_labels', 'segments',
            'dropped_segments', 'frames')
    totals: dict = {k: sum(g[k] for g in summary.values()) for k in keys}
    totals['hours'] = round(totals['frames'] / fps / 3600, 3)
    totals['groups'] = len(summary)
    totals['excluded'] = len(excluded)
    for key in ('split', 'origin'):
        totals[key] = dict(sum((Counter(g[key]) for g in summary.values()),
                               Counter()))

    return _overlay.write_summary(config, summary, totals, excluded, partial)


if __name__ == '__main__':
    _overlay.run(__file__, build, write)
