"""Join HumanML3D annotations to a validated AMASS tree using take-local frames."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from ..amass_annotations import Reject, hml3d_crop, resolve_hml3d
from ..build import interval_options
from ..intervals import seconds_to_frames
from . import _overlay


def read_captions(path: Path) -> list[tuple[str, str, float, float]]:
    """One clip's captions, as (text, tokens, from_s, to_s)."""
    captions = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        parts = line.strip().split('#')
        if len(parts) != 4:
            raise ValueError('Expected four #-separated caption fields.')
        text, tokens, start, end = parts
        try:
            captions.append((text, tokens, float(start), float(end)))
        except ValueError:
            raise ValueError('Expected caption times in seconds.') from None
    return captions


def read_splits(raw: Path, names: list[str]) -> dict[str, str]:
    """HumanML3D's own split, id -> name. The lists name mirrors too."""
    split: dict[str, str] = {}
    for name in names:
        for key in (raw / f'{name}.txt').read_text(encoding='utf-8').split():
            if key in split and split[key] != name:
                raise ValueError('Conflicting HumanML3D splits. Check the release.')
            split[key] = name
    return split


def build(config: dict, only: set[str] | None) -> tuple[dict, list[dict], int]:
    """{group: [record]}, every excluded clip with its reason, and how many
    NaN caption tags were read as the whole clip."""
    raw = Path(config['roots']['raw'])
    index = _overlay.check_index(Path(config['roots']['index']))
    amass = config['__amass__']
    split = read_splits(raw, config['splits'])
    fps = float(config['target_fps'])
    scale = fps / float(config['source_fps'])
    options = interval_options(config)

    groups: dict[str, list[dict]] = defaultdict(list)
    excluded: list[dict] = []
    nan_tags = 0

    def drop(key: str, why: Reject) -> None:
        excluded.append({'id': key, 'reason': why.category, 'detail': why.detail})

    # Iterating the caption files rather than index.csv, so every clip the
    # corpus ships lands either in the tree or in `excluded` -- mirrors
    # included, which have captions but no index row.
    for path in sorted((raw / config['texts']).glob('*.txt')):
        key = path.stem
        if key.startswith('M'):
            drop(key, Reject('mirrored sequence',
                             'captions a left/right flip; no such take in '
                             'processed/amass'))
            continue
        row = index.get(key)
        if row is None:
            drop(key, Reject('no row in HumanML3D index.csv', key))
            continue

        dataset, sequence, start, end = row
        found = resolve_hml3d(dataset, sequence, config['amass_group'],
                              config['not_in_amass'], amass)
        if isinstance(found, Reject):
            drop(key, found)
            continue
        group, sequence_id = found
        if only is not None and group not in only:
            continue

        take = amass[group][sequence_id]
        crop = hml3d_crop(start, end, take['frames'], scale,
                          config['integrity']['max_overrun_frames'])
        if isinstance(crop, Reject):
            drop(key, crop)
            continue
        f0, f1 = crop

        captions: list[dict] = []
        timed = dropped = 0
        for text, tokens, t0, t1 in read_captions(path):
            # NaN is the corpus's other spelling of 0.0: HumanML3D's loader
            # maps it to 0.0 before deciding a caption covers the whole clip.
            if math.isnan(t0) or math.isnan(t1):
                nan_tags += 1
                t0 = 0.0 if math.isnan(t0) else t0
                t1 = 0.0 if math.isnan(t1) else t1
            span: tuple[int, int] | None = (0, f1 - f0)
            if t0 or t1:
                timed += 1
                # An end at or before its start describes nothing: dropped
                # and counted rather than swapped into some other span.
                span = (seconds_to_frames(t0, t1, fps, f1 - f0, **options)
                        if t1 > t0 else None)
            if span is None:
                dropped += 1
                continue
            captions.append({'text': text, 'tokens': tokens,
                             'frame_start': f0 + span[0],
                             'frame_end': f0 + span[1]})

        if not captions:
            drop(key, Reject('no usable captions', 'Check caption intervals.'))
            continue
        groups[group].append({
            'hml3d_id':         key,
            'sequence_id':      sequence_id,
            'split':            split.get(key),
            'frame_start':      f0,
            'frame_end':        f1,
            'captions':         captions,
            'timed_captions':   timed,
            'dropped_captions': dropped,
        })

    for records in groups.values():
        records.sort(key=lambda r: r['hml3d_id'])
    return dict(groups), excluded, nan_tags


def write(config: dict, groups: dict[str, list[dict]],
          excluded: list[dict], partial: bool, nan_tags: int) -> dict:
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

        summary[group] = {
            'records':          len(records),
            'captions':         sum(len(r['captions']) for r in records),
            'timed_captions':   sum(r['timed_captions'] for r in records),
            'dropped_captions': sum(r['dropped_captions'] for r in records),
            'frames':           sum(r['frame_end'] - r['frame_start']
                                    for r in records),
            'split':            dict(Counter(r['split'] or 'none'
                                             for r in records)),
        }

    keys = ('records', 'captions', 'timed_captions', 'dropped_captions', 'frames')
    totals: dict = {k: sum(g[k] for g in summary.values()) for k in keys}
    totals['hours'] = round(totals['frames'] / fps / 3600, 3)
    totals['groups'] = len(summary)
    totals['excluded'] = len(excluded)
    totals['nan_tags_read_as_whole_clip'] = nan_tags
    totals['split'] = dict(sum((Counter(g['split']) for g in summary.values()),
                               Counter()))

    return _overlay.write_summary(config, summary, totals, excluded, partial)


if __name__ == '__main__':
    _overlay.run(__file__, build, write)
