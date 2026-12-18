"""Join FineMotion annotations to a validated AMASS tree using take-local frames."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from ..amass_annotations import Reject, hml3d_crop, resolve_hml3d
from . import _overlay

SNIPPET_FRAMES_20FPS = 10          # 0.5 s at HumanML3D's 20 fps


# ---------------------------------------------------------------------------
# Reading the annotation files
# ---------------------------------------------------------------------------
# index.csv and processed/amass are read by omnimo.datasets.amass_annotations,
# which build_humanml3d.py shares: the join is the same for both corpora.

def read_sources(raw: Path, sources: dict) -> dict[str, dict[str, dict]]:
    """The four FineMotion JSONs, as {annotation: {kind: {id: value}}}."""
    out: dict[str, dict[str, dict]] = {}
    for annotation, files in sources.items():
        out[annotation] = {
            kind: json.loads((raw / name).read_text(encoding='utf-8'))
            for kind, name in files.items()}
    return out


# ---------------------------------------------------------------------------
# Snippet spans on one AMASS take
# ---------------------------------------------------------------------------

def spans(start: int, end: int, count: int, frames: int,
          config: dict) -> list[tuple[int, int]] | Reject:
    """Take-local 30 fps [start, end) per snippet, or why the record is bad.

    The crop is anchored once and stepped by a constant 15 frames -- see
    hml3d_crop for the rounding policy.
    """
    scale = float(config['target_fps']) / float(config['source_fps'])
    step = round(float(config['snippet_seconds']) * float(config['target_fps']))

    if config['integrity']['check_snippet_count'] and end != -1:
        want = math.ceil((end - start - 1) / SNIPPET_FRAMES_20FPS)
        if count != want:
            return Reject('snippet count disagrees with crop length',
                          f'{count} snippets, expected {want} for a '
                          f'{end - start} frame crop')

    crop = hml3d_crop(start, end, frames, scale,
                      config['integrity']['max_overrun_frames'])
    if isinstance(crop, Reject):
        return crop
    f0 = crop[0]

    tail = f0 + step * count - frames
    if tail >= step or not count:
        return Reject('empty snippets or snippets overrun the take',
                      f'{tail} frames past a {frames} frame take')

    # The final snippet is a fixed 0.5 s bucket over a clip whose length need
    # not be a multiple of 0.5 s, so it is clamped rather than dropped.
    return [(f0 + step * i, min(f0 + step * (i + 1), frames))
            for i in range(count)]


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def build(config: dict, only: set[str] | None) -> tuple[dict, list[dict]]:
    """{group: [record]}, and every excluded id with its reason."""
    index = _overlay.check_index(Path(config['roots']['index']))
    amass = config['__amass__']
    source = read_sources(Path(config['roots']['raw']), config['sources'])

    groups: dict[str, list[dict]] = defaultdict(list)
    excluded: list[dict] = []

    def drop(key: str, annotation: str, why: Reject) -> None:
        excluded.append({'id': key, 'annotation': annotation,
                         'reason': why.category, 'detail': why.detail})

    for annotation, kinds in sorted(source.items()):
        snippets, paragraphs = kinds['snippets'], kinds['paragraphs']
        for key in sorted(set(snippets) | set(paragraphs)):
            if key.startswith('M'):
                drop(key, annotation, Reject(
                    'mirrored sequence',
                    'annotates a left/right flip; no such take in '
                    'processed/amass'))
                continue
            row = index.get(key)
            if row is None:
                drop(key, annotation,
                     Reject('no row in HumanML3D index.csv', key))
                continue

            dataset, sequence, start, end = row
            found = resolve_hml3d(dataset, sequence, config['amass_group'],
                                  config['not_in_amass'], amass)
            if isinstance(found, Reject):
                drop(key, annotation, found)
                continue

            group, sequence_id = found
            if only is not None and group not in only:
                continue
            take = amass[group][sequence_id]

            snips = snippets.get(key, [])
            got = spans(start, end, len(snips), take['frames'], config)
            if isinstance(got, Reject):
                drop(key, annotation, got)
                continue

            groups[group].append({
                'hml3d_id':    key,
                'annotation':  annotation,
                'sequence_id': sequence_id,
                'frame_start': got[0][0] if got else 0,
                'frame_end':   got[-1][1] if got else 0,
                'snippets':    [{'start': a, 'end': b, 'text': t}
                                for (a, b), t in zip(got, snips)],
                'paragraphs':  [p for p in paragraphs.get(key, []) if p.strip()],
            })

    for records in groups.values():
        records.sort(key=lambda r: (r['sequence_id'], r['annotation']))
    return dict(groups), excluded


def write(config: dict, groups: dict[str, list[dict]],
          excluded: list[dict], partial: bool) -> dict:
    """Write every group's meta.json and the tree's dataset.json."""
    out = Path(config['output'])
    _overlay.check_groups(groups)
    step = round(float(config['snippet_seconds']) * float(config['target_fps']))

    summary = {}
    for group, records in sorted(groups.items()):
        meta = {
            'dataset':        config['name'],
            'version':        config['version'],
            'built_by':       config['__stamp__'],
            'group':          group,
            'motion': {
                'dataset':    'amass',
                'group':      group,
                'fps':        float(config['target_fps']),
                'frames_are': 'take-local; global is take.frame_start + this',
            },
            'snippet_frames': step,
            'records':        records,
        }
        _overlay.write_json(out / group / 'meta.json', meta)

        summary[group] = {
            'records':    len(records),
            'auto':       sum(1 for r in records if r['annotation'] == 'auto'),
            'human':      sum(1 for r in records if r['annotation'] == 'human'),
            'snippets':   sum(len(r['snippets']) for r in records),
            'described':  sum(1 for r in records for s in r['snippets']
                              if s['text'].strip()),
            'paragraphs': sum(len(r['paragraphs']) for r in records),
            'frames':     sum(s['end'] - s['start']
                              for r in records for s in r['snippets']
                              if s['text'].strip()),
        }

    totals = {k: sum(g[k] for g in summary.values())
              for k in ('records', 'auto', 'human', 'snippets',
                        'described', 'paragraphs', 'frames')}
    totals['hours'] = round(
        totals['frames'] / float(config['target_fps']) / 3600, 3)
    totals['excluded'] = len(excluded)

    return _overlay.write_summary(config, summary, totals, excluded, partial)


if __name__ == '__main__':
    _overlay.run(__file__, build, write)
