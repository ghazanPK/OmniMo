"""Join local AMASS motion to BABEL, FineMotion and HumanML3D annotations.

Sequences are resolved against a read-only processed tree. Crop boundaries
are mapped from annotation frames to the motion time base.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import NamedTuple


class Reject(NamedTuple):
    """Why one record was left out.

    Two fields rather than one sentence because they answer different
    questions: `category` is the small closed vocabulary dataset.json counts
    by, `detail` is the numbers for the one record. Folding them together
    makes every record its own bucket and the summary useless.
    """
    category: str
    detail:   str


def read_amass_tree(root: Path) -> dict[str, dict[str, dict]]:
    """`processed/amass` as `{group: {sequence_id: take}}`. Read-only."""
    tree: dict[str, dict[str, dict]] = {}
    for meta_path in sorted(Path(root).glob('*/meta.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        tree[meta['constituent_dataset']] = {
            t['sequence_id']: t for t in meta['takes']}
    return tree


def find_take(takes: dict[str, dict], sequence: str) -> str | None:
    """Return a matching sequence ID, tolerating spaces encoded as underscores."""
    for candidate in (sequence, sequence.replace(' ', '_')):
        if candidate in takes:
            return candidate
    return None


# ---------------------------------------------------------------------------
# HumanML3D's index -- read by FineMotion and by HumanML3D itself
# ---------------------------------------------------------------------------

def read_hml3d_index(path: Path) -> dict[str, tuple[str, str, int, int]]:
    """HumanML3D's index.csv: id -> (source dataset, sequence, start, end).

    A row's source_path is './pose_data/<dataset>/<sequence>_poses.npy'. Its
    end_frame is -1 for a clip used whole, which here is every humanact12 row
    and nothing else.
    """
    out = {}
    with Path(path).open(encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            parts = row['source_path'].split('/')
            seq = '/'.join(parts[3:]).removesuffix('.npy').removesuffix('_poses')
            out[row['new_name'].removesuffix('.npy')] = (
                parts[2], seq, int(row['start_frame']), int(row['end_frame']))
    return out


def resolve_hml3d(dataset: str, sequence: str, amass_group: dict[str, str],
                  not_in_amass: dict[str, str],
                  amass: dict[str, dict[str, dict]]) -> tuple[str, str] | Reject:
    """(group, sequence_id) in processed/amass for one index.csv row, or why not.

    `amass_group` renames the SMPL+H release's directories to the SMPL-X
    release's. `not_in_amass` names the sources
    the tree does not hold at all, so they report as a known exclusion with a
    reason rather than as an unrecognised dataset.
    """
    if dataset in not_in_amass:
        return Reject('source not in amass', f'{dataset}: {not_in_amass[dataset]}')

    group = amass_group.get(dataset)
    if group is None:
        return Reject('unknown source dataset', dataset)
    takes = amass.get(group)
    if takes is None:
        return Reject('group absent from processed/amass', group)

    found = find_take(takes, sequence)
    if found is None:
        return Reject('sequence absent from processed/amass',
                      f'{group}/{sequence}')
    return group, found


def hml3d_crop(start: int, end: int, frames: int, scale: float,
               max_overrun: int) -> tuple[int, int] | Reject:
    """A HumanML3D crop as take-local `[f0, f1)` on the tree's clock, or why not.

    `start`/`end` are index.csv frames at HumanML3D's 20 fps and `scale` is
    target over source rate -- 1.5 onto a 30 fps take. The crop is anchored
    once, `f0 = round(start * scale)`, and everything later is derived from
    that one anchor: rounding each boundary independently lets banker's
    rounding overlap neighbours.

    `end == -1` means the whole take. An overrun of up to `max_overrun` frames
    is rounding between two independent resamples of one source and is
    clamped. Beyond it the two AMASS releases disagree about the take's frame
    rate -- DFaust by a clean 2.0 -- and the record is rejected rather than
    clamped, because a clamp mis-times it and still passes every bounds check.
    """
    f0 = round(start * scale)
    if f0 < 0 or f0 >= frames:
        return Reject('crop starts outside the take',
                      f'frame {f0} of a {frames} frame take')
    if end == -1:
        return f0, frames

    crop_end = f0 + round((end - start) * scale)
    overrun = crop_end - frames
    if overrun > max_overrun:
        return Reject('crop overruns the take: source frame rates disagree',
                      f'ends at frame {crop_end}, {overrun} past a '
                      f'{frames} frame take')
    return f0, min(crop_end, frames)
