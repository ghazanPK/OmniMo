"""Build seg motion groups from local inputs."""

from __future__ import annotations

import argparse
import html
import json
import re
import time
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
    summarise_tree,
)
from omnimo.parsers.datasets import PARSERS
from omnimo.pipeline.transforms import FpsResampler, resampled_length

# ---------------------------------------------------------------------------
# The label key
# ---------------------------------------------------------------------------

def normalise(text: str, rules: dict) -> str:
    """Apply identical normalization to filenames and workbook labels."""
    out = text.strip()
    if rules.get('strip_citation'):
        out = re.sub(r'\s*\[\d+\]\s*$', '', out)
    for old, new in rules.get('replace') or []:
        out = out.replace(old, new)
    for char in rules.get('remove') or []:
        out = out.replace(char, '')
    out = re.sub(r'\s+', rules.get('whitespace_to', '_'), out)
    if rules.get('collapse_repeats'):
        out = re.sub(r'_+', '_', out)
    if rules.get('uppercase'):
        out = out.upper()
    return out.strip('_')


def read_xlsx(path: Path) -> list[list[str]]:
    """Read inline and shared strings from the first sheet."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        sheets = sorted(n for n in names if re.fullmatch(r'xl/worksheets/sheet\d+\.xml', n))
        if not sheets or len(names) != len(set(names)):
            raise ValueError('Expected a workbook with unique members and a worksheet.')
        # Only these XML members are read, in memory. Never extract archive paths.
        def read_member(name: str) -> str:
            member = archive.getinfo(name)
            if member.file_size > 16 * 1024 * 1024 or member.flag_bits & 1:
                raise ValueError('Use unencrypted worksheet XML up to 16 MiB per member.')
            return archive.read(member).decode('utf-8')

        shared: list[str] = []
        if 'xl/sharedStrings.xml' in names:
            xml = read_member('xl/sharedStrings.xml')
            shared = [html.unescape(re.sub(r'<[^>]+>', '', block))
                      for block in re.findall(r'<si>(.*?)</si>', xml, re.S)]
        xml = read_member(sheets[0])

    rows: list[list[str]] = []
    for row in re.findall(r'<row[^>]*>(.*?)</row>', xml, re.S):
        values: list[str] = []
        for match in re.finditer(
                r'<c\b([^>]*)>(?:<is><t[^>]*>(.*?)</t></is>|<v>(.*?)</v>)?</c>',
                row, re.S):
            attrs, inline, value = match.groups()
            if inline is not None:
                values.append(html.unescape(inline))
            elif value is None:
                values.append('')
            elif 't="s"' in attrs:
                index = int(value)
                if not 0 <= index < len(shared):
                    raise ValueError('Invalid shared string index. Check the supplied workbook.')
                values.append(shared[index])
            else:
                values.append(value)
        rows.append(values)
    return rows


def read_examples(config: dict) -> dict[str, list[str]]:
    """Gesture label -> its example sentences, keyed by the normalised label."""
    spec = config['modalities']['examples']
    path = Path(str(spec['path']).format(raw=config['roots']['raw']))
    if not path.exists():
        return {}
    rows = read_xlsx(path)
    if not rows:
        return {}
    header = rows[0]
    try:
        key_col = header.index(spec['key'])
    except ValueError:
        return {}
    wanted = [i for i, name in enumerate(header)
              if name in (spec.get('columns') or [])
              or name.startswith(spec.get('prefix', '\0'))]

    out: dict[str, list[str]] = {}
    for row in rows[1:]:
        if len(row) <= key_col or not row[key_col].strip():
            continue
        label = normalise(row[key_col], config['label_key'])
        sentences = [row[i].strip() for i in wanted
                     if i < len(row) and row[i].strip()]
        if label in out:
            raise ValueError('Duplicate normalized workbook label. Use one row per gesture.')
        if sentences:
            out[label] = sentences
    return out


# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------

@dataclass
class Clip:
    label:      str
    take:       int | None
    bvh:        Path
    joints:     int
    frames:     int
    fps:        float
    frames_out: int = 0


def bvh_header(path: Path) -> tuple[int, int, float]:
    joints, frames, frame_time = 0, 0, 0.0
    with open(path, encoding='utf-8', errors='replace') as handle:
        for line in handle:
            text = line.strip()
            if text.startswith(('ROOT', 'JOINT')):
                joints += 1
            elif text.startswith('Frames:'):
                frames = int(text.split(':')[1])
            elif text.startswith('Frame Time:'):
                frame_time = float(text.split(':')[1])
                break
    if not (frames > 0 and frames <= path.stat().st_size and frame_time > 0):
        raise ValueError(f'{path.name}: invalid BVH header. Check frame count, rate and LFS content.')
    return joints, frames, 1.0 / frame_time


def screen(config: dict, only: set[str] | None = None) -> list[Clip]:
    raw = Path(config['roots']['raw'])
    target_fps = float(config['target_fps'])
    suffix = re.compile(config['take_suffix'])

    clips: list[Clip] = []
    for path in sorted(raw.glob(config['discover'])):
        stem = path.stem
        match = suffix.search(stem)
        take = int(match.group('take')) if match else None
        base = stem[:match.start()] if match else stem
        label = normalise(base, config['label_key'])
        if not label or label.startswith('.') or label.endswith('.') or re.search(r'[\\:<>|"?*]', label):
            raise ValueError('Unsafe gesture label. Use simple filenames.')
        if only is not None and label not in only:
            continue
        joints, frames, fps = bvh_header(path)
        expected = config['integrity']
        if joints != expected['expected_joints'] or abs(fps - expected['expected_source_fps']) > 0.5:
            raise ValueError(f'{path.name}: expected {expected["expected_joints"]} joints at '
                             f'{expected["expected_source_fps"]} fps, got {joints} at {fps:.2f} fps.')
        fps = float(expected['expected_source_fps'])
        clips.append(Clip(label=label, take=take, bvh=path, joints=joints,
                          frames=frames, fps=fps,
                          frames_out=resampled_length(frames, fps, target_fps)))
    return clips


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def build_label(label: str, clips: list[Clip], config: dict,
                examples: list[str]) -> GroupResult:
    bench = Benchmark()
    target_fps = float(config['target_fps'])
    out_dir = Path(config['output']) / label

    parser = PARSERS[config['parser']]()
    resampler = FpsResampler(target_fps=target_fps)
    clips = sorted(clips, key=lambda c: (c.take if c.take is not None else 0))

    buffer = GroupBuffer(sum(c.frames_out for c in clips), target_fps)
    entries: list[dict] = []
    errors: list[str] = []

    for clip_info in clips:
        try:
            with bench('parse_bvh', frames=clip_info.frames,
                       bytes=clip_info.bvh.stat().st_size):
                clip = parser.parse(clip_info.bvh)
            if abs(clip.fps - config['integrity']['expected_source_fps']) < 0.5:
                clip.fps = float(config['integrity']['expected_source_fps'])

            with bench('resample', frames=clip_info.frames_out):
                clip = resampler._apply(clip)

            with bench('encode_6d', frames=clip.num_frames):
                start, end = buffer.append(clip)

            entries.append({
                'take': clip_info.take,
                'frame_start': int(start),
                'frame_end': int(end),
                'source': {
                    'file': clip_info.bvh.name,
                    'joints': clip_info.joints,
                    'fps': clip_info.fps,
                    'frames': clip_info.frames,
                    'duration_s': round(clip_info.frames / clip_info.fps, 3),
                },
            })
        except Exception as exc:                    # noqa: BLE001
            errors.append(f'{clip_info.bvh.name}: {type(exc).__name__}: {exc}')

    if buffer.is_empty:
        return failed_group(out_dir, label, errors, config, bench=bench)

    bytes_out, _ = buffer.write(out_dir, config=config, bench=bench, meta={
        'label': label,
        'source_format': 'bvh',
        'examples': examples,
        'audio': None,
        'audio_note': 'SeG is silent; there is no reference clock',
        'takes': entries,
        'errors': errors,
    })
    return GroupResult(label, buffer.cursor, len(entries), bytes_out, bench, errors)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def seg_summary(out_root: Path, config: dict,
                resummarise: bool = False) -> dict:
    """Count examples across the completed groups."""
    summary = summarise_tree(
        out_root, config, group_key='labels',
        per_group=lambda name, meta: {'examples': len(meta.get('examples') or [])},
        expected=declared_groups(config, 'labels'),
        resummarise=resummarise,
        extras={
            'source_format': 'bvh',
            'group_by': config['group_by'],
            'audio': None,
            'audio_note': 'SeG is silent; no reference clock exists for this corpus',
        },
    )
    summary['totals']['labels_with_examples'] = sum(
        1 for row in summary['labels'].values() if row['examples'])
    return summary


def resummarise(config: dict) -> int:
    """Rewrite dataset.json by reading the output tree back."""
    out_root = Path(config['output'])
    if not sorted(out_root.glob('*/meta.json')):
        print(f'no labels under {out_root}')
        return 1

    summary = seg_summary(out_root, config, resummarise=True)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    t = summary['totals']
    print(f'summarised {t["labels"]} labels, {t["takes"]} takes, '
          f'{t["frames"]:,} frames, {t["hours"] * 60:.1f} min, '
          f'{t["bytes_out"] / 2**20:.1f} MB, {t["labels_with_examples"]} '
          f'labels with sentences')
    print(f'wrote {out_root / "dataset.json"}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--labels', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--force', action='store_true', help='rebuild labels already present')
    ap.add_argument('--resummarise', action='store_true',
                    help='rewrite dataset.json from the tree without rebuilding')
    args = ap.parse_args()

    config = load_config(args.config, __file__, args.out, for_build=True)

    if args.resummarise:
        return resummarise(config)

    only = set(args.labels) if args.labels else None
    partial = only is not None

    print(f'config: {args.config}')
    print(f'output: {config["output"]}')
    started = time.time()

    print('\nScreening...')
    clips = screen(config, only)
    by_label: dict[str, list[Clip]] = defaultdict(list)
    for clip in clips:
        by_label[clip.label].append(clip)
    frames = sum(c.frames_out for c in clips)
    print(f'  {len(clips)} clips over {len(by_label)} labels')
    print(f'  {frames:,} frames at {config["target_fps"]} fps '
          f'({frames / float(config["target_fps"]) / 60:.1f} min)')

    if not by_label or (only and only - set(by_label)):
        raise ValueError('No matches for one or more requested labels. Check names and --raw.')

    examples = read_examples(config)
    print(f'  {len(examples)} labels have example sentences')
    unmatched = sorted(set(by_label) - set(examples))
    orphan_rows = sorted(set(examples) - set(by_label))
    if unmatched and config['modalities']['examples']['required']:
        raise ValueError('Supply expanded/SeG_examples_expanded.xlsx with Label and example '
                         'columns for each selected gesture.')
    if unmatched:
        print(f'  CONTRACT: {len(unmatched)} labels have no spreadsheet row: '
              f'{unmatched[:5]}')
    if orphan_rows:
        print(f'  CONTRACT: {len(orphan_rows)} spreadsheet rows have no bvh: '
              f'{orphan_rows[:5]}')
    if not partial:
        if len(by_label) != config['expected']['labels']:
            print(f'  CONTRACT: expected {config["expected"]["labels"]} labels, '
                  f'found {len(by_label)}')
        if len(clips) != config['expected']['takes']:
            print(f'  CONTRACT: expected {config["expected"]["takes"]} takes, '
                  f'found {len(clips)}')
    print(f'  screening took {time.time() - started:.1f}s')

    out_root = Path(config['output'])
    pending = pending_groups(dict(sorted(by_label.items())), out_root, args.force)
    if not pending:
        out_root.mkdir(parents=True, exist_ok=True)
        summary = seg_summary(out_root, config, resummarise=True)
        (out_root / 'dataset.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('Nothing to build — every requested label is already present '
              '(--force to redo).')
        t = summary['totals']
        print(f'  tree: {t["labels"]} labels, {t["takes"]} takes, '
              f'{t["hours"] * 60:.1f} min, {t["bytes_out"] / 2**20:.1f} MB')
        return 0

    print(f'\nBuilding {len(pending)} labels on {args.workers} workers...')
    results: list[GroupResult] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_label, name, group, config,
                               examples.get(name, [])): name
                   for name, group in pending.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            if result.errors:
                print(f'  {result.group}: {len(result.errors)} ERRORS')
                for error in result.errors:
                    print(f'        {error}')

    out_root.mkdir(parents=True, exist_ok=True)
    # Skipped labels were screened but not submitted this run, so they must
    # not count against what this run's own accounting closes over.
    account(written=sum(r.takes for r in results),
            errors=sum(len(r.errors) for r in results),
            screened=sum(len(group) for group in pending.values()),
            partial=partial)

    summary = seg_summary(out_root, config)
    (out_root / 'dataset.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    totals = summary['totals']
    print(f'\n  {totals["frames"]:,} frames written in '
          f'{(time.time() - started) / 60:.1f} min')
    print(f'  {totals["labels"]} labels, {totals["takes"]} takes, '
          f'{totals["hours"] * 60:.1f} min, {totals["bytes_out"] / 2**20:.1f} MB, '
          f'{totals["labels_with_examples"]} labels with sentences')
    print(f'  wrote {out_root / "dataset.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
