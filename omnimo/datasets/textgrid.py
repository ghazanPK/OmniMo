"""Read Praat long-format IntervalTier data, including silent spans."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# `key = value`, tolerating the file's tabs and variable indentation.
_ASSIGNMENT = re.compile(r'^\s*(\w+)\s*=\s*(.+?)\s*$')

# `intervals [12]:` — the marker that opens an interval block.
_INTERVAL_HEADER = re.compile(r'^\s*intervals\s*\[\d+\]\s*:')

# `item [2]:` — opens a tier block.
_ITEM_HEADER = re.compile(r'^\s*item\s*\[\d+\]\s*:')


@dataclass(frozen=True)
class Interval:
    """One labelled span. `text` is empty for silence."""
    start: float
    end:   float
    text:  str


def read_textgrid(path: str | Path) -> dict[str, list[Interval]]:
    """Read TextGrid interval tiers as a mapping of names to lists of Interval.

    Empty annotations are allowed. Verify the expected tiers before use.
    """
    path = Path(path)
    # errors='replace' rather than strict: a single bad byte in a transcript
    # should not cost the whole take's alignment.
    text = path.read_text(encoding='utf-8', errors='replace')

    tiers:        dict[str, list[Interval]] = {}
    tier_name:    str | None = None
    tier_class:   str | None = None
    in_interval:  bool = False
    pending:      dict[str, object] = {}

    def flush() -> None:
        """Commit a completed interval to the current tier."""
        if not in_interval or tier_name is None:
            return
        if {'xmin', 'xmax', 'text'} <= pending.keys():
            tiers[tier_name].append(
                Interval(float(pending['xmin']),        # type: ignore[arg-type]
                         float(pending['xmax']),        # type: ignore[arg-type]
                         str(pending['text']))
            )

    for line in text.splitlines():
        if _ITEM_HEADER.match(line):
            # A new tier begins; whatever interval was open belongs to the old.
            flush()
            in_interval = False
            pending = {}
            tier_name = None
            tier_class = None
            continue

        if _INTERVAL_HEADER.match(line):
            flush()
            in_interval = True
            pending = {}
            continue

        match = _ASSIGNMENT.match(line)
        if not match:
            continue
        key, raw = match.group(1), match.group(2)

        if not in_interval:
            if key == 'class':
                tier_class = _unquote(raw)
            elif key == 'name':
                # Only register the tier once its class is known to be usable.
                tier_name = _unquote(raw)
                if tier_class == 'IntervalTier':
                    tiers.setdefault(tier_name, [])
                else:
                    tier_name = None
            continue

        # Inside an interval block.
        if key in ('xmin', 'xmax'):
            pending[key] = raw
        elif key == 'text':
            pending['text'] = _unquote(raw)

    flush()
    return tiers


def _unquote(value: str) -> str:
    """Strip the surrounding quotes Praat writes, and unescape doubled quotes.

    Praat escapes a literal `"` inside a quoted string by doubling it, which
    is why this is not simply `strip('"')` — that would also eat a legitimate
    quote character at the end of a transcript token.
    """
    value = value.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    return value.replace('""', '"')
