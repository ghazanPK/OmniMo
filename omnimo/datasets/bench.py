"""Measure per-stage timing, frame counts and throughput for local builds."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Stage:
    name:    str
    seconds: float = 0.0
    calls:   int   = 0
    counters: dict[str, float] = field(default_factory=dict)


class Benchmark:
    """Accumulates per-stage time and throughput counters.

    Example
    -------
    >>> bench = Benchmark()
    >>> with bench('parse', frames=6840, bytes=15_291_574):
    ...     clip = parser.parse(path)
    >>> bench.report()
    """

    def __init__(self) -> None:
        self.stages: dict[str, Stage] = {}
        self._started = time.perf_counter()

    @contextmanager
    def __call__(self, name: str, **counters: float) -> Iterator[None]:
        """Time a block and attribute `counters` of work to it."""
        stage = self.stages.setdefault(name, Stage(name))
        start = time.perf_counter()
        try:
            yield
        finally:
            stage.seconds += time.perf_counter() - start
            stage.calls   += 1
            for key, value in counters.items():
                stage.counters[key] = stage.counters.get(key, 0.0) + value

    def add(self, name: str, **counters: float) -> None:
        """Attribute work to a stage without timing it."""
        stage = self.stages.setdefault(name, Stage(name))
        for key, value in counters.items():
            stage.counters[key] = stage.counters.get(key, 0.0) + value

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self._started

    def merge(self, other: Benchmark) -> None:
        """Fold another Benchmark in, for results returned by worker processes."""
        for name, stage in other.stages.items():
            mine = self.stages.setdefault(name, Stage(name))
            mine.seconds += stage.seconds
            mine.calls   += stage.calls
            for key, value in stage.counters.items():
                mine.counters[key] = mine.counters.get(key, 0.0) + value

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            'wall_seconds': round(self.elapsed, 3),
            'stages': {
                name: {
                    'seconds': round(s.seconds, 3),
                    'calls': s.calls,
                    **{k: round(v, 3) for k, v in s.counters.items()},
                }
                for name, s in sorted(
                    self.stages.items(), key=lambda kv: -kv[1].seconds
                )
            },
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding='utf-8')
        return path

    def report(self, total_wall: float | None = None) -> str:
        """A table of where the time went.

        `total_wall` lets a parallel run report true elapsed time rather than
        the sum of per-worker timings, which exceeds it by the worker count.
        """
        wall  = total_wall if total_wall is not None else self.elapsed
        busy  = sum(s.seconds for s in self.stages.values())
        lines = [
            f'{"stage":<22}{"seconds":>10}{"share":>8}{"calls":>8}'
            f'{"frames/s":>12}{"MB/s":>10}'
        ]
        for stage in sorted(self.stages.values(), key=lambda s: -s.seconds):
            share  = stage.seconds / busy * 100 if busy else 0.0
            frames = stage.counters.get('frames', 0.0)
            mbytes = stage.counters.get('bytes', 0.0) / 1e6
            fps    = f'{frames / stage.seconds:,.0f}' if stage.seconds and frames else '-'
            mbps   = f'{mbytes / stage.seconds:,.1f}' if stage.seconds and mbytes else '-'
            lines.append(
                f'{stage.name:<22}{stage.seconds:>10.1f}{share:>7.1f}%'
                f'{stage.calls:>8}{fps:>12}{mbps:>10}'
            )
        lines.append(f'{"":<22}{"-" * 46}')
        lines.append(f'{"wall clock":<22}{wall:>10.1f}')
        if busy > wall * 1.05:
            lines.append(f'{"(summed worker time":<22}{busy:>10.1f}  '
                         f'= {busy / wall:.1f}x wall, i.e. parallel speedup)')
        return '\n'.join(lines)
