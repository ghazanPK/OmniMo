"""Shared utilities for building and reading processed motion trees."""

from omnimo.datasets.audio import WavInfo, wav_info
from omnimo.datasets.bench import Benchmark
from omnimo.datasets.intervals import convert_spans, seconds_to_frames
from omnimo.datasets.textgrid import Interval, read_textgrid
from omnimo.datasets.tree import (
    Dataset,
    Group,
    ProvenanceWarning,
    Take,
    load_dataset,
    mmap_member,
)
from omnimo.datasets.windows import WindowIndex

# `torch_dataset` is deliberately absent: importing it pulls torch, which is an
# optional extra. It is reached through `Dataset.to_torch()`, which imports it
# at the point of use.

__all__ = [
    'Benchmark',
    'Dataset',
    'Group',
    'Interval',
    'ProvenanceWarning',
    'Take',
    'WavInfo',
    'WindowIndex',
    'convert_spans',
    'load_dataset',
    'mmap_member',
    'read_textgrid',
    'seconds_to_frames',
    'wav_info',
]
