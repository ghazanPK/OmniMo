"""OmniMo provides motion clips, skeletons and processed dataset readers."""

# Single source of the package version for packaging and provenance.
__version__ = '0.4.0a4'
__author__  = 'OmniMo Contributors'

from pathlib import Path

from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Joint, Skeleton
from omnimo.datasets.tree import Dataset, Group, Take, load_dataset

__all__ = [
    'Dataset',
    'Group',
    'Joint',
    'MotionClip',
    'MotionMetadata',
    'Skeleton',
    'Take',
    'load_dataset',
]


def load(path: str | Path) -> MotionClip:
    """Read a native BVH or OmniMo clip without choosing a dataset."""
    from .core.native import load as read
    return read(path)


def demo() -> MotionClip:
    """Generate a short wave on the shared skeleton."""
    from .example import wave
    return wave()


__all__ += ["load", "demo"]
