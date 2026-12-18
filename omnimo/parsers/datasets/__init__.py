"""
omnimo.parsers.datasets

One module per supported dataset. Each supplies a parser class whose only
real content is a SJS_MAPPING table; all file handling is inherited from
`omnimo.parsers.bvh_parser.BvhParser`, or from
`omnimo.parsers.smplx_parser.SmplxParser` for the SMPL-X corpora.

The `PARSERS` registry below maps dataset names to their classes, so tools
can dispatch on a name without importing each module by hand.
"""

from __future__ import annotations

from collections.abc import Callable
from omnimo.parsers.base import BaseParser

from omnimo.parsers.datasets.amass import AmassParser
from omnimo.parsers.datasets.audio2photoreal import Audio2PhotorealParser
from omnimo.parsers.datasets.bandai import BandaiParser
from omnimo.parsers.datasets.beat import BEATParser
from omnimo.parsers.datasets.beat2 import BEAT2Parser
from omnimo.parsers.datasets.beat_genea import BEATGeneaParser
from omnimo.parsers.datasets.cmu import CMUParser
from omnimo.parsers.datasets.embody3d import Embody3DParser
from omnimo.parsers.datasets.finedance import FineDanceParser
from omnimo.parsers.datasets.kit_mmm import KitMmmParser
from omnimo.parsers.datasets.lafan1 import Lafan1Parser
from omnimo.parsers.datasets.mpi_embm import MPIEmbmParser
from omnimo.parsers.datasets.pymo import PyMOParser
from omnimo.parsers.datasets.seamless import SeamlessParser
from omnimo.parsers.datasets.seg import SeGParser
from omnimo.parsers.datasets.style100 import Style100Parser
from omnimo.parsers.datasets.trinity import TrinityParser
from omnimo.parsers.datasets.twh import TWHParser
from omnimo.parsers.datasets.zeggs import ZeggsParser

PARSERS: dict[str, Callable[..., BaseParser]] = {
    cls.DATASET_NAME: cls
    for cls in (
        AmassParser, Audio2PhotorealParser, BandaiParser, BEATParser,
        BEAT2Parser, BEATGeneaParser, CMUParser, Embody3DParser,
        FineDanceParser, KitMmmParser, Lafan1Parser, MPIEmbmParser, PyMOParser,
        SeamlessParser, SeGParser, Style100Parser, TrinityParser, TWHParser,
        ZeggsParser,
    )
}

__all__ = [
    'PARSERS',
    'AmassParser',
    'Audio2PhotorealParser',
    'BandaiParser',
    'BEATParser',
    'BEAT2Parser',
    'BEATGeneaParser',
    'CMUParser',
    'Embody3DParser',
    'FineDanceParser',
    'KitMmmParser',
    'Lafan1Parser',
    'MPIEmbmParser',
    'PyMOParser',
    'SeamlessParser',
    'SeGParser',
    'Style100Parser',
    'TrinityParser',
    'TWHParser',
    'ZeggsParser',
]
