"""BEAT2 SMPL-X motion parser."""

from __future__ import annotations

from omnimo.parsers._retarget import LIMB_DIRECTION_JOINTS
from omnimo.parsers.smplx_parser import SmplxParser


class BEAT2Parser(SmplxParser):
    """Parser for BEAT2 (SMPL-X)."""

    DATASET_NAME = 'beat2'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'world-floor'
    FINGER_DIRECTION_HANDS = frozenset({'LeftHand', 'RightHand'})
    BODY_DIRECTION_JOINTS = LIMB_DIRECTION_JOINTS  # validated per-subject rest.
