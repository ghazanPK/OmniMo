"""Parse the GENEA release of BEAT on the Talking With Hands rig."""

from __future__ import annotations

from omnimo.parsers.datasets.twh import TWHParser


class BEATGeneaParser(TWHParser):
    """Parser for the GENEA re-release of BEAT (BVH, Talking-With-Hands rig)."""

    DATASET_NAME = 'beat_genea'
    ROOT_RETARGET = False
    ROOT_ORIGIN = None
    HAS_HANDS    = True
    # Same names, different rest geometry; TWH's endpoint policy is not inherited.
    FOOT_DIRECTION_ENDPOINTS = {}
    # Same names are not evidence of the TWH source frame convention.
    ANATOMICAL_HINGE_AXES = {}
    PALM_FRAME_HANDS = frozenset()
    FINGER_DIRECTION_HANDS = frozenset()

    # SJS_MAPPING, HAS_HANDS, UNIT_SCALE_TO_METRES and SOURCE_BASIS_MIRROR are
    # all inherited: the joint set is identical to TWH and the files are
    # right-handed centimetre BVH like every other rig here.
