"""Read AMASS SMPL-X stage II motion using the supplied body model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from omnimo.parsers._retarget import LIMB_DIRECTION_JOINTS
from omnimo.parsers.base import RawMotion
from omnimo.parsers.smplx_parser import SmplxParser

# AMASS's world frame -> SJS/BEAT2/Embody-3D's, measured rather than assumed
# -- see the module docstring for the cross-pipeline evidence. R_x(-90 deg):
# (x, y, z) -> (x, z, -y). Applied to the root only; FK composition carries it
# through every descendant joint at every frame exactly, not approximately.
_WORLD_UP_FIX = np.array([
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)


class AmassParser(SmplxParser):
    """Parser for AMASS (SMPL-X).

    Otherwise a thin subclass, like BEAT2Parser -- every file already has
    exactly the shape the format layer (`SmplxParser.parse_raw`) reads. The
    one thing it adds is `_WORLD_UP_FIX`; see the module docstring for why.
    """

    DATASET_NAME = 'amass'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'world-floor'
    FINGER_DIRECTION_HANDS = frozenset({'LeftHand', 'RightHand'})
    BODY_DIRECTION_JOINTS = LIMB_DIRECTION_JOINTS  # calibrated from this take's betas.

    def parse_raw(self, path: Path) -> RawMotion:
        raw = super().parse_raw(path)

        # Left-multiplying only the root's own rotation and translation is
        # exact, not an approximation of rotating every joint -- see the
        # module docstring's FK-composition argument. Every other joint's
        # local rotation/translation (rest offsets, or -- there are none
        # here -- animated child channels) is untouched.
        raw.local_rotations[:, 0] = _WORLD_UP_FIX @ raw.local_rotations[:, 0]
        raw.local_translations[:, 0] = (
            raw.local_translations[:, 0] @ _WORLD_UP_FIX.T
        )
        return raw
