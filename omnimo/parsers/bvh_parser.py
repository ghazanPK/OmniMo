"""
omnimo/parsers/bvh_parser.py

BvhParser — the half-way house between `_bvh.read_bvh` (which knows the file
format but nothing about datasets) and the concrete dataset parsers (which
know their dataset but should not repeat file handling).

Every BVH-backed dataset parser subclasses this and supplies only a name and
a mapping table. `parse_raw` is implemented once, here.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from omnimo.parsers._bvh import read_bvh
from omnimo.parsers.base import BaseParser, RawMotion


class BvhParser(BaseParser):
    """Base class for any dataset distributed as BVH.

    Subclasses declare:
        DATASET_NAME : str
        SJS_MAPPING  : dict[str, str]      source joint name -> SJS joint name
        HAS_HANDS    : bool                whether the rig has finger joints
        UNIT_SCALE_TO_METRES : float       usually 0.01 (centimetres)

    and nothing else. Example:

        class MyParser(BvhParser):
            DATASET_NAME = 'mine'
            HAS_HANDS    = True
            SJS_MAPPING  = {'Hips': 'Hips', 'Spine': 'Spine', ...}
    """

    SOURCE_BASIS_MIRROR = (-1.0, 1.0, 1.0)
    """BVH is right-handed Y-up; the Unity-derived SJS rig is left-handed.

    Facing +Z, a right-handed character's left side is at +X — which is what
    every BVH file here declares — while Unity puts it at -X. Mirroring X
    converts between the two. Without it, both arms and all thirty finger
    joints retarget reflected through the body while the spine and legs look
    correct, because those are Y-dominant.

    Set to (1.0, 1.0, 1.0) on a subclass whose files are authored left-handed.
    `Visualizer.compare_source_vs_sjs` is the fastest way to tell which you
    have: a wrong setting puts the arms on the wrong sides and nothing else.
    """

    HAS_HANDS: ClassVar[bool] = False
    """Whether this dataset's rig includes finger joints at all.

    Recorded on every clip so that a downstream reader can distinguish
    "the fingers are at T-pose because this dataset has none" from "the
    fingers are at T-pose because the subject held their hands still".
    """

    ON_FRAME_MISMATCH: ClassVar[str] = 'raise'
    """What to do when a file's MOTION block is shorter than its header claims.

    Default `'raise'`: an unexplained disagreement between a file's own header
    and its own contents is corruption until shown otherwise.

    `'truncate'` accepts the real length. Set it per dataset, not globally —
    it is a statement about a corpus you have characterised. BEAT needs it:
    about 15% of its takes over-declare by a second or two at the tail, and
    refusing those would discard a sixth of the corpus. Anything derived from
    the declared frame count must then be recomputed, because the clip really
    is shorter than advertised.
    """

    INCLUDE_END_SITES: ClassVar[bool] = True
    """Whether to materialise BVH ``End Site`` blocks as joints.

    Kept on by default: End Sites are what give a rendered source skeleton its
    fingertips, toe ends and head top, and the source render is the reference
    used to confirm a mapping is right. They never appear in SJS_MAPPING, so
    they cost nothing but a few columns in the source arrays.
    """

    def parse_raw(self, path: Path) -> RawMotion:
        """Read one BVH file into the source skeleton's own space.

        All the format handling — nested hierarchy, per-joint rotation order,
        translation channels, frame rate — lives in `_bvh.read_bvh`. This
        method only attaches dataset-level provenance.
        """
        motion = read_bvh(
            path,
            include_end_sites=self.INCLUDE_END_SITES,
            on_frame_mismatch=self.ON_FRAME_MISMATCH,
        )

        return RawMotion(
            fps=motion.fps,
            source_skeleton=motion.skeleton,
            local_rotations=motion.local_rotations,
            local_translations=motion.local_translations,
            has_hands=self.HAS_HANDS,
            metadata={
                'sequence_id': path.stem,
                # Datasets that encode the subject in the directory layout
                # override this; the file's parent directory is the best
                # available guess in the general case.
                'subject_id': path.parent.name,
            },
        )
