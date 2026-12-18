"""KIT-ML MMM body mapping; an explicit external reference model is required.

Dense model fingers and static clavicle channels are not observed in the
released 44 DOFs. Physical source/SJS, independent C3D/AMASS and character
pilots accepted the arms-down arm fit; no extra limb calibration is needed.
"""

from pathlib import Path

import numpy as np

from omnimo.core.skeleton import Skeleton
from omnimo.parsers.base import BaseParser, RawMotion
from omnimo.parsers.c3d_clock import read_c3d_clock
from omnimo.parsers.mmm import read_mmm


class KitMmmParser(BaseParser):
    DATASET_NAME = "kit_mmm"
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'world-floor'
    UNIT_SCALE_TO_METRES = 1.0
    SOURCE_BASIS_MIRROR = (-1.0, 1.0, 1.0)
    FIT_SUBTREES = frozenset({"arm"})
    BODY_DIRECTION_JOINTS = frozenset()
    SJS_MAPPING = {
        "root_joint": "Hips",
        "BPy_joint": "Spine",
        "BTy_joint": "UpperChest",
        "BLNy_joint": "Neck",
        "BUNy_joint": "Head",
        "LSCy_joint": "LeftShoulder",
        "LSy_joint": "LeftUpperArm",
        "LEz_joint": "LeftLowerArm",
        "LWy_joint": "LeftHand",
        "RSCy_joint": "RightShoulder",
        "RSy_joint": "RightUpperArm",
        "REz_joint": "RightLowerArm",
        "RWy_joint": "RightHand",
        "LHy_joint": "LeftUpperLeg",
        "LKx_joint": "LeftLowerLeg",
        "LAy_joint": "LeftFoot",
        "LFx_joint": "LeftToes",
        "RHy_joint": "RightUpperLeg",
        "RKx_joint": "RightLowerLeg",
        "RAy_joint": "RightFoot",
        "RFx_joint": "RightToes",
    }

    def __init__(self, model_path: str | Path, *args, **kwargs) -> None:
        self.model_path = Path(model_path).resolve()
        super().__init__(*args, **kwargs)

    def _cache_dependencies(self, source: Path) -> dict[str, Path]:
        return {
            **super()._cache_dependencies(source),
            "mmm_model": self.model_path,
            "c3d_clock": self.resolve_clock_path(source),
        }

    @staticmethod
    def resolve_clock_path(source: Path) -> Path:
        if not source.name.endswith("_mmm.xml"):
            raise ValueError("KIT-ML filename must end in _mmm.xml")
        return source.with_name(source.name.removesuffix("_mmm.xml") + "_raw.c3d")

    def parse_raw(self, path: Path) -> RawMotion:
        clock = read_c3d_clock(self.resolve_clock_path(path))
        raw = read_mmm(path, self.model_path, source_clock=clock)
        observed = raw.metadata["observed_dofs"]
        if len(observed) != 44:
            raise ValueError("KIT-ML release must provide exactly 44 observed MMM DOFs")
        required = {"BP", "BT", "BLN", "BUN", "LS", "RS", "LH", "RH", "LA", "RA"}
        expected = {prefix + axis + "_joint" for prefix in required for axis in "xyz"}
        expected |= {
            side + joint + "_joint"
            for side in ("L", "R")
            for joint in ("Ex", "Ez", "Wx", "Wy", "Kx", "Fx", "Mrot")
        }
        if set(observed) != expected:
            raise ValueError("KIT-ML observed MMM DOF names differ from the audited release")
        missing = set(self.SJS_MAPPING) - set(raw.source_skeleton.joints)
        if missing:
            raise ValueError(f"KIT-ML reference model lacks mapped nodes: {sorted(missing)}")
        # Proper change of basis: old Z -> Y, old Y -> Z, old X -> -X.
        # The usual source-to-SJS X reflection then restores left at -X.
        basis = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        skeleton = raw.source_skeleton
        raw.source_skeleton = Skeleton.from_hierarchy(
            [
                (j.name, j.parent.name if j.parent else None, basis @ j.offset)
                for j in skeleton.joint_list
            ],
            source_file=self.model_path,
        )
        raw.local_rotations = basis @ raw.local_rotations @ basis.T
        raw.local_translations = raw.local_translations @ basis.T
        raw.metadata["original_rest_frames"] = raw.metadata.pop("rest_frames")
        raw.metadata["source_basis_from_mmm"] = basis.tolist()
        raw.metadata["observation_note"] = (
            "Body model fit; dense fingers and clavicle channels absent"
        )
        return raw
