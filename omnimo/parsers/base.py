"""Common parser API for raw motion, source clips, SJS retargeting and caching."""

from __future__ import annotations

import os
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar
from zipfile import BadZipFile

import numpy as np

from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.parsers._hand_frames import FingerEndpoint, calibrate_hand_directions
from omnimo.parsers._orientation import rig_turn, turn_skeleton, turn_world_rotations
from omnimo.parsers._retarget import (
    anchor_spine_roll,
    calibrate_anatomical_frames,
    calibrate_body_directions,
    calibrate_foot_endpoints,
    calibrate_palm_frames,
    rest_alignment_rotations,
)
from omnimo.parsers._root_reference import neutral_leg_heights
from omnimo.pipeline.root import RootReference, retarget_root
from omnimo.provenance import build_stamp

# ---------------------------------------------------------------------------
# RawMotion  —  intermediate form, lives only between parse_raw() and _to_clip()
# ---------------------------------------------------------------------------

@dataclass
class RawMotion:
    """Motion in the source dataset's own skeleton and its own units.

    Produced by `parse_raw()`, consumed by `BaseParser._to_clip()`.

    Arrays are indexed by `source_skeleton`, so joint `k` of the source rig
    lives at `local_rotations[:, source_skeleton.joint(name).index]`. Holding
    one contiguous (T, J, 3, 3) array rather than a dict of J separate
    (T, 3, 3) arrays matters at this size: the largest source file here is
    38,254 frames x 83 joints, where the dict form would mean 83 scattered
    allocations and 83 separate passes over memory for every operation.
    """

    fps: float

    source_skeleton: Skeleton
    """The dataset's own joint hierarchy, exactly as declared in the file."""

    local_rotations: np.ndarray
    """(T, J_src, 3, 3) float32 — each joint's rotation relative to its parent.

    Parsers must convert whatever the file stores (Euler angles in some
    per-joint channel order, axis-angle, quaternions) into rotation matrices
    before constructing a RawMotion, so nothing downstream ever has to ask
    what convention a given dataset used.
    """

    local_translations: np.ndarray
    """(T, J_src, 3) float32 — each joint's translation relative to its parent.

    Usually the static rest offset repeated across frames, with the root row
    replaced by the animated root trajectory. Datasets that animate
    translation on every joint (Talking-With-Hands does) fill this in fully.
    """

    has_hands: bool = False
    """Whether the source actually contains finger joints.

    Recorded rather than inferred, because "no finger joints in the mapping"
    and "finger joints present but deliberately dropped" need to be
    distinguishable when reading the metadata later.
    """

    metadata: dict[str, Any] = field(default_factory=dict)
    """Dataset-specific provenance. Recognised keys: 'subject_id', 'sequence_id'."""

    def __post_init__(self) -> None:
        """Fail loudly on shape mismatches, at the point they are introduced.

        A parser that returns arrays inconsistent with its own skeleton
        otherwise produces a clip that looks structurally fine and is
        silently scrambled across joints.
        """
        J = len(self.source_skeleton)
        if self.local_rotations.shape[1:] != (J, 3, 3):
            raise ValueError(
                f'{type(self).__name__}: local_rotations has shape '
                f'{self.local_rotations.shape}, expected (T, {J}, 3, 3) to match '
                f'source_skeleton ({J} joints).'
            )
        if self.local_translations.shape[1:] != (J, 3):
            raise ValueError(
                f'{type(self).__name__}: local_translations has shape '
                f'{self.local_translations.shape}, expected (T, {J}, 3) to match '
                f'source_skeleton ({J} joints).'
            )
        if self.local_rotations.shape[0] != self.local_translations.shape[0]:
            raise ValueError(
                f'Frame count mismatch: local_rotations has '
                f'{self.local_rotations.shape[0]} frames but local_translations has '
                f'{self.local_translations.shape[0]}.'
            )

    @property
    def num_frames(self) -> int:
        return self.local_rotations.shape[0]


# ---------------------------------------------------------------------------
# BaseParser
# ---------------------------------------------------------------------------

class BaseParser(ABC):
    """Abstract base class for all OmniMo dataset parsers.

    Subclasses declare `DATASET_NAME` and `SJS_MAPPING`, and implement
    `parse_raw()`. The base class handles FK, SJS retargeting, defaults for
    unmapped joints, parallel directory loading and `.omni` caching.

    Parameters
    ----------
    bone_length_normalize : bool
        Normalize bone lengths to the reference skeleton. Default False so
        the parser preserves the source data as-is; prefer enabling this in
        the Pipeline via `BoneLengthNormalizer`, where it is visible in the
        pipeline definition rather than hidden in parser construction.

    reference_skeleton : str | Path
        Reference skeleton YAML used when `bone_length_normalize=True`.

    cache : bool
        Cache parsed clips as `.omni` files and reuse them on later loads.
        Default False.

    cache_dir : Path | None
        Where to write cache files. None puts them beside the source files.

    align_rest_pose : bool
        Correct for the source and SJS rigs resting their bones along
        different local axes. Default True.

        This matters when a rig is authored bone-along-X while SJS runs its
        spine along +Y — Talking-With-Hands is such a rig, and without the
        correction its retargeted spine lands 149 degrees out. Rigs that
        already agree with SJS get an identity correction and are unchanged.

        Set False to see the raw uncorrected transfer, which is occasionally
        useful when diagnosing a mapping.
    """

    DATASET_NAME: ClassVar[str]
    SJS_MAPPING:  ClassVar[dict[str, str]]

    SOURCE_BASIS_MIRROR: ClassVar[tuple[float, float, float]] = (1.0, 1.0, 1.0)
    """Per-axis signs converting the source coordinate basis into the SJS one.

    ``(1, 1, 1)`` means the two agree and nothing is done. ``(-1, 1, 1)``
    mirrors X, which is what every BVH dataset here needs.

    Why a mirror is needed at all
    -----------------------------
    BVH is right-handed and Y-up. A character facing +Z therefore has its left
    side at **+X** — and indeed every source file here puts the left arm at a
    positive X offset (BEAT: ``LeftArm`` at +19.4) and the right arm at a
    negative one.

    The Unity Humanoid rig that SJS is modelled on is **left-handed**: facing
    +Z, the character's left is at **-X**. `unity_humanoid.yaml` follows that,
    putting ``LeftUpperArm`` at -0.12.

    Retargeting between the two without a conversion leaves every X-dominant
    bone pointing the wrong way: both arms and all thirty finger joints end up
    reflected through the body, while the spine and lower legs — which are
    Y-dominant — look perfectly fine. The result is a skeleton that passes
    every shape, coverage and orthonormality check and is still wrong.

    How the conversion is applied
    -----------------------------
    With ``M = diag(signs)``, a position maps as ``p' = M p`` and a rotation
    as ``R' = M R M`` (``M`` is its own inverse). ``det(M R M) = det(M)^2
    det(R) = det(R)``, so a proper rotation stays proper and no reflection
    leaks into the rotation data.

    Mirroring the motion into a mirrored skeleton definition is a no-op on
    what the character actually does: left stays left. It is only the numeric
    basis that changes.
    """

    FIT_SUBTREES: ClassVar[frozenset[str]] = frozenset()
    """SJS subtrees -- `arm`, `leg` -- that keep their rest-alignment fit even
    when the source's declared rest is a stance.

    A stance rig gets Q = I (`rest_pose_is_a_stance`), which is exact when its
    rest is the pose SJS rests in; anything a fit found there would be
    template shape, and the stance check keeps that out of the local rotations. the subtree test keeps
    a subtree fitted when its rest is collapsed, which the rest pose shows.
    This is for the case it cannot show: a limb that stands correctly but
    rests in another pose. Audio2Photoreal's bind pose holds both arms 35.9
    degrees below horizontal, and Q = I there would put every arm about 36
    degrees high on every frame. MPI-EMBM's arms-down rest needs the same
    explicit arm fit, including its inherited wrist frame. Empty on
    parsers whose rest does not justify this separate subtree policy.
    """

    BODY_DIRECTION_JOINTS: ClassVar[frozenset[str]] = frozenset()
    """Dataset-validated single-child body parents, empty by default.

    A standing source rest need not point along SJS's anatomical bone axes.
    These explicit parents receive a shortest-swing correction after the legacy
    fit. Hands, branch fans and unselected frames keep their original Q.
    """

    SPINE_ROLL_JOINTS: ClassVar[frozenset[str]] = frozenset()
    """Validated intermediate spine frames anchored to the downstream chest.

    Empty by default. This resolves only the unmeasured axial degree of a
    single-child fit; it preserves the existing fitted outgoing direction.
    """

    FOOT_DIRECTION_ENDPOINTS: ClassVar[dict[str, str]] = {}
    """Dataset-validated Foot -> source End Site directions; empty by default.

    These static endpoints calibrate the foot frame without declaring captured
    toe channels. Body calibration and other dataset policies remain separate.
    """

    ANATOMICAL_HINGE_AXES: ClassVar[dict[str, tuple[float, float, float]]] = {}
    """Validated upper/lower limb axes in mirrored source bone-local frames.

    Empty by default. Resolve static axial ambiguity while preserving fitted
    outgoing directions; never estimate these axes from motion-angle medians.
    """

    ANATOMICAL_FOOT_AXES: ClassVar[dict[str, tuple[float, float, float]]] = {}
    """Validated foot bend-plane axes, separate from knee axes and grounding.

    Empty by default. Feet need their own frame after shin calibration to avoid
    compensating ankle half-turns. This does not infer absent toe channels.
    """

    FINGER_DIRECTION_HANDS: ClassVar[frozenset[str]] = frozenset()
    """Explicitly accepted source palm/phalanx direction policies; empty by default."""

    ROOT_RETARGET: ClassVar[bool] = False
    ROOT_ORIGIN: ClassVar[str | None] = None
    """Declared input-origin profile for canonical root retargeting."""

    PALM_FRAME_HANDS: ClassVar[frozenset[str]] = frozenset()
    """Explicit palm-landmark policy, disabled until dataset mesh acceptance."""

    UNIT_SCALE_TO_METRES: ClassVar[float] = 0.01
    """Multiply source translations by this to get metres.

    The SJS skeleton is defined in metres (a 0.1 m lower-spine bone), while
    motion capture files are almost always authored in centimetres — every
    BVH file in this repository declares hip heights around 90-100, not 0.9-1.0.
    Without the conversion the retargeted root trajectory would be 100x too
    large and the character would be flung far outside its own skeleton.

    Declared per parser rather than sniffed from the data, because guessing
    units from magnitudes fails silently on the cases that matter: a seated
    capture and a metre-scale capture produce similar-looking numbers.
    Override to 1.0 for a dataset already authored in metres.
    """

    def __init__(
        self,
        bone_length_normalize: bool = False,
        reference_skeleton:    str | Path = 'unity_mannequin',
        cache:                 bool = False,
        cache_dir:             Path | None = None,
        align_rest_pose:       bool = True,
        root_origin:           str | None = None,
    ) -> None:
        self.bone_length_normalize = bone_length_normalize
        self.reference_skeleton    = reference_skeleton
        self.cache                 = cache
        self.cache_dir             = cache_dir
        self.align_rest_pose       = align_rest_pose
        self._root_origin_override = root_origin
        if root_origin is not None:
            if root_origin not in {'world-floor', 'pelvis-relative',
                                   'declared-bind', 'unresolved-ground'}:
                raise ValueError(f'Unsupported declared root origin: {root_origin}')

        # The SJS skeleton is identical for every clip this parser produces,
        # so it is loaded once here rather than per file.
        self._sjs: Skeleton = Skeleton.from_yaml(_sjs_yaml_path())

        self._validate_mapping()

    # ------------------------------------------------------------------
    # Must implement
    # ------------------------------------------------------------------

    @abstractmethod
    def parse_raw(self, path: Path) -> RawMotion:
        """Read one source file and return its motion in the source skeleton.

        Responsibilities of the subclass:
          - Open and decode the file format
          - Build the source `Skeleton` from the file's own hierarchy
          - Convert rotations to (T, J, 3, 3) rotation matrices
          - Set `has_hands` and populate `metadata`

        Explicitly *not* the subclass's job: forward kinematics, renaming
        joints to SJS names, filling unmapped joints, unit conversion.
        """
        ...

    # ------------------------------------------------------------------
    # Mapping validation
    # ------------------------------------------------------------------

    def _validate_mapping(self) -> None:
        """Check SJS_MAPPING targets real SJS joints, at construction time.

        A typo like 'LeftUpperarm' would otherwise raise a KeyError deep
        inside the first parse, or — worse, if the name happens to collide
        with another valid joint — quietly drive the wrong limb. Checking
        once up front turns that into an immediate, readable error.
        """
        mapping = getattr(type(self), 'SJS_MAPPING', None)
        if mapping is None:
            raise TypeError(
                f'{type(self).__name__} must declare a SJS_MAPPING class attribute.'
            )

        unknown = sorted(set(mapping.values()) - set(self._sjs.joints))
        if unknown:
            raise ValueError(
                f'{type(self).__name__}.SJS_MAPPING targets joints that do not exist '
                f'in the Shared Joint Space: {unknown}. '
                f'Valid names are defined in omnimo/sjs/unity_humanoid.yaml.'
            )

        # Two source joints driving one SJS joint is almost always a copy-paste
        # slip, and the second silently overwrites the first.
        targets = list(mapping.values())
        duplicated = sorted({t for t in targets if targets.count(t) > 1})
        if duplicated:
            raise ValueError(
                f'{type(self).__name__}.SJS_MAPPING maps multiple source joints onto '
                f'the same SJS joint(s): {duplicated}. Each SJS joint may be driven '
                f'by at most one source joint.'
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, path: str | Path) -> MotionClip:
        """Parse a single file and return a MotionClip in SJS space.

        Checks the `.omni` cache first when `cache=True`.

        Example
        -------
        >>> parser = BEATParser()
        >>> parser.parse('data/example.bvh')
        """
        path = Path(path)

        if self.cache and self._cache_path(path).resolve() == path.resolve():
            raise ValueError('Parser cache would overwrite its source; choose a separate cache_dir')
        context = self._cache_context(path) if self.cache else None
        if self.cache:
            cached = self._cache_load(path, context)
            if cached is not None:
                return cached

        raw  = self.parse_raw(path)
        clip = self._to_clip(raw, source_path=path)

        if self.cache and self._cache_context(path) == context:
            self._cache_save(clip, path, context)

        return clip

    def parse_with_source(self, path: str | Path) -> tuple[MotionClip, MotionClip]:
        """Parse a file and return both the SJS clip and the source-skeleton clip.

        Returns
        -------
        (sjs_clip, source_clip)
            `sjs_clip` is what pipelines consume. `source_clip` carries the
            dataset's own skeleton and its own units, for verification.

        This deliberately bypasses the `.omni` cache: `.omni` stores only the
        SJS clip, and a cache hit could not produce the source side.

        Example
        -------
        >>> sjs, src = BEATParser().parse_with_source('data/example.bvh')
        >>> Visualizer.compare_source_vs_sjs(src, sjs)
        """
        path = Path(path)
        raw  = self.parse_raw(path)
        return (
            self._to_clip(raw, source_path=path),
            self._to_source_clip(raw, source_path=path),
        )

    def parse_directory(
        self,
        directory: str | Path,
        pattern:   str  = '*',
        recursive: bool = False,
        workers:   int  = -1,
        on_error:  str  = 'collect',   # 'collect' | 'raise' | 'skip'
    ) -> tuple[list[MotionClip], list[tuple[Path, Exception]]]:
        """Parse every matching file in a directory, in parallel.

        Returns
        -------
        clips  : successfully parsed MotionClips
        errors : (path, exception) for each file that failed

        Parameters
        ----------
        workers : parallel worker processes.
                  -1 = cpu_count - 1 (leaves one core for the OS)
                   1 = single-process, which keeps tracebacks intact and is
                       what you want when a parser is misbehaving.
        on_error : 'collect' -> failures accumulate in the errors list
                   'raise'   -> first failure propagates immediately
                   'skip'    -> failures are dropped silently

        Notes
        -----
        Processes rather than threads: parsing is dominated by decoding text
        and by numpy work that spends much of its time holding the GIL, so
        threads would serialise. The cost is that each worker re-imports
        numpy and re-pickles the parser, which is why this is worth using per
        *directory* and not per file.
        """
        directory = Path(directory)
        glob      = directory.rglob if recursive else directory.glob
        paths     = sorted(glob(pattern))

        if not paths:
            raise FileNotFoundError(f'No files matching {pattern!r} in {directory}')

        if on_error not in ('collect', 'raise', 'skip'):
            raise ValueError(
                f"on_error must be 'collect', 'raise' or 'skip', got {on_error!r}"
            )

        n_workers = (os.cpu_count() or 2) - 1 if workers == -1 else workers
        # Never spin up more workers than there is work for them to do.
        n_workers = max(1, min(n_workers, len(paths)))

        clips:  list[MotionClip] = []
        errors: list[tuple[Path, Exception]] = []

        if n_workers == 1:
            for p in paths:
                try:
                    clips.append(self.parse(p))
                except Exception as e:
                    if on_error == 'raise':
                        raise
                    if on_error == 'collect':
                        errors.append((p, e))
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(self.parse, p): p for p in paths}
                for future in as_completed(futures):
                    p = futures[future]
                    try:
                        clips.append(future.result())
                    except Exception as e:
                        if on_error == 'raise':
                            raise
                        if on_error == 'collect':
                            errors.append((p, e))

            # as_completed yields in finish order, which varies run to run.
            # Sort so that repeated runs produce identically ordered datasets —
            # otherwise train/val splits taken by index are not reproducible.
            clips.sort(key=lambda c: str(c.metadata.source_path))

        return clips, errors

    def stream_directory(
        self,
        directory: str | Path,
        pattern:   str  = '*',
        recursive: bool = False,
    ) -> Iterator[MotionClip]:
        """Lazily parse a directory one file at a time.

        Use when the full dataset does not fit in memory. Failures are warned
        about and skipped rather than raised, so a long streaming job is not
        killed by a single bad file.
        """
        directory = Path(directory)
        glob      = directory.rglob if recursive else directory.glob
        for path in sorted(glob(pattern)):
            try:
                yield self.parse(path)
            except Exception as e:
                warnings.warn(f'Skipping {path}: {e}', stacklevel=2)

    # ------------------------------------------------------------------
    # Internal: RawMotion -> MotionClip
    # ------------------------------------------------------------------

    def _anatomical_hinge_axes(
        self, raw: RawMotion, source_path: Path,
    ) -> dict[str, tuple[float, float, float]]:
        """Declared axes for this source; static policies remain the default."""
        return self.ANATOMICAL_HINGE_AXES

    def _finger_direction_endpoints(
        self, raw: RawMotion, source_path: Path,
    ) -> dict[str, FingerEndpoint]:
        """Optional model endpoints; BVH/Momentum use their declared children."""
        return {}

    def _direction_skeleton(self, source: Skeleton) -> Skeleton:
        """Physical joint-pivot rest geometry; ASF overrides its internal tree."""
        return source

    def _root_reference(
        self, raw: RawMotion, source_path: Path, source: Skeleton,
        mapping: dict[str, str], alignment: np.ndarray,
    ) -> RootReference:
        """Use an explicitly established corpus origin, never infer it from OFFSET=0."""
        origin = self.root_origin
        if origin not in {'world-floor', 'pelvis-relative', 'declared-bind', 'unresolved-ground'}:
            raise ValueError(f'{type(self).__name__}: root floor origin is not established')
        assert self._sjs is not None
        geometry = neutral_leg_heights(
            self._sjs, self._direction_skeleton(source), mapping, alignment,
            self.SOURCE_BASIS_MIRROR, self.UNIT_SCALE_TO_METRES,
            self.FOOT_DIRECTION_ENDPOINTS)
        height = geometry['source_height_metres']
        floor: float | None = None if origin == 'unresolved-ground' else 0.
        if origin == 'pelvis-relative':
            floor = -height
        elif origin == 'declared-bind':
            rig = raw.source_skeleton
            rest, _ = forward_kinematics(
                np.tile(np.eye(3), (1, len(rig), 1, 1)),
                rig.offsets()[None], rig.parent_indices())
            hip_y = rest[0, rig.joint(mapping['Hips']).index, 1]
            floor = hip_y * self.UNIT_SCALE_TO_METRES * self.SOURCE_BASIS_MIRROR[1] - height
        return RootReference(
            height, geometry['target_height_metres'],
            float(floor) if floor is not None else None, source_path.name, origin,
            raw.metadata.get('scene_world'), raw.metadata.get('subject_id'))

    @property
    def root_origin(self) -> str | None:
        """The explicit input profile, including any constructor override."""
        return self._root_origin_override or self.ROOT_ORIGIN

    def _to_source_clip(self, raw: RawMotion, source_path: Path) -> MotionClip:
        """Build a MotionClip in the dataset's own skeleton and units.

        No mapping and no defaults — just FK over exactly what the file said.
        This is the reference against which an SJS mapping is judged.
        """
        world_positions, _ = forward_kinematics(
            raw.local_rotations,
            raw.local_translations,
            raw.source_skeleton.parent_indices(),
        )

        meta = self._build_metadata(raw, source_path)
        meta.tags['skeleton_space'] = 'source'

        return MotionClip(
            skeleton=raw.source_skeleton,
            poses=raw.local_rotations,
            positions=world_positions,
            fps=raw.fps,
            metadata=meta,
        )

    def _to_clip(self, raw: RawMotion, source_path: Path) -> MotionClip:
        """Retarget RawMotion from the source skeleton into SJS space.

        Steps, in order:
          1. Run FK on the *source* skeleton to get its world rotations.
          2. For each mapped SJS joint, re-express its source world rotation
             relative to the source joint driving its nearest mapped SJS
             ancestor.
          3. Carry the root trajectory over, converted to metres.
          4. Run FK over the SJS rest offsets to get world positions.

        Why go via world rotations (step 2)
        -----------------------------------
        The obvious implementation — copy each source joint's *local* rotation
        onto its SJS counterpart — is wrong whenever the two skeletons do not
        agree joint-for-joint, which is every real dataset:

          - BEAT has Spine/Spine1/Spine2/Spine3 where SJS has three spine
            joints, so one source joint has no SJS slot.
          - Talking-With-Hands interposes twist joints (`b_l_arm_twist`)
            between the joints that do map.
          - SeG has no equivalent of SJS `UpperChest` at all.

        A local rotation is defined relative to whatever the source parent
        happened to be. If that parent has no SJS slot, its contribution is
        silently dropped and the limb below it ends up rotated wrongly. Going
        through world space and re-referencing to the nearest *mapped*
        ancestor accumulates every intervening joint automatically:

            R_sjs_local[c] = R_src_world[s_p]^T @ R_src_world[s_c]

        where `s_c` drives SJS joint `c` and `s_p` drives `c`'s nearest mapped
        SJS ancestor. When the skeletons happen to line up one-to-one this
        reduces to exactly the source's local rotation, so the simple case
        costs nothing.

        The same reasoning fixes the root. Talking-With-Hands roots at
        `body_world` and hangs `b_root` (the hips) beneath it, so the global
        trajectory lives on a joint *above* the one that maps to SJS `Hips`.
        Because the SJS root has no parent, its local rotation is its world
        rotation, and taking the source's *world* transform there picks up
        `body_world` and anything else above the hips for free.

        Because step 4 uses the *SJS* offsets rather than the source's, the
        output has standard Unity-mannequin proportions driven by the source
        motion. That is the whole point of a shared joint space: two datasets
        recorded from differently-sized people become directly comparable.
        Source bone lengths are intentionally discarded here.
        """
        sjs      = self._sjs
        src_skel = raw.source_skeleton
        T        = raw.num_frames
        J        = len(sjs)
        hinge_axes = (self._anatomical_hinge_axes(raw, source_path)
                      if self.align_rest_pose else {})
        finger_references: dict[str, dict] = {}

        # Which source joint drives each SJS joint, for joints this file has.
        # The mapping may be a superset covering several dataset variants, so a
        # named joint the file lacks is normal rather than an error.
        sjs_to_src_name: dict[str, str] = {
            sjs_name: source_name
            for source_name, sjs_name in self.SJS_MAPPING.items()
            if source_name in src_skel.joints
        }

        # 1. Source FK. The world rotations are what make the mapping robust
        #    to joints that exist in one skeleton and not the other.
        src_world_pos, src_world_rot = forward_kinematics(
            raw.local_rotations, raw.local_translations, src_skel.parent_indices()
        )

        # 1a. Rig-level rest orientation. A file whose whole rig is turned —
        #     a third of BEAT is, by 180 degrees about the vertical — has to be
        #     put the right way round *before* the per-joint fit in 1c, which
        #     is blind to a turn its bones lie along and resolves one it can
        #     only partly see about an arbitrary axis. Nothing moves: the world
        #     pose is preserved exactly. See _orientation for the measurements.
        if self.align_rest_pose:
            turn = rig_turn(
                sjs_skeleton=sjs,
                source_skeleton=src_skel,
                sjs_to_source=sjs_to_src_name,
                basis_mirror=self.SOURCE_BASIS_MIRROR,
            )
            if turn is not None:
                src_skel      = turn_skeleton(src_skel, turn)
                src_world_rot = turn_world_rotations(src_world_rot, turn)

        # 1b. Convert into the SJS coordinate basis. See SOURCE_BASIS_MIRROR:
        #     BVH is right-handed and Unity is not, so without this every
        #     X-dominant bone is retargeted reflected through the body.
        src_world_pos, src_world_rot = self._to_sjs_basis(src_world_pos, src_world_rot)

        sjs_to_src: dict[str, int] = {
            sjs_name: src_skel.joint(source_name).index
            for sjs_name, source_name in sjs_to_src_name.items()
        }

        if not sjs_to_src:
            raise ValueError(
                f'{type(self).__name__}: none of the {len(self.SJS_MAPPING)} joints in '
                f'SJS_MAPPING were found in {source_path.name}. The source skeleton '
                f'declares: {sorted(src_skel.joints)[:8]}... '
                f'Is this file from the dataset this parser targets?'
            )

        # 1c. Rest-pose alignment. Q[j] absorbs the difference between the
        #     axis a bone rests along in the source rig and in SJS. It is
        #     identity when the two already agree, so datasets whose bone axes
        #     match SJS are unaffected. See _retarget for the derivation.
        if self.align_rest_pose:
            alignment = rest_alignment_rotations(
                sjs_skeleton=sjs,
                source_skeleton=src_skel,
                sjs_to_source=sjs_to_src_name,
                basis_mirror=self.SOURCE_BASIS_MIRROR,
                fit_subtrees=self.FIT_SUBTREES,
            )
            if self.BODY_DIRECTION_JOINTS:
                alignment = calibrate_body_directions(
                    sjs, self._direction_skeleton(src_skel), sjs_to_src_name,
                    alignment, self.BODY_DIRECTION_JOINTS, self.SOURCE_BASIS_MIRROR,
                )
            if self.SPINE_ROLL_JOINTS:
                alignment = anchor_spine_roll(
                    sjs, set(sjs_to_src_name), alignment, self.SPINE_ROLL_JOINTS,
                )
            if self.FOOT_DIRECTION_ENDPOINTS:
                alignment = calibrate_foot_endpoints(
                    sjs, src_skel, sjs_to_src_name, alignment,
                    self.FOOT_DIRECTION_ENDPOINTS, self.SOURCE_BASIS_MIRROR,
                )
            if hinge_axes or self.ANATOMICAL_FOOT_AXES:
                alignment = calibrate_anatomical_frames(
                    sjs, set(sjs_to_src_name), alignment,
                    hinge_axes, self.ANATOMICAL_FOOT_AXES,
                )
            if self.PALM_FRAME_HANDS:
                alignment = calibrate_palm_frames(
                    sjs, src_skel, sjs_to_src_name, alignment,
                    self.PALM_FRAME_HANDS, self.SOURCE_BASIS_MIRROR,
                )
            if self.FINGER_DIRECTION_HANDS and raw.has_hands:
                families = (raw.metadata.get('observation_profile') or {}).get('families', {})
                hands = frozenset(
                    hand for hand in self.FINGER_DIRECTION_HANDS
                    if families.get('fingers_' + ('left' if hand == 'LeftHand' else 'right'),
                                    {}).get('state') != 'absent')
                if hands:
                    alignment, finger_references = calibrate_hand_directions(
                        sjs, src_skel, sjs_to_src_name, alignment, hands,
                        self.SOURCE_BASIS_MIRROR,
                        self._finger_direction_endpoints(raw, source_path),
                    )
        else:
            alignment = np.tile(np.eye(3, dtype=np.float32), (J, 1, 1))

        # 2. Rest pose, then transfer rotations joint by joint.
        #    np.tile over a (1,1,3,3) identity gives (T, J, 3, 3) filled with I,
        #    so any SJS joint this dataset cannot drive stays at T-pose.
        poses = np.tile(np.eye(3, dtype=np.float32), (T, J, 1, 1))
        local_translations = static_offsets_to_translations(sjs.offsets(), T)

        for joint in sjs.joint_list:
            if joint.name not in sjs_to_src:
                continue
            source_index = sjs_to_src[joint.name]
            own_alignment = alignment[joint.index]

            mapped_ancestor = next(
                (a for a in joint.ancestors() if a.name in sjs_to_src), None
            )

            if mapped_ancestor is None:
                # No mapped joint above this one, so it is the effective root
                # of the retargeted subtree: its world rotation *is* its local
                # rotation. For a normal dataset this is SJS Hips.
                #   R_sjs_world[root] = R_src_world[s_root] @ Q[root]
                poses[:, joint.index] = src_world_rot[:, source_index] @ own_alignment
            else:
                parent_world = src_world_rot[:, sjs_to_src[mapped_ancestor.name]]
                parent_alignment = alignment[mapped_ancestor.index]
                # poses[c] = Q[p]^T @ R_src_world[s_p]^T @ R_src_world[s_c] @ Q[c]
                # Transposing the last two axes inverts a rotation matrix,
                # which is why no explicit inverse appears.
                poses[:, joint.index] = (
                    parent_alignment.T
                    @ np.swapaxes(parent_world, -1, -2)
                    @ src_world_rot[:, source_index]
                    @ own_alignment
                )

        # 3. Root trajectory, in metres.
        #    Taken from the source *world* position so that joints above the
        #    mapped root (TWH's `body_world`) still contribute their motion.
        root_source_index = sjs_to_src.get(sjs.root.name)
        if root_source_index is not None:
            local_translations[:, sjs.root.index] = (
                src_world_pos[:, root_source_index] * self.UNIT_SCALE_TO_METRES
            )

        # 4. FK over SJS offsets -> world positions.
        world_positions, _ = forward_kinematics(
            poses, local_translations, sjs.parent_indices()
        )

        if self.bone_length_normalize:
            from omnimo.pipeline.transforms import BoneLengthNormalizer
            normalizer = BoneLengthNormalizer(reference=self.reference_skeleton)
            poses, world_positions = normalizer._normalize_arrays(
                poses, world_positions, sjs
            )

        meta = self._build_metadata(raw, source_path)
        meta.tags['skeleton_space'] = 'sjs'
        meta.tags['mapped_joints']  = sorted(sjs_to_src)
        # Unmapped joints sit at rest (identity). Recording which ones lets a
        # reader tell "T-posed because the dataset had no fingers" apart from
        # "T-posed because the fingers genuinely were not moving".
        meta.tags['unmapped_joints'] = sorted(set(sjs.joints) - set(sjs_to_src))
        if self.align_rest_pose and self.BODY_DIRECTION_JOINTS:
            meta.tags['body_direction_policy'] = {
                'method': 'single-child-swing-v1',
                'parents': sorted(self.BODY_DIRECTION_JOINTS),
            }
        if self.align_rest_pose and self.SPINE_ROLL_JOINTS:
            meta.tags['spine_roll_policy'] = {
                'method': 'downstream-chest-anchor-v1',
                'parents': sorted(self.SPINE_ROLL_JOINTS),
                'outgoing_direction': 'preserved',
            }
        if self.align_rest_pose and self.FOOT_DIRECTION_ENDPOINTS:
            meta.tags['foot_direction_policy'] = {
                'method': 'source-endpoint-swing-v1',
                'endpoints': dict(self.FOOT_DIRECTION_ENDPOINTS),
                'toe_channels': 'not inferred',
            }
        if self.align_rest_pose and (hinge_axes or self.ANATOMICAL_FOOT_AXES):
            meta.tags['anatomical_frame_policy'] = {
                'method': 'declared-hinge-foot-axes-v1',
                'source_basis': 'mirrored bone-local',
                'hinge_axes': _cache_json(hinge_axes),
                'foot_axes': _cache_json(self.ANATOMICAL_FOOT_AXES),
                'outgoing_directions': 'preserved',
                'source_temporal_rotations': 'preserved',
            }

        if finger_references:
            meta.tags['hand_direction_policy'] = {
                'method': 'declared-palm-phalanx-directions-v1',
                'references': finger_references,
                'canonical_knuckle_layout': 'preserved',
                'canonical_distal_axis': 'last-segment-extension',
                'source_temporal_rotations': 'preserved',
                'observed_channels': 'unchanged',
            }

        if self.align_rest_pose and self.PALM_FRAME_HANDS:
            meta.tags['palm_frame_policy'] = {
                'method': 'declared-palm-landmarks-v1',
                'hands': sorted(self.PALM_FRAME_HANDS),
                'landmarks': ['IndexProximal', 'MiddleProximal', 'LittleProximal'],
                'source_temporal_rotations': 'preserved',
            }

        clip = MotionClip(sjs, poses, world_positions, raw.fps, meta)
        if self.ROOT_RETARGET and self.align_rest_pose:
            clip = retarget_root(clip, self._root_reference(
                raw, source_path, src_skel, sjs_to_src_name, alignment))
        return clip

    def _to_sjs_basis(
        self,
        world_positions: np.ndarray,
        world_rotations: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Re-express source world transforms in the SJS coordinate basis.

        Parameters
        ----------
        world_positions : (T, J, 3)
        world_rotations : (T, J, 3, 3)

        Returns
        -------
        The same arrays in the SJS basis, or the inputs untouched when
        `SOURCE_BASIS_MIRROR` is the identity.

        See `SOURCE_BASIS_MIRROR` for why this exists and why `R' = M R M`
        is the right transform for a rotation.
        """
        signs = np.asarray(self.SOURCE_BASIS_MIRROR, dtype=np.float32)
        if np.all(signs == 1.0):
            return world_positions, world_rotations

        mirror = np.diag(signs)                       # (3, 3), symmetric, M = M^-1

        # p' = M p. With positions stored as row vectors, that is p @ M^T,
        # and M is symmetric, so p @ M.
        mirrored_positions = world_positions @ mirror

        # R' = M R M. Broadcasting applies the (3,3) matrices across the
        # leading (T, J) axes without materialising them per joint.
        mirrored_rotations = mirror @ world_rotations @ mirror

        return (
            mirrored_positions.astype(np.float32),
            mirrored_rotations.astype(np.float32),
        )

    def _build_metadata(self, raw: RawMotion, source_path: Path) -> MotionMetadata:
        """Assemble MotionMetadata common to both the source and SJS clips."""
        return MotionMetadata(
            source_format=self.DATASET_NAME,
            source_path=source_path,
            dataset=self.DATASET_NAME,
            subject_id=raw.metadata.get('subject_id'),
            sequence_id=raw.metadata.get('sequence_id', source_path.stem),
            fps_original=raw.fps,
            tags={'has_hands': raw.has_hands},
        )

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _cache_path(self, source: Path) -> Path:
        base = self.cache_dir or source.parent
        return base / (source.stem + '.omni')

    def _cache_dependencies(self, source: Path) -> dict[str, Path]:
        """Extra rig/model inputs; subclasses extend this explicit hook."""
        reference = Path(self.reference_skeleton)
        return {'reference_skeleton': reference} if reference.is_file() else {}

    def _cache_options(self) -> dict[str, Any]:
        """Numerical settings; custom parsers extend this for extra options."""
        policies = ('DATASET_NAME', 'SJS_MAPPING', 'SOURCE_BASIS_MIRROR',
                    'UNIT_SCALE_TO_METRES', 'FIT_SUBTREES', 'BODY_DIRECTION_JOINTS',
                    'FOOT_DIRECTION_ENDPOINTS', 'SPINE_ROLL_JOINTS',
                    'ANATOMICAL_HINGE_AXES', 'ANATOMICAL_FOOT_AXES',
                    'PALM_FRAME_HANDS', 'FINGER_DIRECTION_HANDS', 'DECLARED_ARM_FRAMES',
                    'ROOT_RETARGET',
                    'ROOT_ORIGIN',
                    'root_origin',
                    'HAS_HANDS', 'ON_FRAME_MISMATCH', 'INCLUDE_END_SITES', 'FPS',
                    'LEVEL_CLAVICLES')
        return {
            'align_rest_pose': self.align_rest_pose,
            'bone_length_normalize': self.bone_length_normalize,
            'reference_skeleton': str(self.reference_skeleton),
            'policies': {name: _cache_json(getattr(self, name))
                         for name in policies if hasattr(self, name)},
        }

    def _cache_context(self, source: Path) -> dict[str, Any]:
        return {
            'schema_version': 1,
            'code_sha256': build_stamp()['code_sha256'],
            'parser': f'{type(self).__module__}.{type(self).__qualname__}',
            'source': _cache_file_state(source, exclude=self._cache_path(source)),
            'options': _cache_json(self._cache_options()),
            'dependencies': {name: _cache_file_state(path)
                             for name, path in self._cache_dependencies(source).items()},
        }

    def _cache_load(self, source: Path, context: dict | None = None) -> MotionClip | None:
        """Return the cached clip, or None if absent or stale."""
        p = self._cache_path(source)
        if not p.exists():
            return None
        try:
            clip = MotionClip.load(p)
        except (OSError, ValueError, KeyError, BadZipFile):
            return None  # A damaged derived cache can be regenerated from its source.
        expected = context if context is not None else self._cache_context(source)
        if clip.metadata.tags.get('parser_cache') != expected:
            return None  # Legacy or different code, parser, settings or inputs.
        return clip

    def _cache_save(self, clip: MotionClip, source: Path, context: dict | None = None) -> None:
        clip.metadata.tags['parser_cache'] = (
            context if context is not None else self._cache_context(source))
        clip.save(self._cache_path(source), overwrite=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sjs_yaml_path() -> Path:
    """Path to the bundled Unity Humanoid SJS definition."""
    return Path(__file__).parent.parent / 'sjs' / 'unity_humanoid.yaml'


def _cache_json(value: Any) -> Any:
    """Normalize documented settings to their saved JSON spelling."""
    if isinstance(value, dict):
        return {str(key): _cache_json(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [_cache_json(item) for item in sorted(value)]
    if isinstance(value, (tuple, list)):
        return [_cache_json(item) for item in value]
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f'Unsupported parser cache option: {type(value).__name__}')


def _cache_file_state(path: Path, exclude: Path | None = None) -> dict[str, Any]:
    """Canonical input paths, sizes and nanosecond mtimes, including directory children.

    Parser caches detect ordinary edits/replacements; audit reports use full
    SHA256. A change preserving both size and timestamp is outside this cache
    contract. Directory inputs (Embody3D, Seamless) must track contained files.
    The library code hash is a per-process snapshot; restart after updating
    library code. The output cache itself is excluded from directory inputs.
    """
    path = Path(path).resolve()
    excluded = exclude.resolve() if exclude is not None else None
    if path.is_dir():
        return {'path': str(path), 'files': [
            {'file': child.relative_to(path).as_posix(), 'size': child.stat().st_size,
             'mtime_ns': child.stat().st_mtime_ns}
            for child in sorted(path.rglob('*'))
            if child.is_file() and child.resolve() != excluded]}
    stat = path.stat()
    return {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
