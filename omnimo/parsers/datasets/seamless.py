"""Parse local Seamless Interaction SMPL-H features in a common world frame."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from omnimo.parsers.base import RawMotion
from omnimo.parsers.smplx_parser import SmplxParser

# Documented and measured at 30 Hz, and there is no per-recording rate field.
_FPS = 30.0

# `body_pose` rows are SMPL joints 1-21 in order, so a row is the joint's index
# in SMPLX_JOINTS minus one.
BODY_JOINTS = (
    'L_Hip', 'R_Hip', 'Spine1', 'L_Knee', 'R_Knee', 'Spine2', 'L_Ankle',
    'R_Ankle', 'Spine3', 'L_Foot', 'R_Foot', 'Neck', 'L_Collar', 'R_Collar',
    'Head', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist',
    'R_Wrist',
)
LEG_JOINTS = ('L_Hip', 'R_Hip', 'L_Knee', 'R_Knee',
              'L_Ankle', 'R_Ankle', 'L_Foot', 'R_Foot')
SPINE_JOINTS = ('Spine1', 'Spine2', 'Spine3')
FIRST_SPINE_JOINT = 'Spine1'

# Pelvis, Spine1, Spine2, Spine3, Neck: the trunk, as indices in SMPLX_JOINTS.
# Fixed by the SMPL family's kinematic tree, which SMPL-H and SMPL-X share.
TRUNK_CHAIN = (0, 3, 6, 9, 12)

# Camera axes to SMPL's: 180 degrees about x. x stays the character's left,
# y turns from down to up, z from "away from the lens" to "towards it", which
# is the direction a person facing the camera faces.
CAMERA_TO_WORLD = np.diag([1.0, -1.0, -1.0])

# beta = 0 for everyone. Passed as an array rather than None so the rest
# skeleton is cached once per parser instead of rebuilt per take.
_ZERO_BETAS = np.zeros(10)

# What `parse_raw` measures about each take, carried onto the clip's tags so a
# builder can record it without re-deriving it.
WORLD_FRAME_TAGS = ('levelling_deg', 'camera_roll_deg', 'pelvis_tilt_deg',
                    'zeroed_joints', 'rest_model')


def participant_key(file_id: str) -> str:
    """Combine the vendor with the participant number, ignoring recording suffixes."""
    vendor, _session, _interaction, participant = file_id.split('_')
    return f'{vendor}_{participant.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}'


def _smallest_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(3, 3) rotation taking the direction `source` onto `target`, turning as
    little as possible."""
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    axis = np.cross(source, target)
    sine, cosine = float(np.linalg.norm(axis)), float(np.dot(source, target))
    if sine > 1e-12:
        return Rotation.from_rotvec(axis / sine * np.arctan2(sine, cosine)).as_matrix()
    if cosine > 0:
        return np.eye(3)
    # Opposite directions: half a turn about any axis perpendicular to both.
    perpendicular = np.cross(source, [1.0, 0.0, 0.0])
    if np.linalg.norm(perpendicular) < 1e-6:
        perpendicular = np.cross(source, [0.0, 0.0, 1.0])
    perpendicular /= np.linalg.norm(perpendicular)
    return Rotation.from_rotvec(perpendicular * np.pi).as_matrix()


def _angle_degrees(rotations: np.ndarray) -> np.ndarray:
    """Rotation angle of each (..., 3, 3) matrix, clipped against float drift."""
    trace = np.trace(rotations, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def trunk_in_pelvis_frame(body_pose: np.ndarray, rest_joints: np.ndarray) -> np.ndarray:
    """(T, 3) pelvis-to-neck vector in the pelvis's own frame, per frame.

    Walks the spine from the neck down. With `o1..o4` the rest offsets along
    TRUNK_CHAIN and `R1..R3` the three spine joints' local rotations,

        neck - pelvis = R_pelvis @ (o1 + R1 @ (o2 + R2 @ (o3 + R3 @ o4)))

    and this returns the bracket. `body_pose` is (T, 21, 3) axis-angle,
    `rest_joints` (55, 3).
    """
    o1, o2, o3, o4 = (rest_joints[child] - rest_joints[parent]
                      for parent, child in zip(TRUNK_CHAIN[:-1], TRUNK_CHAIN[1:], strict=True))
    r1, r2, r3 = (Rotation.from_rotvec(body_pose[:, BODY_JOINTS.index(name)]).as_matrix()
                  for name in SPINE_JOINTS)
    vector = r3 @ o4 + o3
    vector = np.einsum('tab,tb->ta', r2, vector) + o2
    return np.einsum('tab,tb->ta', r1, vector) + o1


@dataclass
class WorldFrame:
    """One take's root, re-expressed in a level world frame."""
    heading: np.ndarray        # (T, 3, 3) rotation about +y alone
    tilt: np.ndarray           # (T, 3, 3); heading @ tilt is the levelled root
    levelling_deg: float       # the one correction applied to the whole take
    camera_roll_deg: float     # the trunk's lean in the image, + towards image right
    tilt_deg: np.ndarray       # (T,) how far the pelvis sat from upright


def world_frame(
    global_orient: np.ndarray, valid: np.ndarray,
    trunk: np.ndarray, rest_trunk: np.ndarray,
) -> WorldFrame:
    """Camera-frame root rotations as a level heading and a tilt.

    Parameters
    ----------
    global_orient : (T, 3) axis-angle, in the camera's axes.
    valid : (T,) bool. Only valid frames steer the levelling; HMR's output on a
        frame it could not fit says nothing about which way is up.
    trunk : (T, 3) pelvis-to-neck, in the pelvis's frame -- `trunk_in_pelvis_frame`.
    rest_trunk : (3,) the same vector in the rest pose, which is the direction
        a standing trunk is levelled onto.

    On every frame, `heading @ tilt == level @ CAMERA_TO_WORLD @ R(global_orient)`,
    where `level` is the single rotation `levelling_deg` measures.
    """
    root = CAMERA_TO_WORLD @ Rotation.from_rotvec(global_orient).as_matrix()
    use = valid if valid.any() else np.ones(len(root), dtype=bool)
    trunk_seen = np.einsum('tab,tb->ta', root, trunk)
    trunk_seen /= np.linalg.norm(trunk_seen, axis=1, keepdims=True)
    up = trunk_seen[use].mean(axis=0)
    level = _smallest_rotation(up, rest_trunk)
    root = level @ root

    # Heading is where the body's +z points, projected onto the floor: a turn
    # about +y by `yaw`, written out rather than built with `from_euler`,
    # whose handling of one axis over many frames changed between scipy
    # versions -- every take of the first pilot failed on exactly that.
    forward = root[:, :, 2]
    yaw = np.arctan2(forward[:, 0], forward[:, 2])
    heading = np.zeros_like(root)
    heading[:, 0, 0] = heading[:, 2, 2] = np.cos(yaw)
    heading[:, 0, 2] = np.sin(yaw)
    heading[:, 2, 0] = -np.sin(yaw)
    heading[:, 1, 1] = 1.0
    tilt = np.swapaxes(heading, -1, -2) @ root

    # After CAMERA_TO_WORLD, x is image right and y image up, so the mean
    # trunk's angle in that plane is how far the person leans in the picture.
    return WorldFrame(
        heading=heading, tilt=tilt,
        levelling_deg=float(_angle_degrees(level)),
        camera_roll_deg=float(np.degrees(np.arctan2(up[0], up[1]))),
        tilt_deg=_angle_degrees(tilt),
    )


class SeamlessParser(SmplxParser):
    """Parser for Seamless Interaction (SMPL-H regressed from video)."""

    DATASET_NAME = 'seamless'

    def _build_metadata(self, raw, source_path):
        """The base metadata, plus what this parser did to the take's frame.

        `BaseParser._build_metadata` keeps only the subject and sequence ids
        from `raw.metadata`, which would drop the levelling angle on the floor
        between the parser that applied it and the builder that must record it.
        """
        meta = super()._build_metadata(raw, source_path)
        for key in WORLD_FRAME_TAGS:
            if key in raw.metadata:
                meta.tags[key] = raw.metadata[key]
        return meta

    def parse_raw(self, path: Path) -> RawMotion:
        """`path` is `<label>/<split>/smplh/<file_id>`: the recording, not a file."""
        path = Path(path)
        file_id, smplh = path.name, path.parent

        def load(feature: str) -> np.ndarray:
            return np.load(smplh / feature / f'{file_id}.npy', allow_pickle=False)

        global_orient = np.asarray(load('global_orient'), dtype=np.float64)
        frames = int(global_orient.shape[0])
        if frames == 0:
            raise ValueError(
                f'{file_id}: zero frames. Check the supplied motion arrays.'
            )
        arrays = {
            'global_orient':   global_orient,
            'body_pose':       np.asarray(load('body_pose'), dtype=np.float64),
            'left_hand_pose':  np.asarray(load('left_hand_pose'), dtype=np.float64),
            'right_hand_pose': np.asarray(load('right_hand_pose'), dtype=np.float64),
            'is_valid':        np.asarray(load('is_valid'), dtype=bool),
        }
        expected = {'global_orient': (frames, 3), 'body_pose': (frames, 21, 3),
                    'left_hand_pose': (frames, 15, 3), 'right_hand_pose': (frames, 15, 3),
                    'is_valid': (frames,)}
        for feature, shape in expected.items():
            if arrays[feature].shape != shape:
                raise ValueError(
                    f'{file_id}: {feature} is {arrays[feature].shape}, expected '
                    f"{shape} to match global_orient's {frames} frames"
                )

        rest = self.rest_joints(_ZERO_BETAS)
        frame = world_frame(
            global_orient, arrays['is_valid'],
            trunk=trunk_in_pelvis_frame(arrays['body_pose'], rest),
            rest_trunk=rest[TRUNK_CHAIN[-1]] - rest[TRUNK_CHAIN[0]],
        )

        # The pelvis keeps its heading, and its tilt moves into the first spine
        # joint -- so Spine1's world rotation, and everything above it, is
        # unchanged: heading @ (tilt @ R_spine1) == root @ R_spine1.
        body = arrays['body_pose'].copy()
        spine = BODY_JOINTS.index(FIRST_SPINE_JOINT)
        body[:, spine] = (Rotation.from_matrix(frame.tilt)
                          * Rotation.from_rotvec(body[:, spine])).as_rotvec()
        for joint in LEG_JOINTS:
            body[:, BODY_JOINTS.index(joint)] = 0.0

        poses = np.zeros((frames, 165), dtype=np.float64)
        poses[:, 0:3] = Rotation.from_matrix(frame.heading).as_rotvec()
        poses[:, 3:66] = body.reshape(frames, 63)
        poses[:, 75:120] = arrays['left_hand_pose'].reshape(frames, 45)
        poses[:, 120:165] = arrays['right_hand_pose'].reshape(frames, 45)

        # SMPL puts the pelvis at J[0] + trans, so this holds it at the origin.
        trans = np.tile(-rest[0], (frames, 1))

        raw = self._assemble(
            poses, _ZERO_BETAS, trans, _FPS, label=file_id, sequence_id=file_id,
            subject_id=participant_key(file_id), gender='neutral',
            source_format='smplh',
        )
        valid = arrays['is_valid']
        tilt = frame.tilt_deg[valid] if valid.any() else frame.tilt_deg
        raw.metadata.update({
            'levelling_deg':   round(frame.levelling_deg, 3),
            'camera_roll_deg': round(frame.camera_roll_deg, 3),
            'pelvis_tilt_deg': {'median': round(float(np.median(tilt)), 3),
                                'p95': round(float(np.percentile(tilt, 95)), 3)},
            'zeroed_joints':   list(LEG_JOINTS),
            'rest_model':      'SMPL-X neutral at beta = 0, standing in for SMPL-H',
        })
        return raw
