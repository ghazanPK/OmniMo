"""Parse BVH from both Bandai Namco Research motion releases."""

from __future__ import annotations

from omnimo.parsers.bvh_parser import BvhParser


class BandaiParser(BvhParser):
    """Parser for Bandai Namco Research Motiondataset 1+2 (BVH)."""

    DATASET_NAME = 'bandai'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'declared-bind'
    HAS_HANDS    = False

    # A single outgoing spine direction cannot determine its axial frame.
    # The downstream anatomical chest branch resolves the otherwise arbitrary
    # quarter-turn, which joint positions hide but a weighted torso exposes.
    SPINE_ROLL_JOINTS = frozenset({'Spine'})

    # Independent source bend planes: knees -Y, elbows +Y, ankles +Y in
    # mirrored bone-local coordinates. Static conventions, not motion means.
    ANATOMICAL_HINGE_AXES = {
        side + part: (0., -1. if 'Leg' in part else 1., 0.)
        for side in ('Left', 'Right')
        for part in ('UpperLeg', 'LowerLeg', 'UpperArm', 'LowerArm')
    }
    ANATOMICAL_FOOT_AXES = {side + 'Foot': (0., 1., 0.) for side in ('Left', 'Right')}

    SJS_MAPPING = {
        # ── Spine -- the branch is "Chest", not SJS's Chest; see module
        #    docstring. joint_Root is the world locator above Hips and is
        #    deliberately left unmapped, exactly like TWH's body_world. ─────
        'Hips':          'Hips',
        'Spine':         'Spine',
        'Chest':         'UpperChest',
        'Neck':          'Neck',
        'Head':          'Head',

        # ── Left arm ─────────────────────────────────────────────────────
        'Shoulder_L':    'LeftShoulder',
        'UpperArm_L':    'LeftUpperArm',
        'LowerArm_L':    'LeftLowerArm',
        'Hand_L':        'LeftHand',

        # ── Right arm ────────────────────────────────────────────────────
        'Shoulder_R':    'RightShoulder',
        'UpperArm_R':    'RightUpperArm',
        'LowerArm_R':    'RightLowerArm',
        'Hand_R':        'RightHand',

        # ── Left leg ─────────────────────────────────────────────────────
        'UpperLeg_L':    'LeftUpperLeg',
        'LowerLeg_L':    'LeftLowerLeg',
        'Foot_L':        'LeftFoot',
        'Toes_L':        'LeftToes',

        # ── Right leg ────────────────────────────────────────────────────
        'UpperLeg_R':    'RightUpperLeg',
        'LowerLeg_R':    'RightLowerLeg',
        'Foot_R':        'RightFoot',
        'Toes_R':        'RightToes',
    }
