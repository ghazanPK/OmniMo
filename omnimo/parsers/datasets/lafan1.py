"""Parse Ubisoft La Forge LAFAN1 body motion in BVH format."""

from __future__ import annotations

from omnimo.parsers.bvh_parser import BvhParser


class Lafan1Parser(BvhParser):
    """Parser for LAFAN1 (BVH)."""

    DATASET_NAME = 'lafan1'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'declared-bind'
    HAS_HANDS    = False

    # The raw reference axes are +Z for knees/elbows and -Z for ankles.
    # Real departures from those axes (pronation/inversion) remain captured.
    ANATOMICAL_HINGE_AXES = {
        side + part: (0., 0., 1.)
        for side in ('Left', 'Right')
        for part in ('UpperLeg', 'LowerLeg', 'UpperArm', 'LowerArm')
    }
    ANATOMICAL_FOOT_AXES = {side + 'Foot': (0., 0., -1.) for side in ('Left', 'Right')}

    SJS_MAPPING = {
        # ── Spine -- the branch is Spine2, matching CONTRIBUTING's example ──
        'Hips':           'Hips',
        'Spine':          'Spine',
        'Spine1':         'Chest',
        'Spine2':         'UpperChest',
        'Neck':           'Neck',
        'Head':           'Head',

        # ── Left arm ─────────────────────────────────────────────────────
        'LeftShoulder':   'LeftShoulder',
        'LeftArm':        'LeftUpperArm',
        'LeftForeArm':    'LeftLowerArm',
        'LeftHand':       'LeftHand',

        # ── Right arm ────────────────────────────────────────────────────
        'RightShoulder':  'RightShoulder',
        'RightArm':       'RightUpperArm',
        'RightForeArm':   'RightLowerArm',
        'RightHand':      'RightHand',

        # ── Left leg -- LeftToe, not LeftToeBase ────────────────────────
        'LeftUpLeg':      'LeftUpperLeg',
        'LeftLeg':        'LeftLowerLeg',
        'LeftFoot':       'LeftFoot',
        'LeftToe':        'LeftToes',

        # ── Right leg ────────────────────────────────────────────────────
        'RightUpLeg':     'RightUpperLeg',
        'RightLeg':       'RightLowerLeg',
        'RightFoot':      'RightFoot',
        'RightToe':       'RightToes',
    }
