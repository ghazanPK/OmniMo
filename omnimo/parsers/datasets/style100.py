"""Read locomotion BVH from the 100STYLE release."""

from __future__ import annotations

from omnimo.parsers.bvh_parser import BvhParser


class Style100Parser(BvhParser):
    """Parser for 100STYLE (BVH)."""

    DATASET_NAME = '100style'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'world-floor'
    HAS_HANDS    = False

    SJS_MAPPING = {
        # ── Spine -- the branch is Chest4, not any SJS-named joint; Chest3 is
        #    dropped, see module docstring ──────────────────────────────────
        'Hips':           'Hips',
        'Chest':          'Spine',
        'Chest2':         'Chest',
        'Chest4':         'UpperChest',
        'Neck':           'Neck',
        'Head':           'Head',

        # ── Left arm -- Collar is the clavicle (SJS Shoulder), Shoulder is
        #    the arm-swing joint (SJS UpperArm); see module docstring ───────
        'LeftCollar':     'LeftShoulder',
        'LeftShoulder':   'LeftUpperArm',
        'LeftElbow':      'LeftLowerArm',
        'LeftWrist':      'LeftHand',

        # ── Right arm ────────────────────────────────────────────────────
        'RightCollar':    'RightShoulder',
        'RightShoulder':  'RightUpperArm',
        'RightElbow':     'RightLowerArm',
        'RightWrist':     'RightHand',

        # ── Left leg ─────────────────────────────────────────────────────
        'LeftHip':        'LeftUpperLeg',
        'LeftKnee':       'LeftLowerLeg',
        'LeftAnkle':      'LeftFoot',
        'LeftToe':        'LeftToes',

        # ── Right leg ────────────────────────────────────────────────────
        'RightHip':       'RightUpperLeg',
        'RightKnee':      'RightLowerLeg',
        'RightAnkle':     'RightFoot',
        'RightToe':       'RightToes',
    }
