"""Parse ZeroEGGS stylized speech and gesture BVH motion."""

from __future__ import annotations

from omnimo.parsers.bvh_parser import BvhParser


class ZeggsParser(BvhParser):
    """Parser for ZEGGS / ZeroEGGS (BVH)."""

    DATASET_NAME = 'zeggs'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'declared-bind'
    HAS_HANDS    = True

    SJS_MAPPING = {
        # ── Spine -- the branch is Spine3, not Spine2; see module docstring ─
        'Hips':           'Hips',
        'Spine':          'Spine',
        'Spine1':         'Chest',
        'Spine3':         'UpperChest',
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

        # ── Left leg ─────────────────────────────────────────────────────
        'LeftUpLeg':      'LeftUpperLeg',
        'LeftLeg':        'LeftLowerLeg',
        'LeftFoot':       'LeftFoot',
        'LeftToeBase':    'LeftToes',

        # ── Right leg ────────────────────────────────────────────────────
        'RightUpLeg':     'RightUpperLeg',
        'RightLeg':       'RightLowerLeg',
        'RightFoot':      'RightFoot',
        'RightToeBase':   'RightToes',

        # ── Left hand -- 4 phalanges/digit in the source, SJS models 3; the
        #    4th ("...4") is a fingertip and is left unmapped ───────────────
        'LeftHandThumb1':  'LeftThumbProximal',
        'LeftHandThumb2':  'LeftThumbIntermediate',
        'LeftHandThumb3':  'LeftThumbDistal',
        'LeftHandIndex1':  'LeftIndexProximal',
        'LeftHandIndex2':  'LeftIndexIntermediate',
        'LeftHandIndex3':  'LeftIndexDistal',
        'LeftHandMiddle1': 'LeftMiddleProximal',
        'LeftHandMiddle2': 'LeftMiddleIntermediate',
        'LeftHandMiddle3': 'LeftMiddleDistal',
        'LeftHandRing1':   'LeftRingProximal',
        'LeftHandRing2':   'LeftRingIntermediate',
        'LeftHandRing3':   'LeftRingDistal',
        'LeftHandPinky1':  'LeftLittleProximal',
        'LeftHandPinky2':  'LeftLittleIntermediate',
        'LeftHandPinky3':  'LeftLittleDistal',

        # ── Right hand ───────────────────────────────────────────────────
        'RightHandThumb1':  'RightThumbProximal',
        'RightHandThumb2':  'RightThumbIntermediate',
        'RightHandThumb3':  'RightThumbDistal',
        'RightHandIndex1':  'RightIndexProximal',
        'RightHandIndex2':  'RightIndexIntermediate',
        'RightHandIndex3':  'RightIndexDistal',
        'RightHandMiddle1': 'RightMiddleProximal',
        'RightHandMiddle2': 'RightMiddleIntermediate',
        'RightHandMiddle3': 'RightMiddleDistal',
        'RightHandRing1':   'RightRingProximal',
        'RightHandRing2':   'RightRingIntermediate',
        'RightHandRing3':   'RightRingDistal',
        'RightHandPinky1':  'RightLittleProximal',
        'RightHandPinky2':  'RightLittleIntermediate',
        'RightHandPinky3':  'RightLittleDistal',
    }
