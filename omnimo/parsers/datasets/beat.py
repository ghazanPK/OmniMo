"""BEAT BVH parser and SJS joint mapping."""

from __future__ import annotations

from omnimo.parsers.bvh_parser import BvhParser


class BEATParser(BvhParser):
    """Parser for the BEAT gesture dataset (BVH)."""

    DATASET_NAME = 'beat'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'pelvis-relative'
    HAS_HANDS    = True
    FINGER_DIRECTION_HANDS = frozenset({'LeftHand', 'RightHand'})
    # preserve physical single-child trunk directions, leaving the
    # pelvis/shoulder branch compromise and every limb frame unchanged.
    BODY_DIRECTION_JOINTS = frozenset({'Spine', 'Chest', 'Neck'})

    SJS_MAPPING = {
        # ── Spine ────────────────────────────────────────────────────────
        # Spine3 and Neck1 are intentionally absent; see the module docstring.
        'Hips':          'Hips',
        'Spine':         'Spine',
        'Spine1':        'Chest',
        'Spine2':        'UpperChest',
        'Neck':          'Neck',
        'Head':          'Head',

        # ── Left arm ─────────────────────────────────────────────────────
        'LeftShoulder':  'LeftShoulder',
        'LeftArm':       'LeftUpperArm',
        'LeftForeArm':   'LeftLowerArm',
        'LeftHand':      'LeftHand',

        # ── Right arm ────────────────────────────────────────────────────
        'RightShoulder': 'RightShoulder',
        'RightArm':      'RightUpperArm',
        'RightForeArm':  'RightLowerArm',
        'RightHand':     'RightHand',

        # ── Left leg ─────────────────────────────────────────────────────
        # LeftForeFoot sits between Foot and ToeBase and has no SJS slot.
        'LeftUpLeg':     'LeftUpperLeg',
        'LeftLeg':       'LeftLowerLeg',
        'LeftFoot':      'LeftFoot',
        'LeftToeBase':   'LeftToes',

        # ── Right leg ────────────────────────────────────────────────────
        'RightUpLeg':    'RightUpperLeg',
        'RightLeg':      'RightLowerLeg',
        'RightFoot':     'RightFoot',
        'RightToeBase':  'RightToes',

        # ── Left hand ────────────────────────────────────────────────────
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
