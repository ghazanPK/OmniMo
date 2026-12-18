"""Semantic Gesticulator BVH parser."""

from __future__ import annotations

from omnimo.parsers.bvh_parser import BvhParser


class SeGParser(BvhParser):
    """Parser for the Semantic Gesticulator SeGDataset (BVH)."""

    DATASET_NAME = 'seg'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'world-floor'
    HAS_HANDS    = True

    SJS_MAPPING = {
        # ── Spine ────────────────────────────────────────────────────────
        # Chest/Chest2 are the two spine joints above Hips, so they take the
        # two lowest SJS spine slots and UpperChest is left unmapped.
        'Hips':           'Hips',
        'Chest':          'Spine',
        'Chest2':         'Chest',
        'Neck':           'Neck',
        'Head':           'Head',

        # ── Left arm — note the BioVision naming offset ──────────────────
        'LeftCollar':     'LeftShoulder',
        'LeftShoulder':   'LeftUpperArm',
        'LeftElbow':      'LeftLowerArm',
        'LeftWrist':      'LeftHand',

        # ── Right arm ────────────────────────────────────────────────────
        'RightCollar':    'RightShoulder',
        'RightShoulder':  'RightUpperArm',
        'RightElbow':     'RightLowerArm',
        'RightWrist':     'RightHand',

        # ── Legs ─────────────────────────────────────────────────────────
        'LeftHip':        'LeftUpperLeg',
        'LeftKnee':       'LeftLowerLeg',
        'LeftAnkle':      'LeftFoot',
        'LeftToe':        'LeftToes',
        'RightHip':       'RightUpperLeg',
        'RightKnee':      'RightLowerLeg',
        'RightAnkle':     'RightFoot',
        'RightToe':       'RightToes',

        # ── Left hand — Finger<digit><phalanx>, both 0-based ─────────────
        'LeftFinger0':    'LeftThumbProximal',
        'LeftFinger01':   'LeftThumbIntermediate',
        'LeftFinger02':   'LeftThumbDistal',
        'LeftFinger1':    'LeftIndexProximal',
        'LeftFinger11':   'LeftIndexIntermediate',
        'LeftFinger12':   'LeftIndexDistal',
        'LeftFinger2':    'LeftMiddleProximal',
        'LeftFinger21':   'LeftMiddleIntermediate',
        'LeftFinger22':   'LeftMiddleDistal',
        'LeftFinger3':    'LeftRingProximal',
        'LeftFinger31':   'LeftRingIntermediate',
        'LeftFinger32':   'LeftRingDistal',
        'LeftFinger4':    'LeftLittleProximal',
        'LeftFinger41':   'LeftLittleIntermediate',
        'LeftFinger42':   'LeftLittleDistal',

        # ── Right hand ───────────────────────────────────────────────────
        'RightFinger0':   'RightThumbProximal',
        'RightFinger01':  'RightThumbIntermediate',
        'RightFinger02':  'RightThumbDistal',
        'RightFinger1':   'RightIndexProximal',
        'RightFinger11':  'RightIndexIntermediate',
        'RightFinger12':  'RightIndexDistal',
        'RightFinger2':   'RightMiddleProximal',
        'RightFinger21':  'RightMiddleIntermediate',
        'RightFinger22':  'RightMiddleDistal',
        'RightFinger3':   'RightRingProximal',
        'RightFinger31':  'RightRingIntermediate',
        'RightFinger32':  'RightRingDistal',
        'RightFinger4':   'RightLittleProximal',
        'RightFinger41':  'RightLittleIntermediate',
        'RightFinger42':  'RightLittleDistal',
    }
