"""BVH mapping for the PyMO example rig."""

from __future__ import annotations

from omnimo.parsers.bvh_parser import BvhParser


class PyMOParser(BvhParser):
    """Parser for the PyMO sample BVH rig."""

    DATASET_NAME = 'pymo'
    HAS_HANDS    = False

    # This rig is authored in INCHES, not the centimetres every other dataset
    # here uses. Its rest skeleton spans 62.7 units head to toe: read as
    # centimetres that is a 63 cm human, read as inches it is 1.59 m, which is
    # the only reading that makes the walk cycle anatomically sensible.
    # Getting this wrong does not raise anything — it silently produces a clip
    # scaled 2.5x against every other dataset in a shared training set.
    UNIT_SCALE_TO_METRES = 0.0254

    SJS_MAPPING = {
        # ── Spine — no Chest, UpperChest or Neck in this rig ─────────────
        'Hips':          'Hips',
        'Spine':         'Spine',
        'Head':          'Head',

        # ── Arms ─────────────────────────────────────────────────────────
        'LeftShoulder':  'LeftShoulder',
        'LeftArm':       'LeftUpperArm',
        'LeftForeArm':   'LeftLowerArm',
        'LeftHand':      'LeftHand',
        'RightShoulder': 'RightShoulder',
        'RightArm':      'RightUpperArm',
        'RightForeArm':  'RightLowerArm',
        'RightHand':     'RightHand',

        # ── Legs ─────────────────────────────────────────────────────────
        'LeftUpLeg':     'LeftUpperLeg',
        'LeftLeg':       'LeftLowerLeg',
        'LeftFoot':      'LeftFoot',
        'LeftToeBase':   'LeftToes',
        'RightUpLeg':    'RightUpperLeg',
        'RightLeg':      'RightLowerLeg',
        'RightFoot':     'RightFoot',
        'RightToeBase':  'RightToes',

        # ── Hands — a single stub thumb joint per side ───────────────────
        'LeftHandThumb1':  'LeftThumbProximal',
        'RightHandThumb1': 'RightThumbProximal',
    }
