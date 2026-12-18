"""Talking With Hands BVH motion and finger availability."""

from __future__ import annotations

import re
from pathlib import Path
from typing import ClassVar

from omnimo.parsers.base import RawMotion
from omnimo.parsers.bvh_parser import BvhParser


class TWHParser(BvhParser):
    """Parser for the Talking-With-Hands dataset (BVH)."""

    DATASET_NAME = 'twh'
    ROOT_RETARGET = True
    ROOT_ORIGIN: ClassVar[str | None] = 'world-floor'
    HAS_HANDS    = True

    # Independently accepted source conventions, never a fit to motion medians.
    # Shoulder anchoring/hand inheritance precede the measured palm landmarks.
    ANATOMICAL_HINGE_AXES = {
        'RightUpperArm': (0., 0., -1.),
        'RightLowerArm': (0., 0., -1.),
    }
    PALM_FRAME_HANDS = frozenset({'LeftHand', 'RightHand'})
    FINGER_DIRECTION_HANDS = frozenset({'LeftHand', 'RightHand'})

    def parse_raw(self, path: Path) -> RawMotion:
        raw = super().parse_raw(path)
        # Dense BVH nodes can exist even when the release marks their tracking
        # absent. Bind that declaration before retargeting, not only in the
        # builder's output table, so absent fingers never gain a direction fit.
        if re.search(r'(?:^|[_\-.])noFingers(?:[_\-.]|$)', Path(path).name):
            raw.metadata['observation_profile'] = {
                'families': {name: {'state': 'absent', 'origin': 'none'}
                             for name in ('fingers_left', 'fingers_right')},
            }
        return raw

    # TWH has no observed toe joint, but its foot End Sites still define where
    # the feet point. The legacy Q aimed the canonical toes 19-33 degrees too
    # far down. Fit only these two frames; do not invent captured toe channels.
    FOOT_DIRECTION_ENDPOINTS = {
        'LeftFoot': 'b_l_foot_EndSite',
        'RightFoot': 'b_r_foot_EndSite',
    }

    SJS_MAPPING = {
        # ── Spine ────────────────────────────────────────────────────────
        # b_root is the hips; body_world sits above it and is picked up via
        # the world-space root trajectory. b_spine3 has no SJS slot.
        'b_root':      'Hips',
        'b_spine0':    'Spine',
        'b_spine1':    'Chest',
        'b_spine2':    'UpperChest',
        'b_neck0':     'Neck',
        'b_head':      'Head',

        # ── Left arm — b_l_arm_twist / b_l_wrist_twist deliberately absent ─
        'b_l_shoulder': 'LeftShoulder',
        'b_l_arm':      'LeftUpperArm',
        'b_l_forearm':  'LeftLowerArm',
        'b_l_wrist':    'LeftHand',

        # ── Right arm ────────────────────────────────────────────────────
        'b_r_shoulder': 'RightShoulder',
        'b_r_arm':      'RightUpperArm',
        'b_r_forearm':  'RightLowerArm',
        'b_r_wrist':    'RightHand',

        # ── Legs — no toe joints in this rig ─────────────────────────────
        'b_l_upleg':   'LeftUpperLeg',
        'b_l_leg':     'LeftLowerLeg',
        'b_l_foot':    'LeftFoot',
        'b_r_upleg':   'RightUpperLeg',
        'b_r_leg':     'RightLowerLeg',
        'b_r_foot':    'RightFoot',

        # ── Left hand ────────────────────────────────────────────────────
        # thumb0 is the metacarpal and has no SJS slot; 1/2/3 are the
        # proximal/intermediate/distal phalanges.
        'b_l_thumb1':  'LeftThumbProximal',
        'b_l_thumb2':  'LeftThumbIntermediate',
        'b_l_thumb3':  'LeftThumbDistal',
        'b_l_index1':  'LeftIndexProximal',
        'b_l_index2':  'LeftIndexIntermediate',
        'b_l_index3':  'LeftIndexDistal',
        'b_l_middle1': 'LeftMiddleProximal',
        'b_l_middle2': 'LeftMiddleIntermediate',
        'b_l_middle3': 'LeftMiddleDistal',
        'b_l_ring1':   'LeftRingProximal',
        'b_l_ring2':   'LeftRingIntermediate',
        'b_l_ring3':   'LeftRingDistal',
        'b_l_pinky1':  'LeftLittleProximal',
        'b_l_pinky2':  'LeftLittleIntermediate',
        'b_l_pinky3':  'LeftLittleDistal',

        # ── Right hand ───────────────────────────────────────────────────
        'b_r_thumb1':  'RightThumbProximal',
        'b_r_thumb2':  'RightThumbIntermediate',
        'b_r_thumb3':  'RightThumbDistal',
        'b_r_index1':  'RightIndexProximal',
        'b_r_index2':  'RightIndexIntermediate',
        'b_r_index3':  'RightIndexDistal',
        'b_r_middle1': 'RightMiddleProximal',
        'b_r_middle2': 'RightMiddleIntermediate',
        'b_r_middle3': 'RightMiddleDistal',
        'b_r_ring1':   'RightRingProximal',
        'b_r_ring2':   'RightRingIntermediate',
        'b_r_ring3':   'RightRingDistal',
        'b_r_pinky1':  'RightLittleProximal',
        'b_r_pinky2':  'RightLittleIntermediate',
        'b_r_pinky3':  'RightLittleDistal',
    }
