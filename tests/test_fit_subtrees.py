from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core.skeleton import Skeleton
from omnimo.parsers._retarget import rest_alignment_rotations

DROP = 36.0


def _rig(arm_drop: float) -> Skeleton:
    left = Rotation.from_euler('z', arm_drop, degrees=True)
    right = Rotation.from_euler('z', -arm_drop, degrees=True)
    return Skeleton.from_hierarchy([
        ('Hips', None, np.array([0.0, 1.0, 0.0])),
        ('Spine', 'Hips', np.array([0.0, 0.1, 0.0])),
        ('Head', 'Spine', np.array([0.0, 0.5, 0.0])),
        ('LeftShoulder', 'Spine', np.array([-0.05, 0.4, 0.0])),
        ('LeftUpperArm', 'LeftShoulder', np.array([-0.1, 0.0, 0.0])),
        ('LeftLowerArm', 'LeftUpperArm', left.apply([-0.25, 0.0, 0.0])),
        ('LeftHand', 'LeftLowerArm', left.apply([-0.25, 0.0, 0.0])),
        ('RightShoulder', 'Spine', np.array([0.05, 0.4, 0.0])),
        ('RightUpperArm', 'RightShoulder', np.array([0.1, 0.0, 0.0])),
        ('RightLowerArm', 'RightUpperArm', right.apply([0.25, 0.0, 0.0])),
        ('RightHand', 'RightLowerArm', right.apply([0.25, 0.0, 0.0])),
        ('LeftUpperLeg', 'Hips', np.array([-0.1, -0.05, 0.0])),
        ('LeftLowerLeg', 'LeftUpperLeg', np.array([0.0, -0.45, 0.0])),
        ('LeftFoot', 'LeftLowerLeg', np.array([0.0, -0.45, 0.0])),
        ('RightUpperLeg', 'Hips', np.array([0.1, -0.05, 0.0])),
        ('RightLowerLeg', 'RightUpperLeg', np.array([0.0, -0.45, 0.0])),
        ('RightFoot', 'RightLowerLeg', np.array([0.0, -0.45, 0.0])),
    ])


TARGET = _rig(0.0)
SOURCE = _rig(DROP)
MAPPING = {name: name for name in TARGET.joints}


def _angle(matrix: np.ndarray) -> float:
    return float(np.degrees(Rotation.from_matrix(matrix).magnitude()))


def _q(alignment: np.ndarray, name: str) -> np.ndarray:
    return alignment[TARGET.joint(name).index].astype(np.float64)


def test_a_stance_rig_gets_the_identity_everywhere_by_default():
    alignment = rest_alignment_rotations(TARGET, SOURCE, MAPPING)
    for name in ('Hips', 'Spine', 'LeftUpperArm', 'LeftLowerArm', 'LeftUpperLeg'):
        assert _angle(_q(alignment, name)) < 1e-6, name


def test_a_named_subtree_keeps_its_fit():
    alignment = rest_alignment_rotations(TARGET, SOURCE, MAPPING,
                                         fit_subtrees=frozenset({'arm'}))
    upper = _q(alignment, 'LeftUpperArm')
    assert _angle(upper) == pytest.approx(DROP, abs=1e-3)
    target_dir = np.array([-1.0, 0.0, 0.0])
    source_dir = Rotation.from_euler('z', DROP, degrees=True).apply(target_dir)
    np.testing.assert_allclose(upper @ target_dir, source_dir, atol=1e-5)
    assert _angle(_q(alignment, 'RightLowerArm')) == pytest.approx(DROP, abs=1e-3)


def test_only_the_named_subtree_is_fitted():
    alignment = rest_alignment_rotations(TARGET, SOURCE, MAPPING,
                                         fit_subtrees=frozenset({'arm'}))
    for name in ('Hips', 'Spine', 'LeftUpperLeg', 'RightLowerLeg'):
        assert _angle(_q(alignment, name)) < 1e-6, name
    assert _angle(_q(alignment, 'LeftShoulder')) < 1e-3


def test_an_unknown_subtree_is_refused():
    with pytest.raises(ValueError, match='fit_subtrees'):
        rest_alignment_rotations(TARGET, SOURCE, MAPPING,
                                 fit_subtrees=frozenset({'tail'}))
