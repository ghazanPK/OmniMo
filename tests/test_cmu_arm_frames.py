"""Per-file declared arm axes, reflection, refusal and cache contracts."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from omnimo.core.skeleton import Skeleton
from omnimo.parsers.asfamc_parser import AsfSkeleton, _Bone
from omnimo.parsers.base import RawMotion
from omnimo.parsers.datasets import CMUParser


def rig():
    specs = [('root', None, np.zeros(3))]
    bones = {}
    for letter, sign in (('l', -1), ('r', 1)):
        humerus, radius = letter+'humerus', letter+'radius'
        specs.extend([(humerus, 'root', np.array([1., 0., 0.])),
                      (radius, humerus, np.array([1., 0., 0.]))])
        bones[radius] = _Bone(radius, np.array([1., 0., 0.]), 1.,
                              np.array([180., sign*30., -90. if letter=='l' else 90.]),
                              'XYZ', ('rx',))
    return AsfSkeleton(
        Skeleton.from_hierarchy(specs), bones, (), 'XYZ', np.zeros(3), np.zeros(3), 1.)


def test_axes_come_from_each_asf_and_reflect_as_angular_vectors():
    parser = CMUParser(cache=False, fps=120)
    asf = rig()
    axes = parser._declared_arm_axes(asf)
    np.testing.assert_allclose(axes['LeftUpperArm'], [0., np.sqrt(3)/2, -.5], atol=1e-14)
    np.testing.assert_allclose(axes['RightLowerArm'], [0., -np.sqrt(3)/2, .5], atol=1e-14)
    bones = {**asf.bones,
             'lradius': replace(asf.bones['lradius'], axis_deg=np.array([0., 0., 90.]))}
    other = parser._declared_arm_axes(replace(asf, bones=bones))
    np.testing.assert_allclose(other['LeftUpperArm'], [0., -1., 0.], atol=1e-14)
    assert other['RightUpperArm'] == axes['RightUpperArm']


@pytest.mark.parametrize('problem', ['dof', 'hierarchy', 'missing'])
def test_non_hinge_radius_is_not_silently_calibrated(problem):
    asf = rig()
    if problem == 'dof':
        bones = {**asf.bones, 'lradius': replace(asf.bones['lradius'], dof=('rx', 'rz'))}
        asf = replace(asf, bones=bones)
    elif problem == 'hierarchy':
        skeleton = Skeleton.from_hierarchy([
            (j.name, 'root' if j.name == 'lradius' else j.parent.name if j.parent else None,
             j.offset) for j in asf.skeleton.joint_list])
        asf = replace(asf, skeleton=skeleton)
    else:
        asf = replace(asf, bones={'rradius': asf.bones['rradius']})
    with pytest.raises(ValueError, match='radius rx'):
        CMUParser(cache=False, fps=120)._declared_arm_axes(asf)


def test_accepted_declared_arm_policy_is_explicit_and_cache_bound():
    parser = CMUParser(cache=False, fps=120)
    assert parser.DECLARED_ARM_FRAMES
    before = parser._cache_options()
    parser.DECLARED_ARM_FRAMES = False
    assert before != parser._cache_options()


def test_explicit_unaligned_research_path_does_not_request_frame_calibration(monkeypatch):
    parser = CMUParser(cache=False, fps=120, align_rest_pose=False)
    parser.DECLARED_ARM_FRAMES = True
    def unexpected_asf(path):
        raise AssertionError('unaligned rotation transfer must not request a calibration frame')
    monkeypatch.setattr(parser, '_asf_for', unexpected_asf)
    skeleton = rig().skeleton
    raw = RawMotion(
        fps=120, source_skeleton=skeleton,
        local_rotations=np.tile(np.eye(3, dtype=np.float32), (2, len(skeleton), 1, 1)),
        local_translations=np.tile(skeleton.offsets(), (2, 1, 1)), has_hands=False)
    clip = parser._to_clip(raw, Path('synthetic.amc'))
    assert 'anatomical_frame_policy' not in clip.metadata.tags
