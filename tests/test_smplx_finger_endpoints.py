"""Model tips use shape geometry, without adding observed source joints."""
import numpy as np
import pytest

from omnimo.core.skeleton import Skeleton
from omnimo.parsers import smplx_parser as module
from omnimo.parsers.base import RawMotion
from omnimo.parsers.smplx_parser import SMPLX_JOINTS, SmplxParser


def test_declared_model_tip_tracks_betas_and_is_not_a_new_motion_joint(tmp_path, monkeypatch):
    model = tmp_path/'model.npz'
    model.touch()
    parser = SmplxParser(model_path=model, cache=False)
    vertices = np.zeros((10475, 3))
    shapes = np.zeros((10475, 3, 1))
    vertices[5361] = [1., 2., 3.]
    shapes[5361, :, 0] = [2., 0., 0.]
    joints = np.zeros((55, 3))
    joints[SMPLX_JOINTS.index('L_Thumb3')] = [.5, 1., 1.]

    def load_model(path, trust_model_pickle):
        assert trust_model_pickle is False
        return vertices, shapes, None, None, SMPLX_JOINTS

    monkeypatch.setattr(module, '_load_model', load_model)
    monkeypatch.setattr(parser, 'rest_joints', lambda betas: joints)
    skeleton = Skeleton.from_hierarchy([('Pelvis', None, np.zeros(3))])
    raw = RawMotion(
        fps=30, source_skeleton=skeleton, local_rotations=np.eye(3)[None, None],
        local_translations=np.zeros((1, 1, 3)), has_hands=True, metadata={'betas': [.5]})
    result = parser._finger_direction_endpoints(raw, model)
    np.testing.assert_allclose(result['LeftThumbDistal'].direction, [1.5, 1., 2.])
    assert result['LeftThumbDistal'].reference == 'SMPL-X-model-vertex:5361'
    assert len(result) == 10 and len(raw.source_skeleton) == 1
    assert parser._finger_direction_endpoints(raw, model) is result
    raw.metadata['betas'] = [1.]
    other = parser._finger_direction_endpoints(raw, model)
    np.testing.assert_allclose(other['LeftThumbDistal'].direction, [2.5, 1., 2.])


def test_wrong_model_topology_does_not_guess_tip_indices(tmp_path, monkeypatch):
    model = tmp_path/'model.npz'
    model.touch()
    parser = SmplxParser(model_path=model, cache=False)

    def load_model(path, trust_model_pickle):
        assert trust_model_pickle is False
        return np.zeros((6890, 3)), np.zeros((6890, 3, 1)), None, None, SMPLX_JOINTS

    monkeypatch.setattr(module, '_load_model', load_model)
    skeleton = Skeleton.from_hierarchy([('Pelvis', None, np.zeros(3))])
    raw = RawMotion(
        fps=30, source_skeleton=skeleton, local_rotations=np.eye(3)[None, None],
        local_translations=np.zeros((1, 1, 3)), has_hands=True)
    with pytest.raises(ValueError, match='10475-vertex'):
        parser._finger_direction_endpoints(raw, model)
