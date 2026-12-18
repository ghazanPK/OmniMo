"""Generated three-link motion exercises rotations, trajectories and recovery."""

import pickle

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.pipeline import CoordinateTransform, FpsResampler
from omnimo.pipeline.preprocessing import (
    Flatten, Pipeline, RemoveConstants, RootMotion, SelectFeatures, StandardScaler, ToArray,
)


def walk():
    skel = Skeleton.from_hierarchy([
        ("Base", None, np.zeros(3)),
        ("Link", "Base", np.array([0.,1.,0.])),
        ("Tip", "Link", np.array([0.,0.,1.])),
    ])
    angles = [35., 179.999, -179.999, -0.00001, 0.]
    poses = np.tile(np.eye(3,dtype=np.float32),(5,3,1,1))
    poses[:,0] = Rotation.from_euler("Y", np.asarray(angles)[:, None], degrees=True).as_matrix()
    path = np.column_stack([np.arange(5)+2,np.ones(5),np.arange(5)**2])
    link = path + [0,1,0]
    xyz = np.stack([path,link,link+poses[:,0,:,2]],axis=1)
    return MotionClip(skel,poses,xyz.astype(np.float32),24.,MotionMetadata("synthetic"))


def check(a,b):
    assert a.fps == b.fps
    np.testing.assert_allclose(a.positions,b.positions,atol=2e-6)
    np.testing.assert_allclose(a.poses,b.poses,atol=2e-6)
    assert a.metadata.coordinate_space == b.metadata.coordinate_space


@pytest.mark.parametrize("space",["world","local","root_relative"])
def test_coordinates(space):
    c = walk()
    transform = CoordinateTransform(space,"Link" if space=="root_relative" else None)
    local = transform.fit_transform([c])
    assert not c.metadata.tags
    restored = transform.inverse_transform(local)[0]
    check(c,restored)
    assert restored.metadata.root_joint is None
    assert not restored.metadata.tags


@pytest.mark.parametrize("frame",["world","body"])
@pytest.mark.parametrize("kind",["walk","stationary","single"])
def test_root(frame,kind):
    c = walk()
    if kind=="stationary":
        c.poses[:] = c.poses[0]
        c.positions[:] = c.positions[0]
    if kind=="single":
        c=c[:1]
    step = RootMotion(frame)
    local = step.fit_transform([c])
    np.testing.assert_allclose(local[0].positions[:,0],0)
    track = local.tracks[0]
    if kind=="walk":
        assert abs(track.turn[1]) < .001
        expected = np.diff(c.positions[:,0],axis=0)
        if frame=="body":
            expected = (c.poses[:-1,0].transpose(0,2,1) @ expected[...,None])[...,0]
        np.testing.assert_allclose(track.delta,expected,atol=1e-6)
    check(c,step.inverse_transform(local)[0])


@pytest.mark.parametrize("rotation",["sixd","axis_angle","quat","rotmat","euler"])
def test_variable_lengths_and_state(rotation):
    c=walk()
    X=[c,c[:2]]
    pipe=Pipeline([RootMotion(),ToArray(rotation),SelectFeatures([2,0]),Flatten(),
                   RemoveConstants(),StandardScaler()])
    arrays=pipe.fit_transform(X)
    separate=pipe.fit(X).transform(X)
    for a,b in zip(arrays,separate,strict=True):
        np.testing.assert_allclose(a,b)
    pipe.transform([c[:1]])
    restored,batch=pickle.loads(pickle.dumps((pipe,arrays)))
    for orig,back in zip(X,restored.inverse_transform(batch),strict=True):
        check(orig,back)


def test_train_only():
    train=[np.array([[0.,5.],[2.,5.]]),np.array([[7.,5.]])]
    scale=StandardScaler().fit(train)
    test=[np.array([[40.,5.]])]
    np.testing.assert_allclose(scale.inverse_transform(scale.transform(test))[0],test[0])
    np.testing.assert_allclose(scale.stats_.mean_,[3.,5.])
    drop=RemoveConstants().fit(train)
    with pytest.raises(ValueError,match="constant"):
        drop.transform([np.array([[3.,4.]])])


def test_losses_and_order():
    c=walk()
    encoder=ToArray(None,True)
    with pytest.raises(ValueError,match="orientation"):
        encoder.inverse_transform(encoder.fit_transform([c]))
    encoder=ToArray().fit([c])
    other=walk()
    other.skeleton.joint_list[1].name="Other"
    with pytest.raises(ValueError,match="order"):
        encoder.transform([other])
    slow=FpsResampler(12).fit_transform([c])[0]
    assert slow.fps==12 and len(slow)<len(c)


def test_sklearn():
    pytest.importorskip("sklearn")
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline as SkPipeline

    c=walk()
    X=[c,c[:2]]
    pipe=clone(SkPipeline([("rotation",ToArray()),("scale",StandardScaler())]))
    pipe.fit(X,[0,1])
    check(c,pipe.inverse_transform(pipe.transform(X))[0])

