"""Bone directions alone cannot detect a rolled skinned spine."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core.skeleton import Skeleton
from omnimo.parsers._retarget import anchor_spine_roll


def rig():
    return Skeleton.from_hierarchy([
        ('Hips', None, np.array([0., 0., 0.])),
        ('Spine', 'Hips', np.array([0., 1., 0.])),
        ('Chest', 'Spine', np.array([0., 1., 0.])),
        ('UpperChest', 'Chest', np.array([0., 1., 0.])),
        ('Neck', 'UpperChest', np.array([0., 1., 0.])),
    ])


@pytest.mark.parametrize('mapped', [{'Hips','Spine','UpperChest','Neck'},
                                   {'Hips','Spine','Chest','UpperChest','Neck'}])
def test_roll_anchor_preserves_fk_and_motion_while_fixing_world_frame(mapped):
    skel = rig()
    q = np.tile(np.eye(3), (len(skel),1,1))
    q[1] = Rotation.from_euler('y',90,degrees=True).as_matrix()
    if 'Chest' in mapped:
        q[2] = q[1]
    parents = frozenset({'Spine','Chest'} & mapped)
    fixed = anchor_spine_roll(skel,mapped,q,parents)
    np.testing.assert_allclose(fixed,np.tile(np.eye(3),(len(skel),1,1)),atol=1e-7)
    source = Rotation.from_euler('xyz',[[12,28,-9],[20,35,4]],degrees=True).as_matrix()
    all_positions=[]
    all_locals=[]
    for correction in [q,fixed]:
        poses=np.tile(np.eye(3),(2,len(skel),1,1))
        worlds={}
        for joint in skel.joint_list:
            if joint.name not in mapped:
                continue
            parent=next((a for a in joint.ancestors() if a.name in mapped),None)
            world=source@correction[joint.index]
            poses[:,joint.index]=(world if parent is None else
                                  np.swapaxes(worlds[parent.name],-1,-2)@world)
            worlds[joint.name]=world
        positions, world=forward_kinematics(
            poses,static_offsets_to_translations(skel.offsets(),2),skel.parent_indices())
        all_positions.append(positions)
        all_locals.append(poses)
        if correction is fixed:
            np.testing.assert_allclose(world[:,1],source,atol=1e-6)
    np.testing.assert_allclose(*all_positions,atol=1e-6)
    for j in range(len(skel)):
        steps=[np.swapaxes(a[0,j],-1,-2)@a[1,j] for a in all_locals]
        np.testing.assert_allclose(np.trace(steps[0]),np.trace(steps[1]),atol=1e-6)
    np.testing.assert_allclose(q[1],Rotation.from_euler('y',90,degrees=True).as_matrix())


def test_spine_roll_rejects_unsupported_or_unmapped_targets():
    skel=rig()
    q=np.tile(np.eye(3),(len(skel),1,1))
    with pytest.raises(ValueError,match='only supports'):
        anchor_spine_roll(skel,set(skel.joints),q,frozenset({'Hips'}))
    with pytest.raises(ValueError,match='mapped'):
        anchor_spine_roll(skel,{'UpperChest'},q,frozenset({'Spine'}))


def test_spine_roll_retains_the_original_constrained_direction():
    skel=rig()
    q=np.tile(np.eye(3),(len(skel),1,1))
    q[1]=Rotation.from_euler('xyz',[25,90,-12],degrees=True).as_matrix()
    fixed=anchor_spine_roll(skel,{'Spine','UpperChest'},q,frozenset({'Spine'}))
    np.testing.assert_allclose(fixed[1]@np.array([0.,1.,0.]),q[1]@np.array([0.,1.,0.]),atol=1e-7)
    np.testing.assert_allclose(fixed[[0,2,3,4]],q[[0,2,3,4]])
