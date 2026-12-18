"""tests/test_skeleton.py"""

import numpy as np
import pytest

from omnimo.sjs import SJS_YAML
from omnimo.core.skeleton import Skeleton


@pytest.fixture
def skel():
    return Skeleton.from_yaml(SJS_YAML)


def test_load_sjs(skel):
    assert skel.root.name == 'Hips'
    assert len(skel) == 52


def test_topological_order(skel):
    """Every parent must appear before its children."""
    seen = set()
    for j in skel.joint_list:
        if j.parent:
            assert j.parent.name in seen, \
                f'{j.name} appears before parent {j.parent.name}'
        seen.add(j.name)


def test_indices_are_unique_and_contiguous(skel):
    indices = [j.index for j in skel.joint_list]
    assert sorted(indices) == list(range(len(skel)))


def test_bones_returns_parent_child_pairs(skel):
    bones = skel.bones()
    assert len(bones) == len(skel) - 1
    for parent, child in bones:
        assert child.parent is parent


def test_parent_indices_root_is_minus_one(skel):
    pi = skel.parent_indices()
    assert pi[skel.root.index] == -1


def test_offsets_shape(skel):
    off = skel.offsets()
    assert off.shape == (len(skel), 3)
    assert off.dtype == np.float32


def test_subset_preserves_hierarchy(skel):
    names = ['Hips', 'Spine', 'Chest', 'LeftUpperArm', 'LeftLowerArm', 'LeftHand']
    sub = skel.subset(names)
    assert len(sub) == len(names)
    lua = sub.joint('LeftUpperArm')
    assert lua.parent is not None


def test_subset_reindexes_contiguously(skel):
    sub = skel.subset(['Hips', 'Spine', 'Neck', 'Head'])
    indices = [j.index for j in sub.joint_list]
    assert sorted(indices) == list(range(len(sub)))


def test_joint_ancestors(skel):
    head = skel.joint('Head')
    ancestors = list(head.ancestors())
    assert ancestors[0].name == 'Neck'
    assert ancestors[-1].name == 'Hips'


def test_joint_descendants(skel):
    hips = skel.root
    descs = list(hips.descendants())
    assert len(descs) == len(skel) - 1
