"""
omnimo/core/skeleton.py

Defines the Joint and Skeleton types.
Loaded from sjs/unity_humanoid.yaml at import time.
Travels inside every MotionClip for its entire lifetime.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Joint
# ---------------------------------------------------------------------------

@dataclass
class Joint:
    """A single node in the SJS hierarchy.

    The `index` field permanently binds this joint to its column in the
    (T, J, 3, 3) pose array.  It never changes through any pipeline step.
    """
    name:     str
    index:    int                  # column index in pose / position arrays
    offset:   np.ndarray           # rest-pose offset from parent, shape (3,)
    parent:   Joint | None = field(default=None, repr=False)
    children: list[Joint]         = field(default_factory=list, repr=False)

    def is_root(self) -> bool:
        return self.parent is None

    def ancestors(self) -> Iterator[Joint]:
        """Yield joints from self up to (not including) root."""
        node = self.parent
        while node is not None:
            yield node
            node = node.parent

    def descendants(self) -> Iterator[Joint]:
        """BFS over all joints below this one."""
        queue = list(self.children)
        while queue:
            node = queue.pop(0)
            yield node
            queue.extend(node.children)


# ---------------------------------------------------------------------------
# Skeleton
# ---------------------------------------------------------------------------

@dataclass
class Skeleton:
    """
    Immutable joint hierarchy loaded from a YAML file.

    joint_list is in topological order (parent always before child).
    This order matches the J axis of all pose/position arrays.

    Example
    -------
    >>> skel = Skeleton.from_yaml('sjs/unity_humanoid.yaml')
    >>> skel.joint('LeftUpperArm').parent.name
    'LeftShoulder'
    >>> [(a.name, b.name) for a, b in skel.bones()][:3]
    [('Hips', 'Spine'), ('Spine', 'Chest'), ('Chest', 'UpperChest')]
    """

    joints:     dict[str, Joint]   # O(1) lookup by name
    root:       Joint
    joint_list: list[Joint]        # topological order, index == Joint.index
    source_file: Path

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> Skeleton:
        """Load a skeleton definition from YAML.

        The YAML must follow the schema in sjs/unity_humanoid.yaml.
        Researchers can copy that file and modify offsets / add joints
        to define a custom reference skeleton.
        """
        path = Path(path)
        # Explicit UTF-8 rather than the platform default: the bundled SJS
        # definition contains non-ASCII characters in its comments, and
        # open() would otherwise decode it with whatever the locale happens
        # to be — cp1252, cp949 — and raise on a machine that is not UTF-8.
        with open(path, encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return cls._build(data, source_file=path)

    @classmethod
    def from_hierarchy(
        cls,
        specs:       list[tuple[str, str | None, np.ndarray]],
        source_file: Path | None = None,
    ) -> Skeleton:
        """Build a Skeleton from an in-memory hierarchy description.

        This is the constructor used for *source* skeletons — the joint trees
        that live inside dataset files themselves (a BVH HIERARCHY block, an
        SMPL-X kinematic tree).  Those have no YAML on disk, but they still
        need to become real Skeletons so the visualizer can draw their bones
        and so FK can run on them unchanged.

        Parameters
        ----------
        specs : list of (name, parent_name, offset)
            One entry per joint, **in topological order** — every joint must
            appear after its parent.  A depth-first walk of a BVH HIERARCHY
            block produces exactly this order naturally, as does a BFS.
            ``parent_name`` is None for the root.  ``offset`` is the (3,)
            rest translation from the parent.
        source_file : path recorded for provenance, or None for in-memory
            skeletons that were never on disk.

        Returns
        -------
        Skeleton with indices assigned 0..N-1 in the order given.

        Raises
        ------
        ValueError
            If there is no root, more than one root, a parent that has not
            been seen yet (i.e. the input is not topologically ordered), or a
            duplicate joint name.
        """
        joints:     dict[str, Joint] = {}
        joint_list: list[Joint] = []
        root:       Joint | None = None

        for name, parent_name, offset in specs:
            if name in joints:
                raise ValueError(
                    f'Duplicate joint name {name!r}. Joint names must be unique '
                    f'within a skeleton — they are the key used for SJS mapping.'
                )

            joint = Joint(
                name=name,
                index=len(joint_list),        # index == position in this list
                offset=np.asarray(offset, dtype=np.float32),
            )

            if parent_name is None:
                if root is not None:
                    raise ValueError(
                        f'Skeleton has more than one root ({root.name!r} and '
                        f'{name!r}). Exactly one joint may have parent=None.'
                    )
                root = joint
            else:
                if parent_name not in joints:
                    raise ValueError(
                        f'Joint {name!r} names parent {parent_name!r}, which has not '
                        f'been defined yet. `specs` must be in topological order '
                        f'(every parent before its children).'
                    )
                joint.parent = joints[parent_name]
                joints[parent_name].children.append(joint)

            joints[name] = joint
            joint_list.append(joint)

        if root is None:
            raise ValueError(
                'No root joint found — every skeleton needs one joint with parent=None.'
            )

        return cls(
            joints=joints,
            root=root,
            joint_list=joint_list,
            source_file=source_file if source_file is not None else Path('<in-memory>'),
        )

    @classmethod
    def _build(cls, data: dict, source_file: Path) -> Skeleton:
        """Internal: build a Joint tree from a parsed SJS YAML dict.

        Unlike `from_hierarchy`, the YAML carries an **explicit** `index` per
        joint.  Those indices are a published contract — they are the column
        positions in every (T, J, ...) array and in every `.omni` file ever
        written — so they are honoured verbatim rather than re-derived from
        document order.  Sorting by them recovers the topological ordering
        that `from_hierarchy` then validates.
        """
        raw = data['joints']

        indices = [spec['index'] for spec in raw.values()]
        if sorted(indices) != list(range(len(raw))):
            raise ValueError(
                f'Skeleton YAML indices must be unique and contiguous 0..{len(raw) - 1}. '
                f'Got {len(set(indices))} distinct values in range '
                f'[{min(indices)}, {max(indices)}].'
            )

        # Sort by declared index so parents precede children, then delegate.
        ordered = sorted(raw.items(), key=lambda kv: kv[1]['index'])
        specs = [
            (name, spec.get('parent'), np.array(spec['offset'], dtype=np.float32))
            for name, spec in ordered
        ]
        return cls.from_hierarchy(specs, source_file=source_file)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def joint(self, name: str) -> Joint:
        """Look up a joint by name. Raises KeyError if not found."""
        return self.joints[name]

    def bones(self) -> list[tuple[Joint, Joint]]:
        """All (parent, child) pairs. Visualizer draws one bone per pair.

        Returns pairs in topological order so FK can iterate once.
        """
        return [
            (j.parent, j)
            for j in self.joint_list
            if j.parent is not None
        ]

    def parent_indices(self) -> np.ndarray:
        """(J,) int array of parent column indices. Root maps to -1.

        This is the form `omnimo.core._kinematics.forward_kinematics` consumes.
        Because `joint_list` is topologically ordered, the result satisfies
        `parent_indices[j] < j` for every non-root joint, which is the
        invariant FK relies on to resolve parents in a single forward pass.

        See `_kinematics` for the composition convention itself
        (`R_world[c] = R_world[p] @ R_local[c]`, column vectors).
        """
        idx = np.full(len(self.joint_list), -1, dtype=np.int32)
        for j in self.joint_list:
            if j.parent is not None:
                idx[j.index] = j.parent.index
        return idx

    def offsets(self) -> np.ndarray:
        """(J, 3) float32 array of rest-pose offsets."""
        out = np.zeros((len(self.joint_list), 3), dtype=np.float32)
        for j in self.joint_list:
            out[j.index] = j.offset
        return out

    # ------------------------------------------------------------------
    # Subsetting  (used by JointSelector)
    # ------------------------------------------------------------------

    def subset(self, names: list[str]) -> Skeleton:
        """Return a new Skeleton containing only the named joints.

        Hierarchy is preserved within the subset: each joint's parent
        becomes the nearest ancestor that is also in the subset.
        Indices are re-assigned 0..N-1 in topological order.
        """
        name_set = set(names)
        if self.root.name not in name_set:
            raise ValueError(
                f'Root joint "{self.root.name}" must be included in subset.'
            )

        # Build new joints in topological order
        new_joints: dict[str, Joint] = {}
        new_list: list[Joint] = []

        for old_j in self.joint_list:
            if old_j.name not in name_set:
                continue

            # Find nearest ancestor already in subset
            new_parent = None
            for anc in old_j.ancestors():
                if anc.name in new_joints:
                    new_parent = new_joints[anc.name]
                    break

            nj = Joint(
                name=old_j.name,
                index=len(new_list),          # re-index from 0
                offset=old_j.offset.copy(),
                parent=new_parent,
            )
            if new_parent is not None:
                new_parent.children.append(nj)

            new_joints[nj.name] = nj
            new_list.append(nj)

        new_root = new_joints[self.root.name]
        return Skeleton(
            joints=new_joints,
            root=new_root,
            joint_list=new_list,
            source_file=self.source_file,
        )

    def __len__(self) -> int:
        return len(self.joint_list)

    def __repr__(self) -> str:
        return f'Skeleton({len(self)} joints, root={self.root.name!r})'
