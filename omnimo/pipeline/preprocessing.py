"""List-wise motion transforms. Keep the returned Batch for clip reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
import numpy as np
from scipy.spatial.transform import Rotation

from .transforms import RepresentationConverter, Standardizer, Pipeline as CorePipeline, CoordinateTransform

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator, TransformerMixin
else:
    try:
        from sklearn.base import BaseEstimator, TransformerMixin
    except ImportError:
        class BaseEstimator:
            pass

        class TransformerMixin:
            pass


class Batch(list):
    """List with per-transform side information. Keep order and frame counts intact."""

    def __init__(self, items, state=()):
        super().__init__(items)
        self.state = state

    def with_values(self, items):
        """Attach model output matching this batch to its recovery information."""
        result = Batch(items, self.state)
        if [x.shape for x in result] != [x.shape for x in self]:
            raise ValueError("Keep one matching array per input clip")
        return result


def _push(X, items, name, state):
    return Batch(items, getattr(X,"state",()) + ((name,state),))


def _pop(X,name):
    if not getattr(X,"state",()) or X.state[-1][0] != name:
        raise ValueError(f"Keep the original Batch to undo {name}")
    return X.state[:-1], X.state[-1][1]


class _Step(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def fit_transform(self, X, y=None):
        return self.fit(X,y).transform(X)


class Pipeline(_Step):
    """Core composition with array stages. Use unsupervised steps only."""

    def __init__(self, steps):
        self.steps = steps

    def fit(self,X,y=None):
        self.pipeline_ = CorePipeline([(str(i),step) for i,step in enumerate(self.steps)])
        self.pipeline_.fit(X)
        return self

    def transform(self,X):
        return self.pipeline_.transform(X)

    def inverse_transform(self,X):
        return self.pipeline_.inverse_transform(X)


class Coordinates(_Step):
    """Convert from world coordinates and restore by summing parent offsets."""

    def __init__(self, space, root_joint=None):
        self.space = space
        self.root_joint = root_joint

    def transform(self,X):
        converted = CoordinateTransform(self.space,self.root_joint).transform(X)
        return Batch(converted,getattr(X,"state",()))

    def inverse_transform(self,X):
        clips = CoordinateTransform(self.space,self.root_joint).inverse_transform(X)
        return Batch(clips,getattr(X,"state",()))


def _layout(c):
    return (tuple(j.name for j in c.skeleton.joint_list),
            tuple(c.skeleton.parent_indices()), c.metadata.coordinate_space)


class ToArray(_Step):
    """Use the core converter. With rotations alone retain original positions
    separately for exact replay, including animated non-root translations.
    After editing rotations, use converter.decode with root for fresh static-offset FK.
    """

    def __init__(self, rotation="sixd", include_positions=False, layout="TJD"):
        self.rotation = rotation
        self.include_positions = include_positions
        self.layout = layout

    def fit(self,X,y=None):
        if not X:
            raise ValueError("Provide at least one clip")
        self.layout_ = _layout(X[0])
        self.converter_ = RepresentationConverter(rotation=self.rotation,
            include_positions=self.include_positions,layout=self.layout)
        self.converter_.fit(X)
        return self

    def transform(self,X):
        saved = []
        for c in X:
            if _layout(c) != self.layout_:
                raise ValueError("Joint order or coordinate space changed. Fit a separate pipeline.")
            template = replace(c,poses=c.poses[:0].copy(),positions=c.positions[:0].copy())
            saved.append((template,c.num_frames,None if self.include_positions else c.positions.copy()))
        return _push(X,self.converter_.transform(X),"ToArray",(repr(self.converter_),saved))

    def inverse_transform(self,X):
        state,(config,saved) = _pop(X,"ToArray")
        if self.rotation is None:
            raise ValueError("Positions lose orientation. Use sixd for inversion.")
        clips = []
        for a,(c,n,positions) in zip(X,saved,strict=True):
            if len(a)!=n or config!=repr(self.converter_) or _layout(c)!=self.layout_:
                raise ValueError("Use the original encoder and frame count")
            decoded = self.converter_.decode(a,c)
            if positions is not None:
                decoded = replace(decoded,positions=positions.copy(),metadata=replace(c.metadata))
            clips.append(decoded)
        return Batch(clips,state)


class SelectFeatures(_Step):
    """Select joints from (frames,joints,features) arrays, retaining omitted data."""

    def __init__(self, indices):
        self.indices = indices

    def transform(self,X):
        idx = list(self.indices)
        if not idx or len(set(idx)) != len(idx) or min(idx)<0:
            raise ValueError("Use distinct nonnegative joint indices")
        saved = []
        result = []
        for a in X:
            if a.ndim != 3 or max(idx)>=a.shape[1]:
                raise ValueError("Expected (frames,joints,features) with requested joints")
            mask = np.ones(a.shape[1],bool)
            mask[idx] = False
            saved.append((mask,a[:,mask]))
            result.append(a[:,idx])
        return _push(X,result,"SelectFeatures",(idx,saved))

    def inverse_transform(self,X):
        state,(idx,saved) = _pop(X,"SelectFeatures")
        result = []
        for a,(mask,rest) in zip(X,saved,strict=True):
            full = np.empty((len(a),len(mask),a.shape[2]),np.result_type(a,rest))
            full[:,idx],full[:,mask] = a,rest
            result.append(full)
        return Batch(result,state)


class Flatten(_Step):
    """Flatten trailing dimensions while keeping time and take boundaries."""

    def transform(self,X):
        return _push(X,(a.reshape(len(a),-1) for a in X),"Flatten",[a.shape for a in X])

    def inverse_transform(self,X):
        state,shapes = _pop(X,"Flatten")
        return Batch((a.reshape(s) for a,s in zip(X,shapes,strict=True)),state)


def _training(X):
    if not X or any(len(a)==0 for a in X):
        raise ValueError("Fit on nonempty training arrays")
    return np.concatenate(X,axis=0).astype(float,copy=False)


class RemoveConstants(_Step):
    """Drop training constants. Reject unseen variation to avoid losing test values."""

    def fit(self,X,y=None):
        data = _training(X)
        if data.ndim != 2:
            raise ValueError("Flatten before removing constants")
        self.keep_ = np.ptp(data,axis=0)!=0
        self.constants_ = data[0,~self.keep_]
        return self

    def transform(self,X):
        result = []
        for a in X:
            if np.any(a[:,~self.keep_] != self.constants_):
                raise ValueError("A training constant changed. Omit RemoveConstants.")
            result.append(a[:,self.keep_])
        return Batch(result,getattr(X,"state",()))

    def inverse_transform(self,X):
        result = []
        for a in X:
            full = np.empty((len(a),len(self.keep_)))
            full[:,self.keep_] = a
            full[:,~self.keep_] = self.constants_
            result.append(full)
        return Batch(result,getattr(X,"state",()))



class StandardScaler(_Step):
    """Carry batch metadata through the core frame-weighted Standardizer."""

    def __init__(self, eps=1e-6):
        self.eps = eps

    def fit(self,X,y=None):
        if self.eps <= 0:
            raise ValueError("Set eps above zero for constant inputs")
        self.stats_ = Standardizer(self.eps).fit(X)
        return self

    def transform(self,X):
        return Batch(self.stats_.transform(X),getattr(X,"state",()))

    def inverse_transform(self,X):
        return Batch(self.stats_.inverse_transform(X),getattr(X,"state",()))


@dataclass
class RootTrack:
    """Y-up, +Z forward. Distances per frame in clip units and yaw in radians."""
    origin: np.ndarray
    facing: float
    delta: np.ndarray
    turn: np.ndarray
    fps: float
    frame: str

    def recover(self):
        yaw = self.facing + np.r_[0.,np.cumsum(self.turn)]
        basis = Rotation.from_euler("Y", yaw[:, None]).as_matrix()
        delta = self.delta
        if self.frame == "body":
            delta = (basis[:-1] @ delta[...,None])[...,0]
        path = self.origin + np.vstack((np.zeros(3),np.cumsum(delta,axis=0)))
        return path,basis


class RootMotion(_Step):
    """Remove heading and origin. Access per-clip tracks via result.tracks.
    Body deltas use the previous heading. Requires Y up and +Z local forward.
    """

    def __init__(self, frame="body"):
        self.frame = frame

    def transform(self,X):
        if self.frame not in ("world","body"):
            raise ValueError("Choose world or body deltas")
        tracks = []
        clips = []
        for c in X:
            if not len(c) or c.metadata.coordinate_space!="world":
                raise ValueError("Provide nonempty world-space clips")
            j = c.skeleton.root.index
            path = c.positions[:,j].astype(float)
            forward = c.poses[:,j,:,2].astype(float)
            if np.any(np.hypot(forward[:,0],forward[:,2])<1e-7):
                raise ValueError("Vertical forward vector has undefined heading")
            yaw = np.unwrap(np.arctan2(forward[:,0],forward[:,2]))
            inv = Rotation.from_euler("Y", -yaw[:, None]).as_matrix()
            delta = np.diff(path,axis=0)
            if self.frame=="body":
                delta = (inv[:-1] @ delta[...,None])[...,0]
            tracks.append(RootTrack(path[0].copy(),float(yaw[0]),delta,np.diff(yaw),c.fps,self.frame))
            poses = c.poses.copy()
            poses[:,j] = inv @ poses[:,j]
            positions = (c.positions-path[:,None]) @ inv.transpose(0,2,1)
            clips.append(replace(c,poses=poses,positions=positions.astype(np.float32),
                metadata=replace(c.metadata,coordinate_space="root_relative",root_joint=c.skeleton.root.name)))
        result = _push(X,clips,"RootMotion",tracks)
        result.tracks = tracks
        return result

    def inverse_transform(self,X):
        state,tracks = _pop(X,"RootMotion")
        clips = []
        for c,track in zip(X,tracks,strict=True):
            path,basis = track.recover()
            if len(c)!=len(path) or c.fps!=track.fps:
                raise ValueError("Root track timing changed")
            j = c.skeleton.root.index
            poses = c.poses.copy()
            poses[:,j] = basis @ poses[:,j]
            positions = c.positions @ basis.transpose(0,2,1) + path[:,None]
            clips.append(replace(c,poses=poses,positions=positions.astype(np.float32),fps=track.fps,
                metadata=replace(c.metadata,coordinate_space="world",root_joint=None)))
        return Batch(clips,state)

