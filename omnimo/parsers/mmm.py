"""Strict legacy MMM motion reader using an explicit external Simox model.

The model is not distributed by OmniMo. Static transform children multiply in
XML order, then the joint's axis rotation applies. Winter Height scales model
translations; RootPosition is already world millimetres and is not scaled.
No anatomical mapping or clean-reference acceptance is implied by this reader.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from omnimo.core.skeleton import Skeleton
from omnimo.parsers.base import RawMotion
from omnimo.parsers.c3d_clock import C3DClock


def _numbers(text: str | None, count: int, label: str) -> np.ndarray:
    try:
        values = np.array([float(v) for v in (text or "").split()])
    except ValueError as error:
        raise ValueError(f"{label}: invalid numeric values") from error
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"{label}: expected {count} finite values")
    return values


def _transform(node: ET.Element | None) -> np.ndarray:
    result = np.eye(4)
    if node is None:
        return result
    for part in node:
        unit = part.get("units", part.get("unit"))
        value = np.eye(4)
        if part.tag == "Matrix4x4":
            rows = [part.find(f"row{i}") for i in range(1, 5)]
            if any(row is None for row in rows):
                raise ValueError("MMM model matrix needs four rows")
            value = np.array(
                [
                    [float(row.attrib[f"c{i}"]) for i in range(1, 5)]
                    for row in rows
                    if row is not None
                ]
            )
        elif part.tag == "Translation":
            value[:3, 3] = [float(part.attrib[a]) for a in "xyz"]
        elif part.tag == "rollpitchyaw":
            if unit not in ("degree", "radian"):
                raise ValueError("MMM model RPY needs explicit degree/radian units")
            value[:3, :3] = Rotation.from_euler(
                "xyz",
                [float(part.attrib[a]) for a in ("roll", "pitch", "yaw")],
                degrees=unit == "degree",
            ).as_matrix()
        else:
            raise ValueError(f"Unsupported MMM model transform {part.tag!r}")
        if part.tag in ("Matrix4x4", "Translation"):
            if unit not in (None, "mm", "m"):
                raise ValueError(f"Unsupported MMM model distance unit {unit!r}")
            value[:3, 3] *= 0.001 if unit != "m" else 1.0
        result = result @ value
    rotation = result[:3, :3]
    if (
        not np.isfinite(result).all()
        or not np.allclose(result[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
    ):
        raise ValueError("MMM model transform is not a finite rigid transform")
    # Published decimal matrices have ~1e-6 orthogonality error. Project that
    # rounding only; larger distortion/reflection is refused above.
    result[:3, :3] = Rotation.from_matrix(rotation).as_matrix()
    return result


@dataclass
class MmmModel:
    """Topologically ordered external model; lengths in metres at Height=1."""

    names: list[str]
    parents: list[int]
    transforms: np.ndarray
    axes: np.ndarray
    kinds: list[str]
    path: Path
    sha256: str


def read_model(path: str | Path) -> MmmModel:
    path = Path(path)
    contents = path.read_bytes()
    doc = ET.fromstring(contents)
    elements = doc.findall("RobotNode")
    nodes = {n.attrib["name"]: n for n in elements}
    if not nodes or len(nodes) != len(elements):
        raise ValueError("MMM model has missing/duplicate RobotNode names")
    names: list[str] = []
    parents: list[int] = []

    def visit(name: str, parent: int) -> None:
        if name in names or name not in nodes:
            raise ValueError("MMM model has a cycle, duplicate parent or missing child")
        index = len(names)
        names.append(name)
        parents.append(parent)
        for child in nodes[name].findall("Child"):
            visit(child.attrib["name"], index)

    visit(doc.attrib["RootNode"], -1)
    if len(names) != len(nodes):
        raise ValueError("MMM model has unreachable nodes")
    transforms = np.stack([_transform(nodes[n].find("Transform")) for n in names])
    axes = np.zeros((len(names), 3))
    kinds = []
    for i, name in enumerate(names):
        joint = nodes[name].find("Joint")
        kind = joint.get("type") if joint is not None else "fixed"
        if kind not in ("fixed", "revolute", "prismatic"):
            raise ValueError(f"Unsupported MMM joint type {kind!r}")
        if joint is not None:
            if float(joint.get("offset", "0")) != 0 or joint.find("Offset") is not None:
                raise ValueError("MMM joint offsets are not supported")
        if kind == "revolute":
            assert joint is not None
            axis = joint.find("axis")
            if axis is None:
                raise ValueError(f"{name}: missing revolute axis")
            axes[i] = [float(axis.attrib[a]) for a in "xyz"]
            if not np.isfinite(axes[i]).all() or not np.isclose(np.linalg.norm(axes[i]), 1.0):
                raise ValueError(f"{name}: revolute axis must have unit length")
        kinds.append(str(kind))
    return MmmModel(
        names, parents, transforms, axes, kinds, path, hashlib.sha256(contents).hexdigest()
    )


def _timestamp_clock(text: list[str], clock: C3DClock | None) -> tuple[float, float]:
    times = np.array([float(value) for value in text])
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("MMM timestamps must form a uniform increasing clock")
    if clock is None:
        step = (times[-1] - times[0]) / (len(times) - 1)
        errors = np.abs(times - (times[0] + np.arange(len(times)) * step))
        if errors.max() > 2e-5:
            raise ValueError("MMM timestamps must form a uniform clock (20 us tolerance)")
        return 1.0 / step, float(errors.max())
    if clock.frames != len(times) or not np.isfinite(clock.fps) or clock.fps <= 0:
        raise ValueError("MMM frame count or source clock disagrees with C3D")
    errors = np.abs(times - (times[0] + np.arange(len(times)) / clock.fps))
    # MMM writers print significant decimal digits, not exact sample times.
    # Accept only each printed number's rounding interval, never a new clock.
    quantums = np.array(
        [float(Decimal(10) ** int(Decimal(value).as_tuple().exponent)) / 2 for value in text]
    )
    bounds = np.minimum(quantums, 0.05 / clock.fps) + 1e-10
    if np.any(errors > bounds):
        raise ValueError(
            "MMM timestamps disagree with the verified C3D clock beyond decimal rounding"
        )
    return clock.fps, float(errors.max())


def read_mmm(
    path: str | Path, model_path: str | Path, *, source_clock: C3DClock | None = None
) -> RawMotion:
    """Read legacy MMM in its original Z-up basis; no SJS mapping or axis guess.

    Only Winter Height/Mass is supported. Unobserved model joints stay at
    rest; observed prismatic DOFs and irregular clocks are explicitly refused.
    With an explicit verified C3D clock, require matching frame count and
    decimal-rounded timestamps on that exact grid. Otherwise the generic
    reader retains its strict timestamp-derived clock. No rates are snapped.
    Static rest rotations are baked into local zero-rest frames, preserving
    every physical joint pivot. Source rotations can be recovered using the
    recorded rest frames. Returned lengths/translations are in metres.
    """
    path = Path(path)
    model = read_model(model_path)
    source_bytes = path.read_bytes()
    doc = ET.fromstring(source_bytes)
    motions = doc.findall("Motion")
    if len(motions) != 1:
        raise ValueError("MMM input must contain exactly one Motion")
    motion = motions[0]
    if Path(motion.findtext("Model/File") or "").name != model.path.name:
        raise ValueError("MMM motion names a different model file")
    processor = motion.find("ModelProcessorConfig")
    if (
        processor is None
        or processor.get("type") != "Winter"
        or sorted(child.tag for child in processor) != ["Height", "Mass"]
    ):
        raise ValueError("Only MMM Winter Height/Mass processing is supported")
    height = float(processor.findtext("Height") or "nan")
    mass = float(processor.findtext("Mass") or "nan")
    if not np.isfinite([height, mass]).all() or height <= 0 or mass <= 0:
        raise ValueError("MMM Winter Height/Mass must be finite and positive")
    observed = [n.attrib["name"] for n in motion.findall("JointOrder/Joint")]
    if not observed or len(observed) != len(set(observed)) or set(observed) - set(model.names):
        raise ValueError("MMM JointOrder has missing, duplicate or unknown names")
    indices = [model.names.index(name) for name in observed]
    if any(model.kinds[i] != "revolute" for i in indices):
        raise ValueError("Only observed revolute MMM DOFs are supported")
    frames = motion.findall("MotionFrames/MotionFrame")
    if len(frames) < 2:
        raise ValueError("MMM needs at least two timestamps to establish its clock")
    time_text = [f.findtext("Timestep") or "nan" for f in frames]
    fps, rounding_error = _timestamp_clock(time_text, source_clock)
    times = np.array([float(value) for value in time_text])
    positions = (
        np.stack([_numbers(f.findtext("RootPosition"), 3, "RootPosition") for f in frames]) / 1000
    )
    angles = np.stack([_numbers(f.findtext("RootRotation"), 3, "RootRotation") for f in frames])
    values = np.stack(
        [_numbers(f.findtext("JointPosition"), len(indices), "JointPosition") for f in frames]
    )
    q = np.zeros((len(frames), len(model.names)))
    q[:, indices] = values
    dynamic = Rotation.from_rotvec((q[..., None] * model.axes).reshape(-1, 3)).as_matrix()
    dynamic = dynamic.reshape(len(frames), len(model.names), 3, 3)
    rest = np.zeros((len(model.names), 3, 3))
    offsets = np.zeros((len(model.names), 3))
    for j, parent in enumerate(model.parents):
        parent_frame = np.eye(3) if parent < 0 else rest[parent]
        rest[j] = parent_frame @ model.transforms[j, :3, :3]
        offsets[j] = parent_frame @ model.transforms[j, :3, 3] * height
    rotations = rest @ dynamic @ np.swapaxes(rest, -1, -2)
    root_rotation = Rotation.from_euler("xyz", angles).as_matrix()
    rotations[:, 0] = root_rotation @ rotations[:, 0]
    translations = np.broadcast_to(offsets, (len(frames), *offsets.shape)).copy()
    translations[:, 0] = positions + root_rotation @ offsets[0]
    skeleton = Skeleton.from_hierarchy(
        [
            (name, None if parent < 0 else model.names[parent], offsets[j])
            for j, (name, parent) in enumerate(zip(model.names, model.parents))
        ],
        source_file=model.path,
    )
    return RawMotion(
        fps,
        skeleton,
        rotations.astype(np.float32),
        translations.astype(np.float32),
        has_hands=False,
        metadata={
            "sequence_id": path.name.removesuffix("_mmm.xml"),
            "subject_id": motion.get("name"),
            "source_format": "mmm",
            "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "model_sha256": model.sha256,
            "model_path": str(model.path),
            "height_m": height,
            "mass_kg": mass,
            "observed_dofs": observed,
            "rest_frames": rest.tolist(),
            "time_start_s": float(times[0]),
            "time_end_s": float(times[-1]),
            "clock_method": (
                "verified original C3D POINT clock"
                if source_clock
                else "uniform legacy MMM timestamps"
            ),
            "source_clock": asdict(source_clock) if source_clock else None,
            "max_timestamp_rounding_error_s": rounding_error,
            "dense_fingers_observed": False,
        },
    )
