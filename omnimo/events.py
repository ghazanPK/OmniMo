"""World-space contact estimates and offline diagnostics for arbitrary rigs."""

from collections.abc import Iterable
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np

from typing import Protocol

from .core.clip import MotionClip


class NativeTrack(Protocol):
    names: list[str]
    parents: list[int]
    positions: np.ndarray
    fps: float
    units: str
    up: str

    def __len__(self) -> int: ...


Track = MotionClip | NativeTrack


def _units(clip: Track) -> str:
    if isinstance(clip, MotionClip):
        return clip.metadata.tags.get("units", "m")
    return clip.units


@dataclass
class _Trace:
    distance: np.ndarray
    speed: np.ndarray
    mask: np.ndarray


def _measure(
    clip: Track,
    joints: Iterable[str],
    ground: float | None,
    *,
    height: float | None = None,
    speed: float | None = None,
    min_frames: int = 1,
) -> tuple[dict[str, _Trace | None], float, float]:
    scale = {"m": 1, "cm": 100, "mm": 1000}.get(_units(clip).lower())
    h = height if height is not None else 0.05 * (scale or 1)
    v = speed if speed is not None else 0.2 * (scale or 1)
    if not np.isfinite([h, v]).all() or min(h, v) < 0:
        raise ValueError("Use finite nonnegative height and speed thresholds.")
    if not isinstance(min_frames, int) or min_frames < 1:
        raise ValueError("Set min_frames to a positive integer.")
    if ground is not None and not np.isfinite(ground):
        raise ValueError("Use a finite ground coordinate or None for unknown ground.")

    names = [joints] if isinstance(joints, str) else list(joints)
    traces: dict[str, _Trace | None] = dict.fromkeys(names)
    if isinstance(clip, MotionClip):
        tags = clip.metadata.tags
        if clip.metadata.coordinate_space != "world":
            return traces, h, v
        joint_names = [joint.name for joint in clip.skeleton.joint_list]
        available = set(tags.get("mapped_joints", joint_names))
        up = tags.get("up", "Y")
    else:
        joint_names = list(clip.names)
        available = set(joint_names)
        up = clip.up
    axis = up.upper().removeprefix("+")
    if (
        ground is None
        or axis not in ("X", "Y", "Z")
        or (scale is None and (height is None or speed is None))
        or len(clip) < 2
        or not np.isfinite(clip.fps)
        or clip.fps <= 0
    ):
        return traces, h, v

    positions = clip.positions
    for name in traces:
        if name not in available or joint_names.count(name) != 1:
            continue
        xyz = positions[:, joint_names.index(name)]
        if not np.isfinite(xyz).all():
            continue
        distance = np.abs(xyz[:, "XYZ".index(axis)] - ground)
        rates = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * clip.fps
        velocity = np.r_[rates[0], rates]
        mask = (distance <= h) & (velocity <= v)
        if min_frames > 1:
            edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
            for start, stop in edges.reshape(-1, 2):
                if stop - start < min_frames:
                    mask[start:stop] = False
        traces[name] = _Trace(distance, velocity, mask)
    return traces, h, v


def contacts(
    clip: Track, joints: Iterable[str], *, ground: float | None = None, **kwargs
) -> dict[str, np.ndarray | None]:
    """Return a boolean vector per joint, or None where evidence is unavailable.

    Core clips use world positions in metres with Y up unless metadata.tags
    overrides units or up. A mapped_joints list limits observations. Native
    clips supply names, units and up directly. Use world-space tracks only.

    Supply a horizontal ground plane as a coordinate along the positive X, Y or
    Z up axis. Choose a marker near the sole. The inclusive limits are height
    (absolute plane distance in clip units) and speed (3D displacement from
    the previous frame times FPS, in clip units per second). Frame zero uses
    the first forward interval. Defaults are 5 cm and 20 cm/s for m, cm or mm.
    For other units specify both limits explicitly. Set min_frames to discard
    shorter runs without smoothing or filling gaps (default 1).

    Unknown ground, axis, scale without limits, missing or ambiguous names,
    nonfinite tracks and insufficient timing yield None. An all-False vector
    means the joint was measured and no frame qualified. This heuristic
    estimates stationary contact and rejects fast slides.
    """
    traces, _, _ = _measure(clip, joints, ground, **kwargs)
    return {key: None if t is None else t.mask for key, t in traces.items()}


def contact_indices(
    clip: Track, joints: Iterable[str], *, ground: float | None = None, **kwargs
) -> dict[str, np.ndarray | None]:
    """Zero-based indices of all contact frames, using the options of contacts."""
    masks = contacts(clip, joints, ground=ground, **kwargs)
    return {k: None if m is None else np.flatnonzero(m) for k, m in masks.items()}


def plot_contacts(
    clip: Track, joints: Iterable[str], path: str | Path, *,
    ground: float | None = None, **kwargs
) -> Path:
    """Create a new SVG with a contact timeline and two threshold plots per joint.

    Uses the same options as contacts. Each signal has its own linear scale
    from zero to the displayed maximum. No browser or plotting extra needed.
    """
    traces, h, v = _measure(clip, joints, ground, **kwargs)
    path = Path(path)
    if path.suffix.lower() != ".svg":
        raise ValueError("Choose a new filename ending in .svg.")
    units = escape(_units(clip))
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{90+200*len(traces)}" '
        'font-family="sans-serif" font-size="14" fill="#173543">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="16" y="24">Contact (green) · limits (dashed) · {clip.fps:g} fps · '
        f'ground {ground} {units} · minimum {kwargs.get("min_frames", 1)} frames</text>',
    ]
    for i, (name, trace) in enumerate(traces.items()):
        y = 62 + 200 * i
        lines.append(f'<text x="16" y="{y}">{escape(name)}</text>')
        if trace is None:
            lines.append(f'<text x="250" y="{y+22}">Unavailable</text>')
            continue
        width = 600 / len(clip)
        lines.append(f'<rect x="250" y="{y+4}" width="600" height="12" fill="#dae3eb"/>')
        for frame in np.flatnonzero(trace.mask):
            lines.append(f'<rect x="{250+frame*width}" y="{y+4}" width="{width}" '
                         'height="12" fill="#00845b"/>')
        for j, (label, values, limit) in enumerate([
            (f"Distance ({units})", trace.distance, h),
            (f"Speed ({units}/s)", trace.speed, v),
        ]):
            base = y + 80 + j * 64
            maximum = max(values.max(), limit) or 1
            level = base - 50 * limit / maximum
            points = " ".join(
                f"{250+(k+0.5)*width:.3f},{base-50*value/maximum:.3f}"
                for k, value in enumerate(values)
            )
            lines.extend([
                f'<text x="16" y="{base-26}">{label}</text>',
                f'<text x="16" y="{base-6}">0–{maximum:.4g} · limit {limit:g}</text>',
                f'<path d="M250 {base}h600" stroke="#dae3eb"/>',
                f'<polyline points="{points}" fill="none" stroke="#1364a0" stroke-width="2"/>',
                f'<path d="M250 {level}h600" stroke="#a73a13" stroke-dasharray="5 3"/>',
            ])
        for tick in range(5):
            seconds = tick * len(clip) / (4 * clip.fps)
            lines.append(f'<text x="{250+150*tick}" y="{y+166}" '
                         f'text-anchor="middle">{seconds:.3g} s</text>')
    lines.append("</svg>")
    with path.open("x", encoding="utf-8") as output:
        output.write("\n".join(lines))
    return path

