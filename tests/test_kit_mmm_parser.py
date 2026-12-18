"""KIT basis and release-contract tests without the external model asset."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core._kinematics import forward_kinematics
from omnimo.core.skeleton import Skeleton
from omnimo.parsers.base import RawMotion
from omnimo.parsers.c3d_clock import C3DClock
from omnimo.parsers.datasets.kit_mmm import KitMmmParser


def release_raw():
    names = {
        prefix + axis + "_joint"
        for prefix in ("BP", "BT", "BLN", "BUN", "LS", "RS", "LH", "RH", "LA", "RA")
        for axis in "xyz"
    }
    names |= {
        side + joint + "_joint"
        for side in ("L", "R")
        for joint in ("Ex", "Ez", "Wx", "Wy", "Kx", "Fx", "Mrot")
    }
    observed = sorted(names)
    names |= set(KitMmmParser.SJS_MAPPING)
    names = ["root_joint"] + sorted(names - {"root_joint"})
    offsets = np.random.default_rng(9).normal(size=(len(names), 3)) * 0.1
    offsets[0] = 0
    skeleton = Skeleton.from_hierarchy(
        [(n, None if i == 0 else "root_joint", offsets[i]) for i, n in enumerate(names)]
    )
    rotations = (
        Rotation.from_rotvec(np.random.default_rng(2).normal(size=(2 * len(names), 3)) * 0.2)
        .as_matrix()
        .reshape(2, len(names), 3, 3)
        .astype(np.float32)
    )
    translations = np.broadcast_to(offsets, (2, *offsets.shape)).copy().astype(np.float32)
    translations[:, 0] = [1, 2, 3]
    return RawMotion(
        100.0,
        skeleton,
        rotations,
        translations,
        metadata={
            "observed_dofs": observed,
            "rest_frames": np.tile(np.eye(3), (len(names), 1, 1)).tolist(),
        },
    )


def test_kit_basis_preserves_physical_fk_and_model_dependency(monkeypatch, tmp_path):
    raw = release_raw()
    monkeypatch.setattr(
        "omnimo.parsers.datasets.kit_mmm.read_c3d_clock",
        lambda path: C3DClock(100.0, 2, str(path), "h", "p"),
    )
    monkeypatch.setattr(
        "omnimo.parsers.datasets.kit_mmm.read_mmm", lambda *args, **kw: deepcopy(raw)
    )
    parser = KitMmmParser(tmp_path / "mmm.xml")
    parsed = parser.parse_raw(tmp_path / "00001_mmm.xml")
    parents = np.array([-1] + [0] * (len(raw.source_skeleton) - 1))
    old_pos, old_rot = forward_kinematics(raw.local_rotations, raw.local_translations, parents)
    pos, rot = forward_kinematics(parsed.local_rotations, parsed.local_translations, parents)
    basis = np.array(parsed.metadata["source_basis_from_mmm"])
    np.testing.assert_allclose(pos, old_pos @ basis.T, atol=1e-6)
    np.testing.assert_allclose(rot, basis @ old_rot @ basis.T, atol=1e-6)
    sjs_pos, _ = parser._to_sjs_basis(pos, rot)
    np.testing.assert_allclose(sjs_pos, old_pos[..., [0, 2, 1]], atol=1e-6)
    assert parser._cache_dependencies(tmp_path / "00001_mmm.xml")["mmm_model"] == parser.model_path
    assert (
        parser._cache_dependencies(tmp_path / "00001_mmm.xml")["c3d_clock"].name == "00001_raw.c3d"
    )
    assert not parsed.has_hands and "Chest" not in parser.SJS_MAPPING.values()
    assert "rest_frames" not in parsed.metadata


def test_kit_refuses_different_44_dof_release(monkeypatch, tmp_path):
    raw = release_raw()
    raw.metadata["observed_dofs"][0] = "unexpected_joint"
    monkeypatch.setattr(
        "omnimo.parsers.datasets.kit_mmm.read_c3d_clock",
        lambda path: C3DClock(100.0, 2, str(path), "h", "p"),
    )
    monkeypatch.setattr("omnimo.parsers.datasets.kit_mmm.read_mmm", lambda *args, **kw: raw)
    with pytest.raises(ValueError, match="DOF names"):
        KitMmmParser(tmp_path / "mmm.xml").parse_raw(tmp_path / "00001_mmm.xml")
