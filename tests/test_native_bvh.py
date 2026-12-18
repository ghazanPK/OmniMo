"""Synthetic, non-humanoid rig with interleaved and sparse channel layouts."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import omnimo as om
from omnimo.pipeline import CoordinateTransform, FpsResampler, Pipeline, RepresentationConverter, Standardizer


@pytest.fixture
def path(tmp_path):
    source = tmp_path / "turning robot.BVH"
    source.write_text("""HIERARCHY
ROOT Platform
{
 OFFSET 1 2 3
 CHANNELS 6 Zposition Yrotation Xposition Zrotation Yposition Xrotation
 JOINT Pivot
 {
  OFFSET 1 0 0
  CHANNELS 6 Yposition Zposition Xposition Xrotation Yrotation Zrotation
  JOINT Grip
  {
   OFFSET 1 4 2
   CHANNELS 3 Zrotation Xrotation Yrotation
   End Site
   {
    OFFSET -2 0 3
   }
  }
 }
}
MOTION
Frames: 3
Frame Time: 0.016667
1 720 2 0 3 -25 0 0 1 90 20 1 -30 80 50
4 750 3 0 6 33 1 0 1 34 90 12 0 10 20
8 780 4 0 5 12 2 0 1 10 15 25 0 24 0
""", encoding="utf-8")
    return source


def test_native_roundtrip(path, tmp_path):
    clip = om.load(path)
    assert clip.metadata.tags["units"] == "unknown"
    assert clip.metadata.tags["handedness"] == "unknown"
    assert clip.metadata.tags["up"] == "unknown"
    assert clip.fps == 1 / 0.016667
    np.testing.assert_array_equal(clip.positions[:, 0], [[2, 3, 1], [3, 6, 4], [4, 5, 8]])
    clip.save(tmp_path / "temp.OMNI")
    saved = om.load(tmp_path / "temp.OMNI")
    result = om.load(saved.to_bvh(tmp_path / "result.bvh"))
    assert result.metadata.tags["native_bvh"] == clip.metadata.tags["native_bvh"]
    assert result.metadata.tags["native_bvh"]["end_sites"] == ["Grip_EndSite"]
    np.testing.assert_array_equal(result.skeleton.offsets(), clip.skeleton.offsets())
    np.testing.assert_array_equal(result.metadata.tags["_native_values"], clip.metadata.tags["_native_values"])
    np.testing.assert_allclose(result.positions, clip.positions, atol=2e-6)
    np.testing.assert_allclose(result.poses, clip.poses, atol=2e-6)
    assert result.fps == clip.fps


def test_edit_and_slice(path, tmp_path):
    clip = om.load(path)
    original = path.read_bytes()
    shorter = clip[1:].copy()
    shorter.positions += np.array([3, 4, 5], dtype=np.float32)
    shorter.poses[0, 2] = np.eye(3)
    with pytest.raises(FileExistsError):
        shorter.to_bvh(path)
    assert path.read_bytes() == original
    assert clip.positions[1, 0, 0] == 3
    result = om.load(shorter.to_bvh(tmp_path / "edited.bvh"))
    np.testing.assert_allclose(result.poses, shorter.poses, atol=2e-6)
    np.testing.assert_allclose(result.positions[:, 0], shorter.positions[:, 0])
    assert result.metadata.tags["_native_values"][0, 1] == 750
    assert len(result[-1]) == 1


def test_sparse(path, tmp_path):
    text = path.read_text().replace("3 Zrotation Xrotation Yrotation", "3 Zrotation Xrotation Yposition")
    text = text.replace("6 Yposition Zposition Xposition Xrotation Yrotation Zrotation",
                        "4 Yposition Zposition Xposition Xrotation")
    for old, new in [("90 20 1", "90"), ("34 90 12", "34"), ("10 15 25", "10")]:
        text = text.replace(old, new)
    path.write_text(text)
    clip = om.load(path)
    clip.poses[0, 2] = Rotation.from_euler("ZX", [33, 165], degrees=True).as_matrix()
    clip.poses[0, 1] = Rotation.from_euler("X", 30, degrees=True).as_matrix()
    result = om.load(clip.to_bvh(tmp_path / "sparse.bvh"))
    np.testing.assert_allclose(result.poses, clip.poses, atol=2e-6)
    clip.poses[0, 1] = Rotation.from_euler("Z", 15, degrees=True).as_matrix()
    with pytest.raises(ValueError, match="exceeds"):
        clip.to_bvh(tmp_path / "invalid.bvh")


@pytest.mark.parametrize("rate", [0.5, 1.5])
def test_saved_coordinate_recovery(path, tmp_path, rate):
    clip = om.load(path)
    transform = CoordinateTransform("root_relative", "Pivot")
    relative = transform.fit_transform([clip])[0]
    sample = FpsResampler(clip.fps * rate)
    sampled = sample.transform([relative])[0]
    target = tmp_path / "sampled.omni"
    sampled.save(target)
    with pytest.raises(FileExistsError):
        sampled.save(target)
    world = transform.inverse_transform([om.load(target)])[0]
    np.testing.assert_allclose(world.positions, sample.transform([clip])[0].positions, atol=2e-6)
    assert len(om.load(world.to_bvh(tmp_path / "out.bvh"))) == len(world)


def test_extra_frame(path):
    path.write_text(path.read_text().replace("Frames: 3", "Frames: 2"))
    with pytest.raises(ValueError, match="frame"):
        om.load(path)


def test_existing_core_composes_arrays(path):
    clip = om.load(path)
    pipeline = Pipeline([("sixd", RepresentationConverter("sixd")), ("scale", Standardizer())])
    joint = pipeline.fit_transform([clip, clip[:1]])
    separate = pipeline.fit([clip, clip[:1]]).transform([clip, clip[:1]])
    for a, b in zip(joint, separate, strict=True):
        np.testing.assert_allclose(a, b)


def test_failed_replacement_keeps_export(path, tmp_path):
    target = tmp_path / "safe.omni"
    clip = om.load(path)
    clip.save(target)
    original = target.read_bytes()
    clip.metadata.tags["invalid"] = object()
    with pytest.raises(TypeError):
        clip.save(target, overwrite=True)
    assert target.read_bytes() == original


def test_euler_dataframe_column_axes(path):
    clip = om.load(path)
    frame = clip.to_dataframe(joints=["Grip"], channels="rotation_euler")
    values = frame[["Grip_Zrotation", "Grip_Xrotation", "Grip_Yrotation"]]
    np.testing.assert_allclose(
        Rotation.from_euler("ZXY", values.to_numpy(), degrees=True).as_matrix(),
        clip.poses[:, 2], atol=2e-6,
    )
