"""Synthetic MMM convention checks independent of the licensed reference model."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnimo.core._kinematics import forward_kinematics
from omnimo.parsers.c3d_clock import C3DClock
from omnimo.parsers.mmm import read_mmm, read_model
from omnimo.pipeline.transforms import resampled_length


@pytest.fixture
def files(tmp_path):
    model = tmp_path / "mmm.xml"
    model.write_text("""<Robot RootNode="root">
      <RobotNode name="root"><Transform><Translation x="10" y="20" z="30"/>
        <rollpitchyaw roll="0" pitch="0" yaw="90" unit="degree"/></Transform>
        <Child name="hinge"/></RobotNode>
      <RobotNode name="hinge"><Transform><Translation x="100" y="0" z="0"/>
        <rollpitchyaw roll="30" pitch="0" yaw="0" units="degree"/></Transform>
        <Joint type="revolute"><axis x="0" y="0" z="1"/></Joint><Child name="tip"/></RobotNode>
      <RobotNode name="tip"><Transform><Translation x="0" y="200" z="0"/></Transform></RobotNode>
    </Robot>""")
    motion = tmp_path / "00001_mmm.xml"
    body = "".join(
        f"""<MotionFrame><Timestep>{i * 0.01}</Timestep>
        <RootPosition>1000 2000 3000</RootPosition><RootRotation>.2 .3 .4</RootRotation>
        <JointPosition>{i * 0.4}</JointPosition></MotionFrame>"""
        for i in range(3)
    )
    motion.write_text(f"""<MMM><Motion name="subject_id_4"><Model><File>mmm.xml</File></Model>
      <ModelProcessorConfig type="Winter"><Height>2</Height><Mass>70</Mass></ModelProcessorConfig>
      <JointOrder><Joint name="hinge"/></JointOrder><MotionFrames>{body}</MotionFrames>
    </Motion></MMM>""")
    return model, motion


def test_rest_baking_preserves_physical_fk_and_root_units(files):
    model, path = files
    raw = read_mmm(path, model)
    parents = np.array([-1, 0, 1])
    points, world = forward_kinematics(raw.local_rotations, raw.local_translations, parents)
    root = Rotation.from_euler("xyz", [0.2, 0.3, 0.4]).as_matrix()
    rz = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    rx = Rotation.from_euler("x", 30, degrees=True).as_matrix()
    rest = np.array([rz, rz @ rx, rz @ rx])
    for i in range(3):
        hinge = rz @ rx @ Rotation.from_rotvec([0, 0, i * 0.4]).as_matrix()
        p0 = np.array([1.0, 2.0, 3.0]) + root @ np.array([0.02, 0.04, 0.06])
        p1 = p0 + root @ rz @ np.array([0.2, 0, 0])
        p2 = p1 + root @ hinge @ np.array([0, 0.4, 0])
        np.testing.assert_allclose(points[i], [p0, p1, p2], atol=5e-7)
        np.testing.assert_allclose(
            world[i] @ rest, [root @ rz, root @ hinge, root @ hinge], atol=5e-7
        )
    assert raw.fps == 100 and not raw.has_hands
    assert raw.metadata["observed_dofs"] == ["hinge"]
    assert json.loads(json.dumps(raw.metadata))["height_m"] == 2


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ("<Timestep>0.01</Timestep>", "<Timestep>0.015</Timestep>", "timestamps"),
        ("<JointPosition>0.4</JointPosition>", "<JointPosition>nan</JointPosition>", "finite"),
        ('<Joint name="hinge"/>', '<Joint name="missing"/>', "JointOrder"),
        ("<Mass>70</Mass>", "<Mass>70</Mass><HandLength>.2</HandLength>", "Winter"),
        ("<Height>2</Height>", "<Height>-1</Height>", "positive"),
        ("<File>mmm.xml</File>", "<File>other.xml</File>", "different model"),
    ],
)
def test_invalid_motion_refused(files, before, after, message):
    model, path = files
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError, match=message):
        read_mmm(path, model)


def test_model_graph_and_observed_prismatic_refused(files):
    model, path = files
    original = model.read_text()
    model.write_text(original.replace('type="revolute"', 'type="prismatic"'))
    with pytest.raises(ValueError, match="revolute"):
        read_mmm(path, model)
    model.write_text(original.replace('<Child name="tip"/>', '<Child name="root"/>'))
    with pytest.raises(ValueError, match="cycle"):
        read_model(model)


def test_transform_children_compose_in_document_order(files):
    model, _ = files
    value = read_model(model)
    np.testing.assert_allclose(value.transforms[0, :3, 3], [0.01, 0.02, 0.03])
    text = model.read_text()
    text = text.replace('<Translation x="10" y="20" z="30"/>', "")
    text = text.replace(
        'yaw="90" unit="degree"/>', 'yaw="90" unit="degree"/><Translation x="10" y="20" z="30"/>'
    )
    model.write_text(text)
    value = read_model(model)
    np.testing.assert_allclose(value.transforms[0, :3, 3], [-0.02, 0.01, 0.03], atol=1e-8)


def rounded_frames(path, count):
    doc = ET.parse(path)
    frames = doc.getroot().find("Motion/MotionFrames")
    frames.clear()
    for i in range(count):
        frame = ET.SubElement(frames, "MotionFrame")
        for name, text in [
            ("Timestep", format(i / 120.0, ".6g")),
            ("RootPosition", "0 0 0"),
            ("RootRotation", "0 0 0"),
            ("JointPosition", "0"),
        ]:
            ET.SubElement(frame, name).text = text
    doc.write(path)


def test_verified_c3d_clock_prevents_extra_resampled_frame(files):
    model, path = files
    rounded_frames(path, 9)
    generic = read_mmm(path, model)
    clock = C3DClock(120.0, 9, "capture.c3d", "header", "parameters")
    verified = read_mmm(path, model, source_clock=clock)
    assert resampled_length(generic.num_frames, generic.fps, 30) == 3
    assert verified.fps == 120 and resampled_length(9, verified.fps, 30) == 2
    assert verified.metadata["source_clock"]["frames"] == 9
    np.testing.assert_array_equal(verified.local_rotations, generic.local_rotations)
    with pytest.raises(ValueError, match="frame count"):
        read_mmm(path, model, source_clock=C3DClock(120.0, 8, "capture.c3d", "h", "p"))


def test_decimal_precision_with_verified_clock_accepts_rounding_not_drift(files):
    model, path = files
    rounded_frames(path, 1501)
    clock = C3DClock(120.0, 1501, "capture.c3d", "header", "parameters")
    with pytest.raises(ValueError, match="uniform clock"):
        read_mmm(path, model)
    raw = read_mmm(path, model, source_clock=clock)
    assert raw.fps == 120 and raw.metadata["max_timestamp_rounding_error_s"] > 2e-5
    doc = ET.parse(path)
    doc.getroot().findall("Motion/MotionFrames/MotionFrame")[3].find("Timestep").text = "0.026"
    doc.write(path)
    with pytest.raises(ValueError, match="beyond decimal rounding"):
        read_mmm(path, model, source_clock=clock)
