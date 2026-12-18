"""Offline inspection of native and core clips."""
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest

from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.viewer import notebook, preview


class Native(SimpleNamespace):
    def __len__(self):
        return len(self.positions)


@pytest.fixture
def rig():
    return Native(names=["base", "</script><img>&"], parents=[-1, 0], fps=30,
                  units="unknown", up="Z",
                  positions=np.array([[[0, 0, 0], [0, i, 1]] for i in range(4)]))


def test_offline(tmp_path, rig):
    path = tmp_path / "two rigs.html"
    skeleton = Skeleton.from_hierarchy([
        ("base", None, np.zeros(3)), ("tip", "base", np.array([0, 1, 0]))
    ])
    other = MotionClip(skeleton, np.tile(np.eye(3), (4, 2, 1, 1)), rig.positions,
                       15, MotionMetadata("synthetic"))
    assert preview(rig, path, compare=other, contacts={"base": [True]*4}) == path.resolve()
    page = path.read_text(encoding="utf-8")
    assert page.count("</script>") == 1 and "<img>" not in page
    assert "https:" not in page and "fetch(" not in page
    assert "Reset camera" in page and "Playback speed" in page
    assert "15 fps" in page and '"tip"' in page
    iframe = notebook(other)._repr_html_()
    assert 'sandbox="allow-scripts"' in iframe and "<script>" not in iframe


@pytest.mark.parametrize("plane", ["xy", "xz", "yz", "3d"])
def test_static(tmp_path, rig, plane):
    path = preview(rig, tmp_path / "pose.svg", compare=rig, frame=2, plane=plane)
    root = ElementTree.parse(path).getroot()
    assert len(root.findall(".//{*}circle")) == 4
    assert rig.names[1] in "".join(root.itertext())
    assert "frame 2" in "".join(root.itertext())


def test_refuse(tmp_path, rig):
    path = tmp_path / "pose.html"
    with pytest.raises(ValueError, match="boolean"):
        preview(rig, path, contacts={"base": [True]})
    with pytest.raises(ValueError, match="Unknown contact"):
        preview(rig, path, contacts={"other": [True]*4})
    assert not path.exists()
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        preview(rig, path)
    assert path.read_bytes() == b"original"
    with pytest.raises(ValueError, match="svg"):
        preview(rig, tmp_path / "input.bvh")


def test_intervals_and_availability(tmp_path, rig):
    skeleton = Skeleton.from_hierarchy([
        ("base", None, np.zeros(3)), ("tip", "base", np.array([0, 1, 0]))
    ])
    clip = MotionClip(skeleton, np.tile(np.eye(3), (4, 2, 1, 1)), rig.positions,
                      15, MotionMetadata("synthetic", tags={"unmapped_joints": ["tip"]}))
    options = dict(annotations=[
        {"frame_start": 0, "frame_end": 2, "label": "early"},
        {"frame_start": np.int64(1), "frame_end": 3, "text": "</script><b>", "extra": "omit"},
        {"frame_start": 2, "frame_end": 4, "text": "late"}],
        contacts={"base": [False]*4, "absent": None})
    page = preview(clip, tmp_path / "clip.html", **options).read_text(encoding="utf-8")
    assert page.count("</script>") == 1 and '"extra":"omit"' not in page
    assert '"missing":[1]' in page
    for frame, labels in enumerate([["early"], ["early", "</script><b>"],
                                    ["</script><b>", "late"], ["late"]]):
        path = preview(clip, tmp_path / f"{frame}.svg", frame=frame, **options)
        text = list(ElementTree.parse(path).getroot().itertext())
        assert "1 · tip · unmapped" in text and "Contact unavailable for absent" in text
        assert [t for t in text if t in {"early", "late", "</script><b>"}] == labels


@pytest.mark.parametrize("start,end", [(-1, 1), (0, 5), (2, 2), (1.5, 2), (True, 2)])
def test_invalid_annotations(tmp_path, rig, start, end):
    path = tmp_path / "invalid.html"
    with pytest.raises(ValueError, match="clip-local"):
        preview(rig, path, annotations=[{"frame_start": start, "frame_end": end, "text": "x"}])
    assert not path.exists()


def test_absent_fingers(tmp_path):
    from omnimo import demo
    clip = demo()
    clip.metadata.tags["observation_profile"] = {
        "families": {"fingers_left": {"state": "absent"}},
        "joints_override": {"LeftFoot": {"state": "absent"}},
    }
    svg = preview(clip, tmp_path / "missing.svg").read_text(encoding="utf-8")
    assert "LeftFoot · unmapped" in svg and "RightFoot · unmapped" not in svg
    assert svg.count(" · unmapped") == 16
