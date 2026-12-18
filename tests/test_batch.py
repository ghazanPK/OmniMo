import pytest

import omnimo as om
from omnimo.batch import previews, windows


def test_resume(tmp_path):
    raw = tmp_path/"raw"
    raw.mkdir()
    for i in range(2):
        om.demo()[:5].save(raw/f"{i}.omni")
    assert len(list(windows(raw,4)))==4
    out = tmp_path/"pages"
    assert previews(raw,out,progress=lambda i,n:i==0)["cancelled"]
    assert previews(raw,out,resume=True)["skipped"]==1
    (out/"000000.html").write_text("user content")
    with pytest.raises(FileExistsError):
        previews(raw,out,resume=True)
