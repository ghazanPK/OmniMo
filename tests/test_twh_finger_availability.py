"""Source tracking absence must be known before fitting hand directions."""
from pathlib import Path

import numpy as np
import pytest

from omnimo.core.skeleton import Skeleton
from omnimo.parsers.base import RawMotion
from omnimo.parsers.bvh_parser import BvhParser
from omnimo.parsers.datasets import TWHParser


@pytest.mark.parametrize('name,absent', [
    ('actor_noFingers_scale_local.bvh', True), ('actor.noFingers.bvh', True),
    ('actor_hasFingers_scale_local.bvh', False), ('notnoFingers.bvh', False),
])
def test_tracking_declaration_precedes_conversion(monkeypatch, name, absent):
    skeleton = Skeleton.from_hierarchy([('body_world', None, np.zeros(3))])
    raw = RawMotion(fps=90., source_skeleton=skeleton,
                    local_rotations=np.eye(3)[None, None],
                    local_translations=np.zeros((1, 1, 3)), has_hands=True)
    monkeypatch.setattr(BvhParser, 'parse_raw', lambda self, path: raw)
    result = TWHParser(cache=False).parse_raw(Path(name))
    assert result is raw
    if absent:
        families = raw.metadata['observation_profile']['families']
        assert families['fingers_left'] == families['fingers_right'] == {
            'state': 'absent', 'origin': 'none'}
    else:
        assert 'observation_profile' not in raw.metadata
