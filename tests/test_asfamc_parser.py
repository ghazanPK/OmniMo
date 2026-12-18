from __future__ import annotations

import json
import os
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from omnimo.parsers.asfamc_parser import AsfAmcParser, read_amc, read_asf

ASF = """\
:version 1.10
:name TEST
:units
  mass 1.0
  length 1.0
  angle deg
:documentation
  test fixture, not a real capture
:root
  order TX TY TZ RX RY RZ
  axis XYZ
  position 0 0 0
  orientation 0 0 0
:bonedata
  begin
    id 1
    name connector
    direction 0 1 0
    length 1.0
    axis 0 0 0 XYZ
  end
  begin
    id 2
    name spine
    direction 0 1 0
    length 2.0
    axis 0 0 90 XYZ
    dof rx ry rz
    limits (-180.0 180.0)
           (-180.0 180.0)
           (-180.0 180.0)
  end
  begin
    id 3
    name arm
    direction 1 0 0
    length 1.5
    axis 0 90 0 XYZ
    dof rz
    limits (-180.0 180.0)
  end
:hierarchy
  begin
    root connector
    connector spine
    spine arm
  end
"""

AMC = """\
#!TEST fixture
:FULLY-SPECIFIED
:DEGREES
1
root 0 0 0 0 0 0
spine 10 20 30
arm 45
2
root 1 2 3 5 10 15
spine 0 0 0
arm 0
"""

_INCHES_TO_METRES = 0.0254


def _write(tmp_path: Path) -> tuple[Path, Path]:
    asf_path = tmp_path / 'test.asf'
    amc_path = tmp_path / 'test.amc'
    asf_path.write_text(ASF, encoding='utf-8')
    amc_path.write_text(AMC, encoding='utf-8')
    return asf_path, amc_path


def _axis_matrix(axis: str, degrees: float) -> np.ndarray:
    """Elementary active rotations, independent of any Euler implementation."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return {
        'X': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        'Y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        'Z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis.upper()]


def _euler(order: str, angles_deg) -> np.ndarray:
    """Sequential fixed-axis rotations using elementary matrices only."""
    matrix = np.eye(3)
    for axis, angle in zip(order, angles_deg, strict=True):
        matrix = _axis_matrix(axis, angle) @ matrix
    return matrix


def test_read_asf_builds_topological_skeleton_with_scaled_offsets(tmp_path):
    asf_path, _ = _write(tmp_path)
    asf = read_asf(asf_path)

    names = [j.name for j in asf.skeleton.joint_list]
    assert names == ['root', 'connector', 'spine', 'arm']

    assert asf.skeleton.joint('spine').parent.name == 'connector'
    assert asf.skeleton.joint('arm').parent.name == 'spine'

    np.testing.assert_allclose(
        asf.skeleton.joint('connector').offset, [0.0, _INCHES_TO_METRES, 0.0], atol=1e-7)
    np.testing.assert_allclose(
        asf.skeleton.joint('spine').offset, [0.0, 2.0 * _INCHES_TO_METRES, 0.0], atol=1e-7)
    np.testing.assert_allclose(
        asf.skeleton.joint('arm').offset, [1.5 * _INCHES_TO_METRES, 0.0, 0.0], atol=1e-7)


def test_read_asf_records_dof_and_axis_per_bone(tmp_path):
    asf_path, _ = _write(tmp_path)
    asf = read_asf(asf_path)

    assert asf.bones['connector'].dof == ()
    assert asf.bones['spine'].dof == ('rx', 'ry', 'rz')
    assert asf.bones['arm'].dof == ('rz',)
    np.testing.assert_array_equal(asf.bones['spine'].axis_deg, [0.0, 0.0, 90.0])
    assert asf.root_order == ('TX', 'TY', 'TZ', 'RX', 'RY', 'RZ')


def test_rigid_connector_is_identity_on_every_frame(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    asf = read_asf(asf_path)
    rotations, _ = read_amc(amc_path, asf)

    index = asf.skeleton.joint('connector').index
    identity = np.eye(3, dtype=np.float32)
    np.testing.assert_array_equal(rotations[0, index], identity)
    np.testing.assert_array_equal(rotations[1, index], identity)


def test_rest_frame_gives_identity_for_every_driven_bone(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    asf = read_asf(asf_path)
    rotations, _ = read_amc(amc_path, asf)

    identity = np.eye(3, dtype=np.float32)
    for name in ('spine', 'arm'):
        index = asf.skeleton.joint(name).index
        np.testing.assert_allclose(rotations[1, index], identity, atol=1e-6)


def test_full_dof_bone_matches_hand_computed_c_m_ct(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    asf = read_asf(asf_path)
    rotations, _ = read_amc(amc_path, asf)

    C = _euler('XYZ', [0.0, 0.0, 90.0])
    M = _euler('XYZ', [10.0, 20.0, 30.0])
    expected = C @ M @ C.T

    index = asf.skeleton.joint('spine').index
    np.testing.assert_allclose(rotations[0, index], expected, atol=1e-5)
    assert not np.allclose(rotations[0, index], M, atol=1e-3)


def test_partial_dof_bone_zero_pads_the_missing_axis(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    asf = read_asf(asf_path)
    rotations, _ = read_amc(amc_path, asf)

    C = _euler('XYZ', [0.0, 90.0, 0.0])
    M = _euler('XYZ', [0.0, 0.0, 45.0])
    expected = C @ M @ C.T

    index = asf.skeleton.joint('arm').index
    np.testing.assert_allclose(rotations[0, index], expected, atol=1e-5)


def test_root_translation_and_rotation(tmp_path):
    """Root channel declaration governs fixed-axis motion; presets are zero."""
    asf_path, amc_path = _write(tmp_path)
    asf = read_asf(asf_path)
    rotations, translations = read_amc(amc_path, asf)

    root_index = asf.skeleton.root.index
    np.testing.assert_allclose(translations[0, root_index], [0.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(
        translations[1, root_index],
        np.array([1.0, 2.0, 3.0]) * _INCHES_TO_METRES, atol=1e-7)

    expected_frame2 = _euler('XYZ', [5.0, 10.0, 15.0])
    np.testing.assert_allclose(rotations[1, root_index], expected_frame2, atol=1e-5)


def test_orthonormal_and_proper_on_every_frame_and_bone(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    asf = read_asf(asf_path)
    rotations, _ = read_amc(amc_path, asf)

    should_be_identity = np.swapaxes(rotations, -1, -2) @ rotations
    identity = np.broadcast_to(np.eye(3, dtype=np.float32), should_be_identity.shape)
    np.testing.assert_allclose(should_be_identity, identity, atol=1e-5)
    determinants = np.linalg.det(rotations.astype(np.float64))
    np.testing.assert_allclose(determinants, 1.0, atol=1e-5)


def test_dof_rejects_a_non_rotational_channel(tmp_path):
    bad = ASF.replace('dof rz', 'dof tz')
    path = tmp_path / 'bad.asf'
    path.write_text(bad, encoding='utf-8')
    with pytest.raises(ValueError, match='tz'):
        read_asf(path)


def test_root_order_must_cover_all_six_channels(tmp_path):
    bad = ASF.replace('order TX TY TZ RX RY RZ', 'order TX TY RX RY RZ')
    path = tmp_path / 'bad.asf'
    path.write_text(bad, encoding='utf-8')
    with pytest.raises(ValueError, match='order'):
        read_asf(path)


def test_amc_with_no_frames_raises(tmp_path):
    asf_path, _ = _write(tmp_path)
    empty_amc = tmp_path / 'empty.amc'
    empty_amc.write_text(':FULLY-SPECIFIED\n:DEGREES\n', encoding='utf-8')
    with pytest.raises(ValueError, match='frame'):
        read_amc(empty_amc, read_asf(asf_path))


class _TestAsfAmcParser(AsfAmcParser):
    DATASET_NAME = 'test_asfamc'
    FPS: ClassVar[float] = 120.0
    SJS_MAPPING: ClassVar[dict[str, str]] = {
        'root': 'Hips', 'spine': 'Chest', 'arm': 'LeftUpperArm',
    }


def test_fps_must_be_set_by_the_subclass():
    class _NoFps(AsfAmcParser):
        DATASET_NAME = 'no_fps'
        SJS_MAPPING: ClassVar[dict[str, str]] = {'root': 'Hips'}

    with pytest.raises(ValueError, match='FPS'):
        _NoFps()


def test_resolve_skeleton_path_requires_exactly_one_asf(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    parser = _TestAsfAmcParser()

    assert parser.resolve_skeleton_path(amc_path) == asf_path

    asf_path.unlink()
    with pytest.raises(FileNotFoundError, match='exactly one'):
        parser.resolve_skeleton_path(amc_path)

    (tmp_path / 'a.asf').write_text(ASF, encoding='utf-8')
    (tmp_path / 'b.asf').write_text(ASF, encoding='utf-8')
    with pytest.raises(FileNotFoundError, match='exactly one'):
        parser.resolve_skeleton_path(amc_path)


def test_parses_through_the_full_sjs_pipeline(tmp_path):
    _, amc_path = _write(tmp_path)
    clip = _TestAsfAmcParser().parse(amc_path)

    assert clip.num_joints == 52
    assert clip.fps == 120.0
    assert clip.num_frames == 2
    assert clip.poses.shape == (2, 52, 3, 3)
    assert clip.metadata.tags['mapped_joints'] == ['Chest', 'Hips', 'LeftUpperArm']


def test_source_view_rotates_bone_tip_about_its_start_pivot(tmp_path):
    """A 90-degree elbow moves its tip, while its own pivot stays fixed."""
    asf_path, amc_path = _write(tmp_path)
    asf_path.write_text(ASF.replace('direction 1 0 0', 'direction 0 1 0')
                       .replace('axis 0 90 0 XYZ', 'axis 0 0 0 XYZ'), encoding='utf-8')
    amc_path.write_text('''\
:FULLY-SPECIFIED
:DEGREES
1
root 0 0 0 0 0 0
spine 0 0 0
arm 90
2
root 0 0 0 0 0 0
spine 0 0 0
arm 0
''', encoding='utf-8')
    _, source = _TestAsfAmcParser().parse_with_source(amc_path)
    def index(name):
        return source.skeleton.joint(name).index
    scale = _INCHES_TO_METRES
    np.testing.assert_allclose(source.positions[:, index('spine')],
                               [[0, scale, 0], [0, scale, 0]], atol=1e-7)
    np.testing.assert_allclose(source.positions[:, index('arm')],
                               [[0, 3*scale, 0], [0, 3*scale, 0]], atol=1e-7)
    np.testing.assert_allclose(source.positions[:, index('arm_EndSite')],
                               [[-1.5*scale, 3*scale, 0], [0, 4.5*scale, 0]], atol=1e-7)
    assert source.metadata.tags['source_joint_convention'].startswith('ASF bone-start')


def test_source_display_conversion_does_not_mutate_raw_or_sjs(tmp_path):
    _, amc_path = _write(tmp_path)
    parser = _TestAsfAmcParser()
    raw = parser.parse_raw(amc_path)
    original_poses = raw.local_rotations.copy()
    original_translations = raw.local_translations.copy()
    original_offsets = raw.source_skeleton.offsets().copy()
    before = parser._to_clip(raw, amc_path)
    source = parser._to_source_clip(raw, amc_path)
    after = parser._to_clip(raw, amc_path)
    np.testing.assert_array_equal(raw.local_rotations, original_poses)
    np.testing.assert_array_equal(raw.local_translations, original_translations)
    np.testing.assert_array_equal(raw.source_skeleton.offsets(), original_offsets)
    np.testing.assert_array_equal(before.poses, after.poses)
    np.testing.assert_array_equal(before.positions, after.positions)
    for name in raw.source_skeleton.joints:
        np.testing.assert_array_equal(
            source.poses[:, source.skeleton.joint(name).index],
            raw.local_rotations[:, raw.source_skeleton.joint(name).index])


def test_asf_is_cached_across_repeated_parses(tmp_path, monkeypatch):
    asf_path, amc_path = _write(tmp_path)
    parser = _TestAsfAmcParser()
    reads = []

    def counted_read(path):
        reads.append(path)
        return read_asf(path)

    monkeypatch.setattr('omnimo.parsers.asfamc_parser.read_asf', counted_read)

    parser.parse(amc_path)
    parser.parse(amc_path)
    assert reads == [asf_path]


def test_omni_roundtrip(tmp_path):
    _, amc_path = _write(tmp_path)
    clip = _TestAsfAmcParser().parse(amc_path)
    clip.save(tmp_path / 'sample.omni')

    from omnimo.core.clip import MotionClip
    loaded = MotionClip.load(tmp_path / 'sample.omni')
    assert loaded.num_frames == clip.num_frames
    np.testing.assert_array_equal(loaded.poses, clip.poses)


def test_cmu_mapping_names_real_sjs_joints():
    from omnimo.parsers.datasets.cmu import CMUParser
    CMUParser()


def test_cmu_has_no_fingers_and_the_usual_bvh_style_basis():
    from omnimo.parsers.datasets.cmu import CMUParser
    assert CMUParser.HAS_HANDS is False
    assert CMUParser.FPS == 0.0
    assert CMUParser.SOURCE_BASIS_MIRROR == (-1.0, 1.0, 1.0)
    assert not any('Proximal' in v or 'Distal' in v or 'Intermediate' in v
                  for v in CMUParser.SJS_MAPPING.values())


def test_replaced_asf_is_not_hidden_by_parser_skeleton_cache(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    parser = _TestAsfAmcParser()
    before = parser.parse_raw(amc_path).source_skeleton.offsets().copy()
    changed = ASF.replace('length 2', 'length 4')
    assert changed != ASF
    asf_path.write_text(changed, encoding='utf-8')
    after = parser.parse_raw(amc_path).source_skeleton.offsets()
    assert not np.allclose(before, after)


def test_root_gimbal_equivalent_angles_do_not_create_a_false_flip(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    text = AMC.replace('root 0 0 0 0 0 0', 'root 0 0 0 0 90 0')
    text = text.replace('root 1 2 3 5 10 15', 'root 1 2 3 90 90 90')
    amc_path.write_text(text)
    rotations, _ = read_amc(amc_path, read_asf(asf_path))
    expected = _axis_matrix('Y', 90)
    np.testing.assert_allclose(rotations[:, 0], np.broadcast_to(expected, (2, 3, 3)), atol=1e-6)


def test_axis_values_and_motion_dof_have_independent_orders(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    text = ASF.replace('axis 0 0 90 XYZ', 'axis 10 20 30 ZXY')
    text = text.replace('dof rx ry rz', 'dof rz rx ry')
    asf_path.write_text(text)
    rotations, _ = read_amc(amc_path, read_asf(asf_path))
    C = _axis_matrix('Y', 20) @ _axis_matrix('X', 10) @ _axis_matrix('Z', 30)
    M = _axis_matrix('Y', 30) @ _axis_matrix('X', 20) @ _axis_matrix('Z', 10)
    np.testing.assert_allclose(rotations[0, 2], C @ M @ C.T, atol=1e-6)


def test_root_motion_order_is_not_root_preset_axis_order(tmp_path):
    asf_path, amc_path = _write(tmp_path)
    text = ASF.replace('order TX TY TZ RX RY RZ', 'order TX TY TZ RZ RX RY')
    asf_path.write_text(text)
    rotations, _ = read_amc(amc_path, read_asf(asf_path))
    expected = _axis_matrix('Y', 15) @ _axis_matrix('X', 10) @ _axis_matrix('Z', 5)
    np.testing.assert_allclose(rotations[1, 0], expected, atol=1e-6)


@pytest.mark.parametrize('field', ['orientation', 'position'])
def test_unvalidated_nonzero_root_presets_are_refused(tmp_path, field):
    asf_path, _ = _write(tmp_path)
    asf_path.write_text(ASF.replace(f'{field} 0 0 0', f'{field} 10 0 0'))
    with pytest.raises(ValueError, match=f'nonzero root {field} preset'):
        read_asf(asf_path)


def _cmu_rates(tmp_path, fps=60, frames=2):
    path = tmp_path / 'rates.json'
    path.write_text(json.dumps({'schema': 1, 'takes': {
        'test': {'fps': fps, 'frames': frames, 'evidence': {'url': 'synthetic-clock'}}}}))
    return path


def test_cmu_clock_changes_time_without_changing_source_rotations(tmp_path):
    from omnimo.parsers.datasets.cmu import CMUParser
    _, motion = _write(tmp_path)
    table = _cmu_rates(tmp_path)
    raw60 = CMUParser(rate_table=table).parse_raw(motion)
    raw120 = CMUParser(fps=120).parse_raw(motion)
    assert raw60.fps == 60 and raw120.fps == 120
    np.testing.assert_array_equal(raw60.local_rotations, raw120.local_rotations)
    np.testing.assert_array_equal(raw60.local_translations, raw120.local_translations)
    assert raw60.metadata['source_timing']['evidence']['url'] == 'synthetic-clock'
    assert raw120.metadata['source_timing']['method'] == 'explicit research fps override'


@pytest.mark.parametrize('entry', [None, {'fps': None, 'reason': 'missing clock'}])
def test_cmu_unknown_clock_refused_without_research_override(tmp_path, entry):
    from omnimo.parsers.datasets.cmu import CMUParser, UnknownCMURate
    _, motion = _write(tmp_path)
    table = tmp_path / 'rates.json'
    table.write_text(json.dumps({'schema': 1, 'takes': {} if entry is None else {'test': entry}}))
    with pytest.raises(UnknownCMURate, match='no verified source clock'):
        CMUParser(rate_table=table).parse_raw(motion)
    assert CMUParser(fps=60, rate_table=table).parse_raw(motion).fps == 60


def test_cmu_clock_evidence_cannot_apply_to_different_frame_count(tmp_path):
    from omnimo.parsers.datasets.cmu import CMUParser
    _, motion = _write(tmp_path)
    with pytest.raises(ValueError, match='AMC has 2'):
        CMUParser(rate_table=_cmu_rates(tmp_path, frames=3)).parse_raw(motion)


def test_cmu_rate_table_and_research_override_invalidate_cached_fps(tmp_path):
    from omnimo.parsers.datasets.cmu import CMUParser
    _, motion = _write(tmp_path)
    table = _cmu_rates(tmp_path, fps=60)
    parser = CMUParser(rate_table=table, cache=True, align_rest_pose=False)
    assert parser.parse(motion).fps == 60
    stamp = table.stat().st_mtime_ns
    _cmu_rates(tmp_path, fps=120)
    os.utime(table, ns=(stamp + 2_000_000, stamp + 2_000_000))
    assert parser.parse(motion).fps == 120
    assert CMUParser(fps=30, cache=True, align_rest_pose=False).parse(motion).fps == 30


@pytest.mark.parametrize('fps', [0, -1, float('nan'), float('inf')])
def test_cmu_research_override_needs_a_valid_clock(fps):
    from omnimo.parsers.datasets.cmu import CMUParser
    with pytest.raises(ValueError, match='finite and positive'):
        CMUParser(fps=fps)


def _alias_cmu_rates(tmp_path):
    import hashlib

    from omnimo.parsers.datasets.cmu import ALIAS_CLOCK, DIRECT_CLOCK
    asf, motion = _write(tmp_path)
    direct = {'fps': 60, 'frames': 2, 'method': DIRECT_CLOCK}
    entry = {'fps': 60, 'frames': 2, 'method': ALIAS_CLOCK, 'alias_evidence': {
        'amc_sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
        'asf_sha256': hashlib.sha256(asf.read_bytes()).hexdigest(),
        'verified_clocks': {'other': direct},
        'original_refusal': {'fps': None, 'method': 'refused: missing C3D'}}}
    table = tmp_path / 'rates.json'
    table.write_text(json.dumps({'schema': 1, 'takes': {'test': entry, 'other': direct}}))
    return asf, motion, table


def test_cmu_alias_clock_preserves_original_refusal_and_source_channels(tmp_path):
    from omnimo.parsers.datasets.cmu import CMUParser
    _, motion, table = _alias_cmu_rates(tmp_path)
    raw = CMUParser(rate_table=table).parse_raw(motion)
    direct = CMUParser(fps=60).parse_raw(motion)
    np.testing.assert_array_equal(raw.local_rotations, direct.local_rotations)
    assert raw.metadata['source_timing']['alias_evidence']['original_refusal']['fps'] is None


@pytest.mark.parametrize('changed', ['amc', 'asf'])
@pytest.mark.parametrize('cached', [False, True])
def test_cmu_alias_clock_refuses_changed_audited_files_even_on_cache_hit(tmp_path, changed, cached):
    from omnimo.parsers.datasets.cmu import CMUParser
    asf, motion, table = _alias_cmu_rates(tmp_path)
    parser = CMUParser(rate_table=table, cache=cached, align_rest_pose=False)
    parser.parse(motion)
    source = motion if changed == 'amc' else asf
    source.write_text(source.read_text() + '\n# changed bytes\n')
    with pytest.raises(ValueError, match=f'alias clock {changed}_sha256 mismatch'):
        parser.parse(motion)


@pytest.mark.parametrize('change', ['clock', 'transitive', 'missing', 'self'])
def test_cmu_alias_requires_unchanged_nontransitive_direct_clock(tmp_path, change):
    from omnimo.parsers.datasets.cmu import ALIAS_CLOCK, CMUParser
    _, motion, table = _alias_cmu_rates(tmp_path)
    data = json.loads(table.read_text())
    if change == 'clock':
        data['takes']['other']['fps'] = 120
    elif change == 'transitive':
        data['takes']['other']['method'] = ALIAS_CLOCK
    elif change == 'missing':
        del data['takes']['other']
    else:
        data['takes']['test']['alias_evidence']['verified_clocks'] = {
            'test': data['takes']['other']}
    table.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='alias'):
        CMUParser(rate_table=table).source_timing(motion)
