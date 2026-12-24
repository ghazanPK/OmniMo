"""Generated input tests for the installed BVH builders."""
import json
import wave
import zipfile
from pathlib import Path

import pytest
import yaml

from omnimo import load_dataset
from omnimo.convert import convert
from omnimo.datasets.builders import build_bandai, build_lafan1, build_seg, build_zeggs
from omnimo.datasets.builders.bvh_observation import observation_header_sha
from omnimo.parsers.datasets import PARSERS
from omnimo.sjs import SJS_YAML


def recipe(name, raw):
    path = Path(build_seg.__file__).parents[1] / 'recipes' / f'{name}.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf8'))
    config['roots']['raw'] = str(raw)
    return config


def synthetic_bvh(path, name):
    """Render a stationary SJS-shaped rig with source channel names."""
    config = recipe(name, path.parent)
    if name == "beat":
        config["integrity"].update(expected_source_fps=30, expected_joints=75)
    mapped = {v: k for k, v in PARSERS[name].SJS_MAPPING.items()}
    skeleton = yaml.safe_load(SJS_YAML.read_text(encoding='utf8'))['joints']
    lines = ['HIERARCHY']
    values = []

    def add(joint, root=False):
        if joint not in mapped:
            for child, data in skeleton.items():
                if data['parent'] == joint:
                    add(child)
            return
        lines.append(('ROOT ' if root else 'JOINT ') + mapped[joint])
        offsets = list(skeleton[joint]['offset'])
        if joint == 'Hips':
            offsets[1] = 0.9
        # Give the knees a bend plane distinct from the local Y reference.
        if name == 'bandai' and joint.endswith(('LowerLeg', 'Foot')):
            offsets[1:] = [-0.02 if joint.endswith('LowerLeg') else 0.02, 0.42]
        lines.extend(['{', 'OFFSET ' + ' '.join(str(x * 100) for x in offsets)])
        channels = '6 Xposition Yposition Zposition' if joint == 'Hips' else '3'
        lines.append(f'CHANNELS {channels} Zrotation Xrotation Yrotation')
        if joint == 'Hips':
            values.extend([0, 90, 0])
        values.extend([0, 0, 0])
        for child, data in skeleton.items():
            if data['parent'] == joint:
                add(child)
        if name == "beat" and joint.endswith("Distal"):
            lines.extend(["End Site", "{", "OFFSET " + " ".join(str(x * 60) for x in offsets), "}"])
        if joint == 'Head':
            for i in range(config['integrity']['expected_joints'] - len(mapped)):
                lines.extend([f'JOINT Auxiliary{i}', '{', 'OFFSET 0 1 0',
                              'CHANNELS 3 Zrotation Xrotation Yrotation', '}'])
                values.extend([0, 0, 0])
        lines.append('}')

    add('Hips', root=True)
    rate = config['integrity']['expected_source_fps']
    lines.extend(['MOTION', f'Frames: {rate}', f'Frame Time: {1/rate:.10f}'])
    lines.extend([' '.join(map(str, values))] * rate)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf8')


def workbook(raw):
    sheet = raw / 'expanded' / 'SeG_examples_expanded.xlsx'
    sheet.parent.mkdir()
    with zipfile.ZipFile(sheet, 'x') as archive:
        archive.writestr('xl/worksheets/sheet1.xml',
                         '<row><c><is><t>Label</t></is></c><c><is><t>Example_1</t></is></c></row>'
                         '<row><c t="s"><v>0</v></c><c><is><t>Synthetic.</t></is></c></row>')
        archive.writestr('xl/sharedStrings.xml', '<si><t>Test / label [8]</t></si>')


def audio(path, seconds=1):
    with wave.open(str(path), 'wb') as wav:
        wav.setparams((1, 2, 16000, 0, 'NONE', ''))
        wav.writeframes(b'\x00' * 32000 * seconds)


@pytest.mark.parametrize('name, group', [
    ('lafan1', '1'), ('bandai', 'active'), ('seg', 'TEST_LABEL'), ('zeggs', 'Happy'),
])
def test_convert_and_reopen(name, group, tmp_path):
    raw = tmp_path / 'local input'
    out = tmp_path / 'new output'
    if name == 'lafan1':
        synthetic_bvh(raw / 'walk90_subject1.bvh', name)
    elif name == 'bandai':
        for release, spec in recipe(name, raw)['releases'].items():
            path = raw / spec['root'] / 'data' / f'dataset-{release}_walk_active_999.bvh'
            synthetic_bvh(path, name)
            sidecar = {'content': 0, 'style': spec['styles'][group]['id']}
            path.with_suffix('.json').write_text(json.dumps(sidecar))
    elif name == 'seg':
        synthetic_bvh(raw / 'bvh' / 'Test-label-3.bvh', name)
        workbook(raw)
    else:
        for suffix in ('', '_mirror'):
            path = raw / 'clean' / f'999_Happy_0{suffix}_x_1_0.bvh'
            synthetic_bvh(path, name)
            audio(path.with_suffix('.wav'))

    result = convert(name, raw, out, groups=[group], progress=True)
    expected = 2 if name == 'bandai' else 1
    assert result['partial']
    assert result['totals']['takes'] == expected
    assert result['totals']['frames'] == expected * 30
    meta = json.loads((out / group / 'meta.json').read_text(encoding='utf8'))
    ds = load_dataset(out, raw_root=raw)
    take, i, j = ds.windows(10, 10)[0]
    assert take.rotations[i:j].shape == (10, 52, 6)
    if name == 'seg':
        assert meta['examples'] == ['Synthetic.']
    elif name == 'zeggs':
        assert ds.check_audio() == (1, 0)
        assert len(meta['excluded']) == 1
    else:
        assert meta['observation_profile']['families']['fingers_left']['state'] == 'absent'


def test_body_headers(tmp_path):
    config = recipe('lafan1', tmp_path)
    path = tmp_path / 'walk90_subject1.bvh'
    path.write_text('version pointer\n')
    with pytest.raises(ValueError, match='LFS'):
        build_lafan1.screen(config)
    synthetic_bvh(path, 'lafan1')
    path.write_text(path.read_text().replace('Xposition', 'unused'))
    with pytest.raises(ValueError, match='translation'):
        observation_header_sha(path, PARSERS['lafan1'].SJS_MAPPING)


def test_bandai_missing_or_inconsistent_sidecar(tmp_path):
    config = recipe('bandai', tmp_path)
    raw = tmp_path / config['releases']['1']['root'] / 'data'
    path = raw / 'dataset-1_walk_active_999.bvh'
    synthetic_bvh(path, 'bandai')
    with pytest.raises(ValueError, match='sidecar'):
        build_bandai.screen(config)
    path.with_suffix('.json').write_text('{"content":0,"style":0}')
    with pytest.raises(ValueError, match='disagrees'):
        build_bandai.screen(config)


def test_zeggs_missing_or_drifting_audio(tmp_path):
    config = recipe('zeggs', tmp_path)
    path = tmp_path / 'clean' / '999_Happy_0_x_1_0.bvh'
    synthetic_bvh(path, 'zeggs')
    assert 'unreadable' in build_zeggs.screen(config)[0].excluded
    audio(path.with_suffix('.wav'), seconds=3)
    assert 'drift' in build_zeggs.screen(config)[0].excluded


def test_seg_unsafe_label(tmp_path):
    config = recipe('seg', tmp_path)
    path = tmp_path / 'bvh' / '..-1.bvh'
    synthetic_bvh(path, 'seg')
    with pytest.raises(ValueError, match='Unsafe'):
        build_seg.screen(config)
