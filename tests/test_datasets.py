import numpy as np
import pytest

from omnimo.datasets.intervals import convert_spans, seconds_to_frames
from omnimo.datasets.textgrid import read_textgrid

TEXTGRID = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0.0
xmax = 57
tiers? <exists>
size = 2
item []:
\titem [1]:
\t\tclass = "IntervalTier"
\t\tname = "words"
\t\txmin = 0.0
\t\txmax = 57
\t\tintervals: size = 3
\t\t\tintervals [1]:
\t\t\t\txmin = 0.0
\t\t\t\txmax = 1.58
\t\t\t\ttext = ""
\t\t\tintervals [2]:
\t\t\t\txmin = 1.58
\t\t\t\txmax = 1.81
\t\t\t\ttext = "i'm"
\t\t\tintervals [3]:
\t\t\t\txmin = 1.81
\t\t\t\txmax = 2.40
\t\t\t\ttext = "For example"
\titem [2]:
\t\tclass = "IntervalTier"
\t\tname = "phones"
\t\txmin = 0.0
\t\txmax = 57
\t\tintervals: size = 1
\t\t\tintervals [1]:
\t\t\t\txmin = 1.58
\t\t\t\txmax = 1.77
\t\t\t\ttext = "AY1"
'''


def _write(tmp_path, text=TEXTGRID):
    path = tmp_path / 'sample.TextGrid'
    path.write_text(text, encoding='utf-8')
    return path


def test_reads_both_tiers_in_order(tmp_path):
    tiers = read_textgrid(_write(tmp_path))
    assert list(tiers) == ['words', 'phones']
    assert len(tiers['words']) == 3
    assert len(tiers['phones']) == 1


def test_keeps_silence_intervals(tmp_path):
    words = read_textgrid(_write(tmp_path))['words']
    assert words[0].text == ''
    assert words[0].start == 0.0 and words[0].end == pytest.approx(1.58)


def test_multi_word_text_survives(tmp_path):
    """Annotations contain spaces; splitting on whitespace would truncate them."""
    words = read_textgrid(_write(tmp_path))['words']
    assert words[2].text == 'For example'


def test_tier_and_interval_bounds_are_not_confused(tmp_path):
    words = read_textgrid(_write(tmp_path))['words']
    assert words[1].start == pytest.approx(1.58)
    assert words[1].end == pytest.approx(1.81)
    assert not any(i.end == 57 for i in words)


def test_point_tiers_are_skipped_not_misread(tmp_path):
    text = TEXTGRID.replace('class = "IntervalTier"\n\t\tname = "phones"',
                            'class = "TextTier"\n\t\tname = "points"')
    tiers = read_textgrid(_write(tmp_path, text))
    assert list(tiers) == ['words']


def test_missing_tier_is_absent_not_an_error(tmp_path):
    tiers = read_textgrid(_write(tmp_path))
    assert tiers.get('pitch') is None


def test_converts_a_span_to_half_open_frames():
    assert seconds_to_frames(1.58, 1.81, fps=30, num_frames=1710) == (47, 54)


def test_span_is_half_open_so_slicing_is_exact():
    """`poses[start:end]` must be the annotated span with no off-by-one."""
    start, end = seconds_to_frames(1.0, 2.0, fps=30, num_frames=100)
    assert (start, end) == (30, 60)
    assert len(np.zeros(100)[start:end]) == 30


def test_sub_frame_spans_survive_instead_of_collapsing():
    span = seconds_to_frames(1.00, 1.02, fps=30, num_frames=100)
    assert span is not None
    assert span[1] - span[0] >= 1


def test_a_label_on_the_final_frame_is_kept():
    """Widening must grow backwards at the end rather than run past it."""
    span = seconds_to_frames(3.32, 3.34, fps=30, num_frames=100)
    assert span == (99, 100)


def test_clamping_keeps_labels_that_outrun_the_motion():
    """Annotations follow the audio clock, which outruns motion on some takes."""
    span = seconds_to_frames(2.0, 99.0, fps=30, num_frames=100)
    assert span == (60, 100)


def test_without_clamping_an_out_of_range_span_is_reported():
    assert seconds_to_frames(2.0, 99.0, fps=30, num_frames=100, clamp=False) is None


def test_outward_rounding_never_loses_annotated_signal():
    nearest = seconds_to_frames(1.019, 1.981, fps=30, num_frames=100)
    outward = seconds_to_frames(1.019, 1.981, fps=30, num_frames=100, rounding='outward')
    assert outward[0] <= nearest[0] and outward[1] >= nearest[1]


def test_reversed_spans_are_normalised():
    assert seconds_to_frames(2.0, 1.0, fps=30, num_frames=100) == (30, 60)


def test_convert_spans_carries_payloads_and_counts_drops():
    spans = [
        (0.0, 1.0, {'type': 'a'}),
        (500.0, 501.0, {'type': 'b'}),
    ]
    converted, dropped = convert_spans(spans, fps=30, num_frames=100, clamp=False)
    assert dropped == 1
    assert converted == [{'type': 'a', 'frame_start': 0, 'frame_end': 30}]


def test_resampled_length_matches_the_resampler():
    from omnimo.core.clip import MotionClip, MotionMetadata
    from omnimo.core.skeleton import Skeleton
    from omnimo.pipeline.transforms import FpsResampler, resampled_length

    skeleton = Skeleton.from_hierarchy([('Root', None, np.zeros(3, dtype=np.float32))])

    for source_frames in (2, 5, 100, 6840, 9120, 71170, 73269, 73268, 73267):
        poses = np.tile(np.eye(3, dtype=np.float32), (source_frames, 1, 1, 1))
        clip = MotionClip(
            skeleton=skeleton,
            poses=poses,
            positions=np.zeros((source_frames, 1, 3), dtype=np.float32),
            fps=120.0,
            metadata=MotionMetadata(source_format='test'),
        )
        predicted = resampled_length(source_frames, 120.0, 30.0)
        actual = FpsResampler(target_fps=30).transform([clip])[0].num_frames
        assert predicted == actual, f'{source_frames}: {predicted} != {actual}'
