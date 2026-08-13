from __future__ import annotations

from video_localizer.models import Segment, Transcript
from video_localizer.speech_quality import filter_transcript, find_unclear_speech_intervals


def test_finds_and_merges_only_unclear_segments() -> None:
    transcript = Transcript(
        language="zh",
        text="clear fuzzy noise clear",
        segments=[
            Segment(start=0, end=1, text="clear", avg_logprob=-0.2),
            Segment(start=1, end=2, text="fuzzy", avg_logprob=-1.1),
            Segment(start=2.1, end=3, text="noise", no_speech_prob=0.8),
            Segment(start=4, end=5, text="clear", compression_ratio=1.2),
        ],
    )

    intervals = find_unclear_speech_intervals(
        transcript,
        avg_logprob_threshold=-1.0,
        max_compression_ratio=2.4,
        min_no_speech_probability=0.6,
        padding_seconds=0.1,
        merge_gap_seconds=0.25,
    )

    assert len(intervals) == 1
    assert intervals[0].start == 0.9
    assert intervals[0].end == 3.1
    assert set(intervals[0].reasons) == {"low_confidence", "likely_non_speech"}

    filtered = filter_transcript(transcript, intervals)
    assert [segment.text for segment in filtered.segments] == ["clear", "clear"]
    assert filtered.text == "clear clear"


def test_no_confidence_data_keeps_transcript_unchanged() -> None:
    transcript = Transcript(
        language="zh",
        text="keep this",
        segments=[Segment(start=0, end=1, text="keep this")],
    )

    intervals = find_unclear_speech_intervals(
        transcript,
        avg_logprob_threshold=-1.0,
        max_compression_ratio=2.4,
        min_no_speech_probability=0.6,
        padding_seconds=0.1,
        merge_gap_seconds=0.25,
    )

    assert intervals == []
    assert filter_transcript(transcript, intervals).text == "keep this"


def test_high_no_speech_probability_does_not_override_clear_confidence() -> None:
    transcript = Transcript(
        language="zh",
        text="still clear",
        segments=[
            Segment(
                start=0,
                end=1,
                text="still clear",
                avg_logprob=-0.2,
                no_speech_prob=0.8,
            )
        ],
    )

    intervals = find_unclear_speech_intervals(
        transcript,
        avg_logprob_threshold=-1.0,
        max_compression_ratio=2.4,
        min_no_speech_probability=0.6,
        padding_seconds=0.1,
        merge_gap_seconds=0.25,
    )

    assert intervals == []
