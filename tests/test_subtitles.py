from __future__ import annotations

from pathlib import Path

from video_localizer.models import Segment, Transcript, Translation
from video_localizer.subtitles import (
    remove_cues_overlapping,
    scale_subtitle_times,
    subtitle_segments,
    write_srt,
    write_vtt,
)


def test_subtitle_segments_use_translation_timing() -> None:
    translation = Translation(
        source_language="zh",
        target_language="en",
        text="Hello",
        segments=[Segment(start=1.0, end=2.5, text="Hello there")],
    )
    transcript = Transcript(
        language="zh",
        text="你好",
        segments=[Segment(start=0.0, end=10.0, text="你好")],
    )

    segments = subtitle_segments(translation, transcript)

    assert segments[0].start == 1.0
    assert segments[0].text == "Hello there"


def test_write_srt_and_vtt(tmp_path: Path) -> None:
    segments = [Segment(start=0.0, end=1.25, text="Hello, welcome to this test video.")]
    srt = tmp_path / "subtitles.srt"
    vtt = tmp_path / "subtitles.vtt"

    write_srt(srt, segments)
    write_vtt(vtt, segments)

    assert "00:00:00,000 --> 00:00:01,250" in srt.read_text(encoding="utf-8")
    assert "Hello, welcome" in srt.read_text(encoding="utf-8")
    assert vtt.read_text(encoding="utf-8").startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.250" in vtt.read_text(encoding="utf-8")


def test_scale_subtitle_times(tmp_path: Path) -> None:
    srt = tmp_path / "subtitles.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,500\nHello\n",
        encoding="utf-8",
    )

    scale_subtitle_times(srt, 2.0)

    assert "00:00:02,000 --> 00:00:05,000" in srt.read_text(encoding="utf-8")


def test_remove_cues_overlapping_reindexes_srt(tmp_path: Path) -> None:
    srt = tmp_path / "subtitles.srt"
    write_srt(
        srt,
        [
            Segment(start=0, end=1, text="Keep one"),
            Segment(start=1, end=2, text="Remove fuzzy"),
            Segment(start=2, end=3, text="Keep two"),
        ],
    )

    removed = remove_cues_overlapping(srt, [(1.2, 1.8)])
    output = srt.read_text(encoding="utf-8")

    assert removed == 1
    assert "Remove fuzzy" not in output
    assert output.startswith("1\n")
    assert "\n\n2\n" in output
