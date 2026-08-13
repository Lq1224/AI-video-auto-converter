from __future__ import annotations

import html
import re
import textwrap
from pathlib import Path

from video_localizer.models import Segment, Transcript, Translation


def subtitle_segments(translation: Translation, transcript: Transcript) -> list[Segment]:
    if translation.segments:
        return _valid_segments(translation.segments)

    if transcript.segments:
        start = transcript.segments[0].start
        end = max(segment.end for segment in transcript.segments)
        return [Segment(start=start, end=end, text=translation.text)]

    return [Segment(start=0.0, end=5.0, text=translation.text)]


def write_srt(path: Path, segments: list[Segment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for index, segment in enumerate(_valid_segments(segments), start=1):
        text = _wrap_text(segment.text)
        blocks.append(
            f"{index}\n{_format_srt_time(segment.start)} --> {_format_srt_time(segment.end)}\n{text}"
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def write_vtt(path: Path, segments: list[Segment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = ["WEBVTT\n"]
    for segment in _valid_segments(segments):
        text = html.escape(_wrap_text(segment.text), quote=False)
        blocks.append(
            f"{_format_vtt_time(segment.start)} --> {_format_vtt_time(segment.end)}\n{text}"
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def scale_subtitle_times(path: Path, factor: float) -> None:
    if factor <= 0:
        raise ValueError("Subtitle timing scale factor must be greater than zero.")
    text = path.read_text(encoding="utf-8-sig")

    def replace(match: re.Match[str]) -> str:
        start = _parse_timed_text_time(match.group("start")) * factor
        end = _parse_timed_text_time(match.group("end")) * factor
        separator = "," if "," in match.group("start") else "."
        return (
            f"{_format_generic_time(start, separator)} --> "
            f"{_format_generic_time(end, separator)}"
        )

    scaled = re.sub(
        r"(?P<start>\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
        r"(?P<end>\d{2}:\d{2}:\d{2}[,.]\d{3})",
        replace,
        text,
    )
    path.write_text(scaled, encoding="utf-8")


def remove_cues_overlapping(path: Path, intervals: list[tuple[float, float]]) -> int:
    if not intervals or not path.exists():
        return 0
    text = path.read_text(encoding="utf-8-sig")
    is_vtt = text.lstrip().startswith("WEBVTT")
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    kept: list[str] = []
    removed = 0
    for block in blocks:
        if block.strip() == "WEBVTT":
            continue
        match = re.search(
            r"(?P<start>\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
            r"(?P<end>\d{2}:\d{2}:\d{2}[,.]\d{3})",
            block,
        )
        if match and any(
            _materially_overlaps(
                _parse_timed_text_time(match.group("start")),
                _parse_timed_text_time(match.group("end")),
                start,
                end,
            )
            for start, end in intervals
        ):
            removed += 1
            continue
        if block.strip():
            kept.append(block.strip())

    if is_vtt:
        output = "WEBVTT\n"
        if kept:
            output += "\n" + "\n\n".join(kept) + "\n"
    else:
        reindexed: list[str] = []
        for index, block in enumerate(kept, start=1):
            lines = block.splitlines()
            if lines and lines[0].strip().isdigit():
                lines[0] = str(index)
            reindexed.append("\n".join(lines))
        output = "\n\n".join(reindexed)
        if output:
            output += "\n"
    path.write_text(output, encoding="utf-8")
    return removed


def _valid_segments(segments: list[Segment]) -> list[Segment]:
    valid: list[Segment] = []
    cursor = 0.0
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        start = max(0.0, float(segment.start))
        end = max(start + 0.5, float(segment.end))
        if start < cursor:
            start = cursor
            end = max(end, start + 0.5)
        cursor = end
        valid.append(Segment(start=start, end=end, text=text, speaker=segment.speaker))
    return valid


def _wrap_text(text: str) -> str:
    return "\n".join(textwrap.wrap(text.strip(), width=42, break_long_words=False)) or text.strip()


def _format_srt_time(seconds: float) -> str:
    hours, minutes, whole_seconds, millis = _time_parts(seconds)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{millis:03}"


def _format_vtt_time(seconds: float) -> str:
    hours, minutes, whole_seconds, millis = _time_parts(seconds)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02}.{millis:03}"


def _format_generic_time(seconds: float, separator: str) -> str:
    hours, minutes, whole_seconds, millis = _time_parts(seconds)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02}{separator}{millis:03}"


def _parse_timed_text_time(value: str) -> float:
    match = re.match(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})", value)
    if not match:
        raise ValueError(f"Invalid subtitle timestamp: {value}")
    hours, minutes, seconds, millis = [int(part) for part in match.groups()]
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def _materially_overlaps(start: float, end: float, other_start: float, other_end: float) -> bool:
    overlap = max(0.0, min(end, other_end) - max(start, other_start))
    required = min(0.15, max(0.0, end - start) * 0.5)
    return overlap >= required and overlap > 0


def _time_parts(seconds: float) -> tuple[int, int, int, int]:
    total_millis = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return hours, minutes, whole_seconds, millis
