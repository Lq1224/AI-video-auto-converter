from __future__ import annotations

from dataclasses import dataclass

from video_localizer.models import Segment, Transcript


@dataclass(frozen=True)
class UnclearSpeechInterval:
    start: float
    end: float
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "reasons": list(self.reasons),
        }


def find_unclear_speech_intervals(
    transcript: Transcript,
    *,
    avg_logprob_threshold: float,
    max_compression_ratio: float,
    min_no_speech_probability: float,
    padding_seconds: float,
    merge_gap_seconds: float,
) -> list[UnclearSpeechInterval]:
    intervals: list[UnclearSpeechInterval] = []
    for segment in transcript.segments:
        if not segment.text.strip() or segment.end <= segment.start:
            continue
        reasons = _unclear_reasons(
            segment,
            avg_logprob_threshold=avg_logprob_threshold,
            max_compression_ratio=max_compression_ratio,
            min_no_speech_probability=min_no_speech_probability,
        )
        if not reasons:
            continue
        intervals.append(
            UnclearSpeechInterval(
                start=max(0.0, segment.start - padding_seconds),
                end=segment.end + padding_seconds,
                reasons=tuple(reasons),
            )
        )
    return _merge_intervals(intervals, merge_gap_seconds)


def filter_transcript(
    transcript: Transcript,
    intervals: list[UnclearSpeechInterval],
) -> Transcript:
    if not intervals:
        return transcript.model_copy(deep=True)
    kept = [
        segment
        for segment in transcript.segments
        if not any(
            _materially_overlaps(segment.start, segment.end, item.start, item.end)
            for item in intervals
        )
    ]
    metadata = dict(transcript.provider_metadata)
    metadata["unclear_speech_filter"] = {
        "removed_segments": len(transcript.segments) - len(kept),
        "intervals": [item.as_dict() for item in intervals],
    }
    return Transcript(
        language=transcript.language,
        text=" ".join(segment.text.strip() for segment in kept if segment.text.strip()),
        segments=kept,
        provider_metadata=metadata,
    )


def _unclear_reasons(
    segment: Segment,
    *,
    avg_logprob_threshold: float,
    max_compression_ratio: float,
    min_no_speech_probability: float,
) -> list[str]:
    reasons: list[str] = []
    if segment.avg_logprob is not None and segment.avg_logprob < avg_logprob_threshold:
        reasons.append("low_confidence")
    if (
        segment.compression_ratio is not None
        and segment.compression_ratio > max_compression_ratio
    ):
        reasons.append("likely_repetition")
    if (
        segment.no_speech_prob is not None
        and segment.no_speech_prob >= min_no_speech_probability
        and (
            segment.avg_logprob is None
            or segment.avg_logprob < avg_logprob_threshold
        )
    ):
        reasons.append("likely_non_speech")
    return reasons


def _merge_intervals(
    intervals: list[UnclearSpeechInterval], merge_gap_seconds: float
) -> list[UnclearSpeechInterval]:
    if not intervals:
        return []
    merged: list[UnclearSpeechInterval] = []
    for interval in sorted(intervals, key=lambda item: item.start):
        if merged and interval.start <= merged[-1].end + merge_gap_seconds:
            previous = merged[-1]
            merged[-1] = UnclearSpeechInterval(
                start=previous.start,
                end=max(previous.end, interval.end),
                reasons=tuple(sorted(set(previous.reasons + interval.reasons))),
            )
        else:
            merged.append(interval)
    return merged


def _materially_overlaps(start: float, end: float, other_start: float, other_end: float) -> bool:
    overlap = max(0.0, min(end, other_end) - max(start, other_start))
    required = min(0.15, max(0.0, end - start) * 0.5)
    return overlap >= required and overlap > 0
