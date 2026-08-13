from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path
from typing import Any

import httpx

from video_localizer.errors import ConfigurationError, ProviderError
from video_localizer.languages import is_english, language_name, normalize_target_language
from video_localizer.models import Segment, Transcript, Translation
from video_localizer.providers.base import Transcriber, Translator
from video_localizer.text_metrics import speech_unit_count


_TRANSLATION_STYLE = "full-detail-continuous-american-v9"
_NATURAL_SPEECH_WORDS_PER_SECOND = 2.5
_MAX_TIMING_BUDGET_RATIO = 1.1
_TRANSLATION_BATCH_SIZE = 8
_MIN_NARRATION_SEGMENT_SECONDS = 4.0
_MAX_NARRATION_SEGMENT_SECONDS = 6.0


class OpenAITranscriber(Transcriber):
    name = "openai-transcriber"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        response_format: str = "json",
    ):
        if not api_key:
            raise ConfigurationError("OPENAI_API_KEY is required for real provider mode.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.response_format = response_format

    async def transcribe(self, audio_path: Path) -> Transcript:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with httpx.AsyncClient(timeout=_openai_timeout()) as client:
            response = await self._post_transcription(
                client,
                audio_path=audio_path,
                headers=headers,
                response_format=self.response_format,
            )
            used_response_format = self.response_format
            if _is_unsupported_response_format(response) and self.response_format != "json":
                response = await self._post_transcription(
                    client,
                    audio_path=audio_path,
                    headers=headers,
                    response_format="json",
                )
                used_response_format = "json"
        _raise_for_provider(response, "OpenAI transcription")
        payload = response.json()
        return Transcript(
            language=payload.get("language") or "zh",
            text=payload.get("text", ""),
            segments=_segments_from_payload(payload.get("segments", [])),
            provider_metadata={
                "model": self.model,
                "response_format": used_response_format,
                "raw_keys": sorted(payload.keys()),
            },
        )

    async def _post_transcription(
        self,
        client: httpx.AsyncClient,
        *,
        audio_path: Path,
        headers: dict[str, str],
        response_format: str,
    ) -> httpx.Response:
        data = {"model": self.model, "language": "zh", "response_format": response_format}
        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                with audio_path.open("rb") as file:
                    files = {"file": (audio_path.name, file, "audio/wav")}
                    response = await client.post(
                        f"{self.base_url}/audio/transcriptions",
                        headers=headers,
                        data=data,
                        files=files,
                    )
                if _should_retry_response(response) and attempt < 3:
                    await asyncio.sleep(attempt * 2)
                    continue
                return response
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt == 3:
                    break
                await asyncio.sleep(attempt * 2)
        raise ProviderError(f"OpenAI transcription failed after retries: {last_error}")


class OpenAITranslator(Translator):
    name = "openai-translator"

    def __init__(self, *, api_key: str | None, base_url: str, model: str):
        if not api_key:
            raise ConfigurationError("OPENAI_API_KEY is required for real provider mode.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def translate(self, transcript: Transcript, target_language: str) -> Translation:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        wants_segment_json = bool(transcript.segments)
        response_ids: list[str | None] = []
        usages: list[dict[str, Any] | None] = []
        translated_segments: list[Segment] = []
        humanization_refined = False
        narration_transcript = _coalesce_transcript_segments(transcript)

        async with httpx.AsyncClient(timeout=_openai_timeout()) as client:
            if not wants_segment_json:
                payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "system",
                            "content": _spoken_translation_instructions(target_language),
                        },
                        {
                            "role": "user",
                            "content": _translation_prompt(
                                transcript,
                                False,
                                target_language=target_language,
                            ),
                        },
                    ],
                }
                data, text = await self._request_translation(
                    client,
                    headers=headers,
                    payload=payload,
                    label="OpenAI translation",
                )
                response_ids.append(data.get("id"))
                usages.append(data.get("usage"))
                translated_text, translated_segments = _parse_translation_output(
                    text,
                    transcript=transcript,
                    wants_segment_json=False,
                )
            elif len(transcript.segments) > _TRANSLATION_BATCH_SIZE:
                (
                    translated_text,
                    translated_segments,
                    humanization_refined,
                    long_response_ids,
                    long_usages,
                ) = await self._translate_long_narration(
                    client,
                    headers=headers,
                    transcript=transcript,
                    narration_transcript=narration_transcript,
                    target_language=target_language,
                )
                response_ids.extend(long_response_ids)
                usages.extend(long_usages)
            else:
                for batch_number, batch_start in enumerate(
                    range(0, len(narration_transcript.segments), _TRANSLATION_BATCH_SIZE),
                    start=1,
                ):
                    source_segments = narration_transcript.segments[
                        batch_start : batch_start + _TRANSLATION_BATCH_SIZE
                    ]
                    batch_transcript = Transcript(
                        language=transcript.language,
                        text=transcript.text,
                        segments=source_segments,
                    )
                    batch_segments, refined, batch_response_ids, batch_usages = (
                        await self._translate_segment_batch(
                            client,
                            headers=headers,
                            transcript=batch_transcript,
                            batch_number=batch_number,
                            target_language=target_language,
                        )
                    )
                    translated_segments.extend(batch_segments)
                    humanization_refined = humanization_refined or refined
                    response_ids.extend(batch_response_ids)
                    usages.extend(batch_usages)
                translated_text = " ".join(
                    segment.text for segment in translated_segments
                ).strip()

        timing = _translation_timing_metrics(narration_transcript, translated_segments)
        return Translation(
            source_language=transcript.language,
            target_language=target_language,
            text=translated_text,
            segments=translated_segments,
            provider_metadata={
                "model": self.model,
                "response_id": response_ids[-1],
                "response_ids": response_ids,
                "usage": usages[-1],
                "usages": usages,
                "segment_preserving": wants_segment_json,
                "translation_style": (
                    _TRANSLATION_STYLE
                    if is_english(target_language)
                    else f"full-detail-continuous-{normalize_target_language(target_language)}-v1"
                ),
                "natural_speech_words_per_second": _NATURAL_SPEECH_WORDS_PER_SECOND,
                "translation_batch_size": _TRANSLATION_BATCH_SIZE,
                "source_segment_count": len(transcript.segments),
                "narration_segment_count": len(narration_transcript.segments),
                "humanization_refined": humanization_refined,
                "timing_word_budget": timing,
                "measured_voice_timing_repair_required": bool(timing["over_budget"]),
            },
        )

    async def repair_timing_segment(
        self,
        translation: Translation,
        *,
        segment_index: int,
        maximum_words: int,
        repair_attempt: int,
        required_tempo: float,
        maximum_tempo: float,
    ) -> Translation:
        """Rewrite one verified target-language scene after measured TTS timing overflows it."""

        if not 0 <= segment_index < len(translation.segments):
            raise ProviderError(f"Timing repair segment index is invalid: {segment_index}")
        maximum_words = max(2, int(maximum_words))
        current = translation.segments[segment_index]
        previous_text = (
            translation.segments[segment_index - 1].text if segment_index > 0 else ""
        )
        next_text = (
            translation.segments[segment_index + 1].text
            if segment_index + 1 < len(translation.segments)
            else ""
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        best = ""
        response_id: str | None = None
        usage: dict[str, Any] | None = None
        async with httpx.AsyncClient(timeout=_openai_timeout()) as client:
            for request_attempt in range(1, 4):
                prompt = (
                    "Rewrite only CURRENT LINE so the selected speaker can say it naturally inside its existing "
                    f"video scene. Use at most {maximum_words} words. Preserve every essential "
                    "fact, number, currency, place, comparison, and intent. Keep conversational "
                    f"natural {language_name(translation.target_language)} and natural sentence "
                    "endings. Do not add facts, stage "
                    "directions, labels, or SSML. PREVIOUS and NEXT are context only and must not "
                    "be repeated.\n\n"
                    f"PREVIOUS: {previous_text or '[none]'}\n"
                    f"CURRENT LINE: {current.text}\n"
                    f"NEXT: {next_text or '[none]'}\n"
                    f"MEASURED TEMPO: {required_tempo:.3f}x\n"
                    f"MAXIMUM NATURAL TEMPO: {maximum_tempo:.3f}x\n"
                    f"PIPELINE REPAIR ATTEMPT: {repair_attempt}\n"
                    f"WORD LIMIT: {maximum_words}\n"
                )
                if request_attempt > 1:
                    prompt += (
                        "The previous rewrite was still too long. Compress phrasing more strongly "
                        "without losing the key meaning.\n"
                    )
                payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "system",
                            "content": _spoken_translation_instructions(
                                translation.target_language
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "text": {
                        "format": _narration_response_format(translation.target_language)
                    },
                }
                data, output = await self._request_translation(
                    client,
                    headers=headers,
                    payload=payload,
                    label=(
                        f"OpenAI measured timing repair segment {segment_index + 1} "
                        f"attempt {request_attempt}"
                    ),
                )
                response_id = data.get("id")
                usage = data.get("usage")
                candidate = _parse_narration_output(output).strip()
                if candidate and (not best or _word_count(candidate) < _word_count(best)):
                    best = candidate
                if 0 < _word_count(candidate) <= maximum_words:
                    best = candidate
                    break
        original_word_count = _word_count(current.text)
        accepted_above_estimate = bool(
            best
            and maximum_words < _word_count(best) < original_word_count
        )
        if not best or (
            _word_count(best) > maximum_words and not accepted_above_estimate
        ):
            raise ProviderError(
                f"OpenAI could not repair segment {segment_index + 1} to "
                f"{maximum_words} words after measured voice timing."
            )
        repaired_segments = list(translation.segments)
        repaired_segments[segment_index] = Segment(
            start=current.start,
            end=current.end,
            text=best,
            speaker=current.speaker,
        )
        metadata = dict(translation.provider_metadata)
        repairs = list(metadata.get("measured_voice_timing_repairs") or [])
        repairs.append(
            {
                "segment_index": segment_index,
                "original_text": current.text,
                "repaired_text": best,
                "original_words": _word_count(current.text),
                "repaired_words": _word_count(best),
                "maximum_words": maximum_words,
                "accepted_above_estimated_limit": accepted_above_estimate,
                "required_tempo": round(required_tempo, 3),
                "maximum_tempo": round(maximum_tempo, 3),
                "repair_attempt": repair_attempt,
                "response_id": response_id,
                "usage": usage,
            }
        )
        metadata["measured_voice_timing_repairs"] = repairs
        metadata["humanization_refined"] = True
        return Translation(
            source_language=translation.source_language,
            target_language=translation.target_language,
            text=" ".join(segment.text for segment in repaired_segments).strip(),
            segments=repaired_segments,
            provider_metadata=metadata,
        )

    async def expand_continuous_narration(
        self,
        *,
        source_transcript: Transcript,
        translation: Translation,
        minimum_words: int,
        target_words: int,
        maximum_words: int,
    ) -> Translation:
        """Restore omitted source detail when a continuous narration is too short."""

        minimum_words = max(1, int(minimum_words))
        target_words = max(minimum_words, int(target_words))
        maximum_words = max(target_words, int(maximum_words))
        soft_minimum_words = max(1, math.ceil(minimum_words * 0.98))
        # Word budgets are estimates derived from speaking duration.  After all
        # normal condensation attempts fail, a tiny overage is safer than
        # rejecting an otherwise complete narration (or deleting source facts).
        # Three percent remains comfortably inside the profile's natural-pacing
        # allowance while preventing an endless 1-2% boundary failure.
        soft_maximum_words = max(
            maximum_words,
            math.ceil(maximum_words * 1.03),
        )
        narration_transcript = _coalesce_transcript_segments(source_transcript)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response_ids: list[str | None] = []
        usages: list[dict[str, Any] | None] = []
        best = ""
        best_distance = math.inf
        repair_mode = "single_pass"
        async with httpx.AsyncClient(timeout=_openai_timeout()) as client:
            for attempt in range(1, 4):
                payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "system",
                            "content": _spoken_translation_instructions(
                                translation.target_language
                            ),
                        },
                        {
                            "role": "user",
                            "content": _continuous_narration_expansion_prompt(
                                source_transcript,
                                translation.text,
                                minimum_words=minimum_words,
                                target_words=target_words,
                                maximum_words=maximum_words,
                                retry=attempt > 1,
                            ),
                        },
                    ],
                    "text": {
                        "format": _narration_response_format(translation.target_language)
                    },
                }
                data, output = await self._request_translation(
                    client,
                    headers=headers,
                    payload=payload,
                    label=f"OpenAI continuous narration expansion attempt {attempt}",
                )
                response_ids.append(data.get("id"))
                usages.append(data.get("usage"))
                candidate = _parse_narration_output(output)
                candidate_words = _word_count(candidate)
                distance = abs(candidate_words - target_words)
                if candidate_words and distance < best_distance:
                    best = candidate
                    best_distance = distance
                if minimum_words <= candidate_words <= maximum_words:
                    best = candidate
                    break

            best_words = _word_count(best)
            if not minimum_words <= best_words <= maximum_words:
                (
                    best,
                    chunk_response_ids,
                    chunk_usages,
                ) = await self._expand_continuous_narration_in_chunks(
                    client,
                    headers=headers,
                    source_transcript=source_transcript,
                    minimum_words=minimum_words,
                    target_words=target_words,
                    maximum_words=maximum_words,
                    target_language=translation.target_language,
                )
                response_ids.extend(chunk_response_ids)
                usages.extend(chunk_usages)
                repair_mode = "chronological_thought_groups"
                best_words = _word_count(best)
                if not minimum_words <= best_words <= maximum_words:
                    adjusted_best = best
                    adjusted_distance = abs(best_words - target_words)
                    for attempt in range(1, 3):
                        adjustment_payload = {
                            "model": self.model,
                            "input": [
                                {
                                    "role": "system",
                                    "content": _spoken_translation_instructions(
                                        translation.target_language
                                    ),
                                },
                                {
                                    "role": "user",
                                    "content": _continuous_narration_range_prompt(
                                        source_transcript,
                                        best,
                                        minimum_words=minimum_words,
                                        target_words=target_words,
                                        maximum_words=maximum_words,
                                        retry=attempt > 1,
                                    ),
                                },
                            ],
                            "text": {
                                "format": _narration_response_format(
                                    translation.target_language
                                )
                            },
                        }
                        data, output = await self._request_translation(
                            client,
                            headers=headers,
                            payload=adjustment_payload,
                            label=(
                                "OpenAI continuous narration global range adjustment "
                                f"attempt {attempt}"
                            ),
                        )
                        response_ids.append(data.get("id"))
                        usages.append(data.get("usage"))
                        candidate = _parse_narration_output(output)
                        candidate_words = _word_count(candidate)
                        distance = abs(candidate_words - target_words)
                        if candidate_words and distance < adjusted_distance:
                            adjusted_best = candidate
                            adjusted_distance = distance
                        if minimum_words <= candidate_words <= maximum_words:
                            adjusted_best = candidate
                            break
                    best = adjusted_best
                    best_words = _word_count(best)
                    repair_mode = "chronological_thought_groups_with_global_fit"
                accepted_below_estimated_limit = (
                    soft_minimum_words <= best_words < minimum_words
                )
                accepted_above_estimated_limit = (
                    maximum_words < best_words <= soft_maximum_words
                )
                if (
                    not minimum_words <= best_words <= maximum_words
                    and not accepted_below_estimated_limit
                    and not accepted_above_estimated_limit
                ):
                    raise ProviderError(
                        "OpenAI could not expand continuous narration into the required "
                        f"{minimum_words}-{maximum_words} word range; best was "
                        f"{best_words} words."
                    )
                if accepted_below_estimated_limit:
                    repair_mode = (
                        "chronological_thought_groups_with_global_fit_soft_underage"
                    )
                elif accepted_above_estimated_limit:
                    repair_mode = (
                        "chronological_thought_groups_with_global_fit_soft_overage"
                    )

            aligned_segments: list[Segment] = []
            expected_indexes = set(range(len(narration_transcript.segments)))
            for attempt in range(1, 3):
                alignment_payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "system",
                            "content": _spoken_translation_instructions(
                                translation.target_language
                            ),
                        },
                        {
                            "role": "user",
                            "content": _narration_alignment_prompt(
                                best,
                                narration_transcript,
                                retry=attempt > 1,
                            ),
                        },
                    ],
                    "text": {"format": _translation_response_format()},
                }
                data, output = await self._request_translation(
                    client,
                    headers=headers,
                    payload=alignment_payload,
                    label=f"OpenAI expanded narration alignment attempt {attempt}",
                )
                response_ids.append(data.get("id"))
                usages.append(data.get("usage"))
                _, candidate_segments, indexes = _parse_translation_output_details(
                    output,
                    transcript=narration_transcript,
                    wants_segment_json=True,
                )
                joined = " ".join(segment.text for segment in candidate_segments)
                if indexes == expected_indexes and _same_word_sequence(joined, best):
                    aligned_segments = candidate_segments
                    break
            if not aligned_segments:
                aligned_segments = _allocate_narration_by_capacity(
                    best,
                    narration_transcript,
                )

        timing = _translation_timing_metrics(narration_transcript, aligned_segments)
        metadata = dict(translation.provider_metadata)
        metadata.update(
            {
                "response_id": response_ids[-1],
                "response_ids": list(metadata.get("response_ids") or []) + response_ids,
                "usage": usages[-1],
                "usages": list(metadata.get("usages") or []) + usages,
                "humanization_refined": True,
                "timing_word_budget": timing,
                "continuous_narration_repair": {
                    "original_words": _word_count(translation.text),
                    "repaired_words": _word_count(best),
                    "minimum_words": minimum_words,
                    "soft_minimum_words": soft_minimum_words,
                    "target_words": target_words,
                    "maximum_words": maximum_words,
                    "soft_maximum_words": soft_maximum_words,
                    "accepted_above_estimated_limit": (
                        maximum_words < _word_count(best) <= soft_maximum_words
                    ),
                    "accepted_below_estimated_limit": (
                        soft_minimum_words <= _word_count(best) < minimum_words
                    ),
                    "mode": repair_mode,
                },
            }
        )
        return Translation(
            source_language=translation.source_language,
            target_language=translation.target_language,
            text=best,
            segments=aligned_segments,
            provider_metadata=metadata,
        )

    async def ensure_continuous_narration_coverage(
        self,
        *,
        source_transcript: Transcript,
        translation: Translation,
        minimum_words: int,
        target_words: int,
        maximum_words: int,
    ) -> Translation:
        """Audit every source fact and repair omissions before paid media stages."""

        minimum_words = max(1, int(minimum_words))
        target_words = max(minimum_words, int(target_words))
        maximum_words = max(target_words, int(maximum_words))
        narration_transcript = _coalesce_transcript_segments(source_transcript)
        protected_tokens = _protected_source_tokens(source_transcript)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        current = translation
        audits: list[dict[str, Any]] = []
        response_ids: list[str | None] = []
        usages: list[dict[str, Any] | None] = []
        repair_attempts = 0

        async with httpx.AsyncClient(timeout=_openai_timeout()) as client:
            for audit_attempt in range(1, 4):
                audit_payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "system",
                            "content": (
                                "You are a bilingual factual-completeness auditor. "
                                "Audit meaning only and do not rewrite the narration."
                            ),
                        },
                        {
                            "role": "user",
                            "content": _continuous_coverage_audit_prompt(
                                source_transcript,
                                current.text,
                                protected_tokens=protected_tokens,
                            ),
                        },
                    ],
                    "text": {"format": _coverage_audit_response_format()},
                }
                data, output = await self._request_translation(
                    client,
                    headers=headers,
                    payload=audit_payload,
                    label=f"OpenAI continuous content coverage audit {audit_attempt}",
                )
                response_ids.append(data.get("id"))
                usages.append(data.get("usage"))
                missing = _parse_coverage_audit_output(
                    output,
                    segment_count=len(source_transcript.segments),
                )
                missing = _add_missing_protected_tokens(
                    missing,
                    source_transcript=source_transcript,
                    narration=current.text,
                    protected_tokens=protected_tokens,
                )
                missing_indexes = sorted(
                    {
                        int(index)
                        for item in missing
                        for index in item.get("source_indexes", [])
                    }
                )
                coverage_ratio = (
                    max(0.0, 1.0 - len(missing_indexes) / len(source_transcript.segments))
                    if source_transcript.segments
                    else 1.0
                )
                audits.append(
                    {
                        "attempt": audit_attempt,
                        "passed": not missing,
                        "coverage_ratio": round(coverage_ratio, 3),
                        "missing_details": missing,
                    }
                )
                if not missing:
                    metadata = dict(current.provider_metadata)
                    metadata.update(
                        {
                            "response_id": response_ids[-1],
                            "response_ids": list(metadata.get("response_ids") or [])
                            + response_ids,
                            "usage": usages[-1],
                            "usages": list(metadata.get("usages") or []) + usages,
                            "continuous_content_coverage": {
                                "passed": True,
                                "coverage_ratio": 1.0,
                                "source_segments": len(source_transcript.segments),
                                "protected_tokens": protected_tokens,
                                "repair_attempts": repair_attempts,
                                "audits": audits,
                            },
                        }
                    )
                    return Translation(
                        source_language=current.source_language,
                        target_language=current.target_language,
                        text=current.text,
                        segments=current.segments,
                        provider_metadata=metadata,
                    )

                if audit_attempt >= 3:
                    break

                repair_attempts += 1
                repair_payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "system",
                            "content": _spoken_translation_instructions(
                                translation.target_language
                            ),
                        },
                        {
                            "role": "user",
                            "content": _continuous_coverage_repair_prompt(
                                source_transcript,
                                current.text,
                                missing,
                                minimum_words=minimum_words,
                                target_words=target_words,
                                maximum_words=maximum_words,
                                retry=repair_attempts > 1,
                            ),
                        },
                    ],
                    "text": {
                        "format": _narration_response_format(translation.target_language)
                    },
                }
                data, output = await self._request_translation(
                    client,
                    headers=headers,
                    payload=repair_payload,
                    label=f"OpenAI continuous content coverage repair {repair_attempts}",
                )
                response_ids.append(data.get("id"))
                usages.append(data.get("usage"))
                candidate = _parse_narration_output(output)
                candidate_words = _word_count(candidate)
                if not minimum_words <= candidate_words <= maximum_words:
                    continue

                aligned_segments: list[Segment] = []
                alignment_payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "system",
                            "content": _spoken_translation_instructions(
                                translation.target_language
                            ),
                        },
                        {
                            "role": "user",
                            "content": _narration_alignment_prompt(
                                candidate,
                                narration_transcript,
                                retry=False,
                            ),
                        },
                    ],
                    "text": {"format": _translation_response_format()},
                }
                data, output = await self._request_translation(
                    client,
                    headers=headers,
                    payload=alignment_payload,
                    label=(
                        "OpenAI content-complete continuous narration alignment "
                        f"{repair_attempts}"
                    ),
                )
                response_ids.append(data.get("id"))
                usages.append(data.get("usage"))
                _, candidate_segments, indexes = _parse_translation_output_details(
                    output,
                    transcript=narration_transcript,
                    wants_segment_json=True,
                )
                expected_indexes = set(range(len(narration_transcript.segments)))
                joined = " ".join(segment.text for segment in candidate_segments)
                if indexes == expected_indexes and _same_word_sequence(joined, candidate):
                    aligned_segments = candidate_segments
                if not aligned_segments:
                    aligned_segments = _allocate_narration_by_capacity(
                        candidate,
                        narration_transcript,
                    )
                timing = _translation_timing_metrics(
                    narration_transcript,
                    aligned_segments,
                )
                metadata = dict(current.provider_metadata)
                metadata.update(
                    {
                        "humanization_refined": True,
                        "timing_word_budget": timing,
                    }
                )
                current = Translation(
                    source_language=current.source_language,
                    target_language=current.target_language,
                    text=candidate,
                    segments=aligned_segments,
                    provider_metadata=metadata,
                )

        missing_summary = "; ".join(
            str(item.get("missing_meaning") or "missing source detail")
            for item in (audits[-1].get("missing_details") if audits else [])
        )
        raise ProviderError(
            "Continuous narration still omitted source content after automatic repair: "
            + (missing_summary or "coverage audit did not pass")
        )

    async def _expand_continuous_narration_in_chunks(
        self,
        client: httpx.AsyncClient,
        *,
        headers: dict[str, str],
        source_transcript: Transcript,
        minimum_words: int,
        target_words: int,
        maximum_words: int,
        target_language: str,
    ) -> tuple[str, list[str | None], list[dict[str, Any] | None]]:
        chunks = _partition_transcript_for_expansion(source_transcript, count=4)
        if not chunks:
            return "", [], []
        total_duration = sum(
            max(0.0, chunk.segments[-1].end - chunk.segments[0].start)
            for chunk in chunks
            if chunk.segments
        )
        response_ids: list[str | None] = []
        usages: list[dict[str, Any] | None] = []
        expanded_parts: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            duration = max(0.0, chunk.segments[-1].end - chunk.segments[0].start)
            share = duration / total_duration if total_duration > 0 else 1 / len(chunks)
            chunk_minimum = max(1, math.floor(minimum_words * share))
            chunk_target = max(chunk_minimum, round(target_words * share))
            chunk_maximum = max(chunk_target, math.ceil(maximum_words * share))
            previous_tail = " ".join(" ".join(expanded_parts).split()[-18:])
            best_part = ""
            best_distance = math.inf
            for attempt in range(1, 3):
                payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "system",
                            "content": _spoken_translation_instructions(target_language),
                        },
                        {
                            "role": "user",
                            "content": _continuous_narration_chunk_prompt(
                                chunk,
                                chunk_index=index,
                                chunk_count=len(chunks),
                                previous_english_tail=previous_tail,
                                minimum_words=chunk_minimum,
                                target_words=chunk_target,
                                maximum_words=chunk_maximum,
                                retry=attempt > 1,
                            ),
                        },
                    ],
                    "text": {"format": _narration_response_format(target_language)},
                }
                data, output = await self._request_translation(
                    client,
                    headers=headers,
                    payload=payload,
                    label=(
                        f"OpenAI continuous narration thought group {index} "
                        f"attempt {attempt}"
                    ),
                )
                response_ids.append(data.get("id"))
                usages.append(data.get("usage"))
                candidate = _parse_narration_output(output)
                candidate_words = _word_count(candidate)
                distance = abs(candidate_words - chunk_target)
                if candidate_words and distance < best_distance:
                    best_part = candidate
                    best_distance = distance
                if chunk_minimum <= candidate_words <= chunk_maximum:
                    best_part = candidate
                    break
            if not best_part:
                return "", response_ids, usages
            expanded_parts.append(best_part)
        return " ".join(expanded_parts).strip(), response_ids, usages

    async def _translate_long_narration(
        self,
        client: httpx.AsyncClient,
        *,
        headers: dict[str, str],
        transcript: Transcript,
        narration_transcript: Transcript,
        target_language: str,
    ) -> tuple[
        str,
        list[Segment],
        bool,
        list[str | None],
        list[dict[str, Any] | None],
    ]:
        target_words = sum(
            _target_word_count(segment) for segment in narration_transcript.segments
        )
        # Keep the long-narration gate consistent with the final timing check below.
        # The small headroom allows normal conversational variation without forcing
        # an otherwise natural script through repeated, increasingly terse rewrites.
        max_words = math.floor(target_words * _MAX_TIMING_BUDGET_RATIO)
        response_ids: list[str | None] = []
        usages: list[dict[str, Any] | None] = []
        narration = ""
        best_narration = ""
        refined = False

        for attempt in range(1, 6):
            if attempt == 1:
                prompt = _long_narration_prompt(
                    transcript,
                    narration_transcript,
                    target_words=target_words,
                    max_words=max_words,
                )
            elif attempt <= 3:
                prompt = _long_narration_refinement_prompt(
                    best_narration or narration,
                    transcript,
                    narration_transcript,
                    target_words=target_words,
                    max_words=max_words,
                )
                refined = True
            else:
                prompt = _strict_narration_compression_prompt(
                    best_narration or narration,
                    target_words=target_words,
                    max_words=max_words,
                )
                refined = True
            payload = {
                "model": self.model,
                "input": [
                    {"role": "system", "content": _spoken_translation_instructions(target_language)},
                    {"role": "user", "content": prompt},
                ],
                "text": {"format": _narration_response_format(target_language)},
            }
            data, output = await self._request_translation(
                client,
                headers=headers,
                payload=payload,
                label=f"OpenAI natural narration attempt {attempt}",
            )
            response_ids.append(data.get("id"))
            usages.append(data.get("usage"))
            candidate = _parse_narration_output(output)
            candidate_word_count = _word_count(candidate)
            if candidate_word_count and (
                not best_narration
                or candidate_word_count < _word_count(best_narration)
            ):
                best_narration = candidate
            if 0 < candidate_word_count <= max_words:
                narration = candidate
                break
            narration = best_narration
        if not narration:
            narration = best_narration
        if not narration:
            raise ProviderError("OpenAI did not return a continuous narration draft.")

        aligned_segments: list[Segment] = []
        force_scene_refinement = False
        expected_indexes = set(range(len(narration_transcript.segments)))
        for attempt in range(1, 4):
            payload = {
                "model": self.model,
                "input": [
                    {"role": "system", "content": _spoken_translation_instructions(target_language)},
                    {
                        "role": "user",
                        "content": _narration_alignment_prompt(
                            narration,
                            narration_transcript,
                            retry=attempt > 1,
                        ),
                    },
                ],
                "text": {"format": _translation_response_format()},
            }
            data, output = await self._request_translation(
                client,
                headers=headers,
                payload=payload,
                label=f"OpenAI narration alignment attempt {attempt}",
            )
            response_ids.append(data.get("id"))
            usages.append(data.get("usage"))
            _, candidate_segments, indexes = _parse_translation_output_details(
                output,
                transcript=narration_transcript,
                wants_segment_json=True,
            )
            joined = " ".join(segment.text for segment in candidate_segments)
            if indexes == expected_indexes and _same_word_sequence(joined, narration):
                aligned_segments = candidate_segments
                break
        if not aligned_segments:
            aligned_segments = _allocate_narration_by_capacity(
                narration,
                narration_transcript,
            )
            force_scene_refinement = True
            refined = True

        scene_timing = _translation_timing_metrics(
            narration_transcript,
            aligned_segments,
        )
        for attempt in range(1, 3):
            if not scene_timing["over_budget_segments"] and not force_scene_refinement:
                break
            payload = {
                "model": self.model,
                "input": [
                    {
                        "role": "system",
                        "content": _spoken_translation_instructions(target_language),
                    },
                    {
                        "role": "user",
                        "content": _scene_timing_refinement_prompt(
                            transcript,
                            narration_transcript,
                            aligned_segments,
                            scene_timing=scene_timing,
                            retry=attempt > 1,
                        ),
                    },
                ],
                "text": {"format": _translation_response_format()},
            }
            data, output = await self._request_translation(
                client,
                headers=headers,
                payload=payload,
                label=f"OpenAI scene timing refinement attempt {attempt}",
            )
            response_ids.append(data.get("id"))
            usages.append(data.get("usage"))
            _, candidate_segments, indexes = _parse_translation_output_details(
                output,
                transcript=narration_transcript,
                wants_segment_json=True,
            )
            candidate_segments.sort(key=lambda segment: (segment.start, segment.end))
            candidate_timing = _translation_timing_metrics(
                narration_transcript,
                candidate_segments,
            )
            if (
                indexes == expected_indexes
                and all(segment.text.strip() for segment in candidate_segments)
                and (
                    force_scene_refinement
                    or _total_segment_overage(candidate_timing)
                    < _total_segment_overage(scene_timing)
                )
            ):
                aligned_segments = candidate_segments
                narration = " ".join(segment.text for segment in aligned_segments).strip()
                scene_timing = candidate_timing
                force_scene_refinement = False
                refined = True
        if force_scene_refinement:
            aligned_segments = _allocate_narration_by_capacity(
                narration,
                narration_transcript,
            )
            scene_timing = _translation_timing_metrics(
                narration_transcript,
                aligned_segments,
            )
            refined = True
        aligned_segments, scene_timing, compression_refined = (
            await self._compress_scene_overages(
                client,
                headers=headers,
                narration_transcript=narration_transcript,
                aligned_segments=aligned_segments,
                response_ids=response_ids,
                usages=usages,
                target_language=target_language,
            )
        )
        narration = " ".join(segment.text for segment in aligned_segments).strip()
        refined = refined or compression_refined
        return narration, aligned_segments, refined, response_ids, usages

    async def _translate_scene_batches(
        self,
        client: httpx.AsyncClient,
        *,
        headers: dict[str, str],
        transcript: Transcript,
        narration_transcript: Transcript,
        target_language: str,
        response_ids: list[str | None],
        usages: list[dict[str, Any] | None],
    ) -> tuple[
        str,
        list[Segment],
        bool,
        list[str | None],
        list[dict[str, Any] | None],
    ]:
        scene_segments: list[Segment] = []
        refined = True
        for batch_number, batch_start in enumerate(
            range(0, len(narration_transcript.segments), _TRANSLATION_BATCH_SIZE),
            start=1,
        ):
            batch_transcript = Transcript(
                language=narration_transcript.language,
                text=transcript.text,
                segments=narration_transcript.segments[
                    batch_start : batch_start + _TRANSLATION_BATCH_SIZE
                ],
            )
            (
                batch_segments,
                batch_refined,
                batch_response_ids,
                batch_usages,
            ) = await self._translate_segment_batch(
                client,
                headers=headers,
                transcript=batch_transcript,
                batch_number=batch_number,
                target_language=target_language,
            )
            scene_segments.extend(batch_segments)
            response_ids.extend(batch_response_ids)
            usages.extend(batch_usages)
            refined = refined or batch_refined
        if len(scene_segments) != len(narration_transcript.segments):
            raise ProviderError(
                "OpenAI scene-batch fallback did not return every narration window."
            )
        timing = _translation_timing_metrics(narration_transcript, scene_segments)
        scene_segments, timing, _ = await self._compress_scene_overages(
            client,
            headers=headers,
            narration_transcript=narration_transcript,
            aligned_segments=scene_segments,
            response_ids=response_ids,
            usages=usages,
            target_language=target_language,
        )
        narration = " ".join(segment.text for segment in scene_segments).strip()
        return narration, scene_segments, refined, response_ids, usages

    async def _compress_scene_overages(
        self,
        client: httpx.AsyncClient,
        *,
        headers: dict[str, str],
        narration_transcript: Transcript,
        aligned_segments: list[Segment],
        response_ids: list[str | None],
        usages: list[dict[str, Any] | None],
        target_language: str,
    ) -> tuple[list[Segment], dict[str, Any], bool]:
        scene_timing = _translation_timing_metrics(
            narration_transcript,
            aligned_segments,
        )
        refined = False
        for attempt in range(1, 4):
            if not scene_timing["over_budget_segments"]:
                break
            overage_indexes = [
                int(item["index"]) for item in scene_timing["over_budget_segments"]
            ]
            subset_transcript = Transcript(
                language=narration_transcript.language,
                text=narration_transcript.text,
                segments=[
                    narration_transcript.segments[index] for index in overage_indexes
                ],
            )
            payload = {
                "model": self.model,
                "input": [
                    {"role": "system", "content": _spoken_translation_instructions(target_language)},
                    {
                        "role": "user",
                        "content": _strict_scene_compression_prompt(
                            narration_transcript,
                            aligned_segments,
                            overage_indexes=overage_indexes,
                            retry=attempt > 1,
                        ),
                    },
                ],
                "text": {"format": _translation_response_format()},
            }
            data, output = await self._request_translation(
                client,
                headers=headers,
                payload=payload,
                label=f"OpenAI strict scene compression attempt {attempt}",
            )
            response_ids.append(data.get("id"))
            usages.append(data.get("usage"))
            _, compact_segments, indexes = _parse_translation_output_details(
                output,
                transcript=subset_transcript,
                wants_segment_json=True,
            )
            if indexes != set(range(len(overage_indexes))):
                continue
            compact_segments.sort(key=lambda segment: (segment.start, segment.end))
            changed = False
            for original_index, compact in zip(
                overage_indexes,
                compact_segments,
                strict=False,
            ):
                current = aligned_segments[original_index]
                if 0 < _word_count(compact.text) < _word_count(current.text):
                    aligned_segments[original_index] = Segment(
                        start=current.start,
                        end=current.end,
                        text=compact.text,
                        speaker=current.speaker,
                    )
                    changed = True
            if changed:
                scene_timing = _translation_timing_metrics(
                    narration_transcript,
                    aligned_segments,
                )
                refined = True
        for item in list(scene_timing["over_budget_segments"]):
            original_index = int(item["index"])
            source = narration_transcript.segments[original_index]
            for attempt in range(1, 4):
                current = aligned_segments[original_index]
                if _word_count(current.text) <= _segment_word_limit(source):
                    break
                payload = {
                    "model": self.model,
                    "input": [
                    {"role": "system", "content": _spoken_translation_instructions(target_language)},
                        {
                            "role": "user",
                            "content": _single_scene_compression_prompt(
                                source,
                                current.text,
                                retry=attempt > 1,
                            ),
                        },
                    ],
                "text": {"format": _narration_response_format(target_language)},
                }
                data, output = await self._request_translation(
                    client,
                    headers=headers,
                    payload=payload,
                    label=(
                        f"OpenAI single-scene compression {original_index + 1} "
                        f"attempt {attempt}"
                    ),
                )
                response_ids.append(data.get("id"))
                usages.append(data.get("usage"))
                compact = _parse_narration_output(output)
                if 0 < _word_count(compact) < _word_count(current.text):
                    aligned_segments[original_index] = Segment(
                        start=current.start,
                        end=current.end,
                        text=compact,
                        speaker=current.speaker,
                    )
                    refined = True
            scene_timing = _translation_timing_metrics(
                narration_transcript,
                aligned_segments,
            )
        return aligned_segments, scene_timing, refined

    async def _translate_segment_batch(
        self,
        client: httpx.AsyncClient,
        *,
        headers: dict[str, str],
        transcript: Transcript,
        batch_number: int,
        target_language: str,
    ) -> tuple[list[Segment], bool, list[str | None], list[dict[str, Any] | None]]:
        expected_indexes = set(range(len(transcript.segments)))
        response_ids: list[str | None] = []
        usages: list[dict[str, Any] | None] = []
        translated_segments: list[Segment] = []
        indexes: set[int] = set()

        for completeness_attempt in range(1, 3):
            payload = {
                "model": self.model,
                "input": [
                    {
                        "role": "system",
                        "content": _spoken_translation_instructions(target_language),
                    },
                    {
                        "role": "user",
                        "content": _translation_prompt(
                            transcript,
                            True,
                            target_language=target_language,
                            completeness_retry=completeness_attempt > 1,
                        ),
                    },
                ],
                "text": {"format": _translation_response_format()},
            }
            data, text = await self._request_translation(
                client,
                headers=headers,
                payload=payload,
                label=f"OpenAI translation batch {batch_number}",
            )
            response_ids.append(data.get("id"))
            usages.append(data.get("usage"))
            _, translated_segments, indexes = _parse_translation_output_details(
                text,
                transcript=transcript,
                wants_segment_json=True,
            )
            if indexes == expected_indexes:
                break
        if indexes != expected_indexes:
            missing = sorted(expected_indexes - indexes)
            raise ProviderError(
                f"OpenAI translation batch {batch_number} omitted segment indexes: {missing}"
            )

        timing = _translation_timing_metrics(transcript, translated_segments)
        refined = False
        for refinement_attempt in range(1, 3):
            if not timing["over_budget"]:
                break
            refinement_payload = {
                "model": self.model,
                "input": [
                    {
                        "role": "system",
                        "content": _spoken_translation_instructions(target_language),
                    },
                    {
                        "role": "user",
                        "content": _translation_refinement_prompt(
                            transcript,
                            translated_segments,
                            timing=timing,
                        ),
                    },
                ],
                "text": {"format": _translation_response_format()},
            }
            refinement_data, refinement_text = await self._request_translation(
                client,
                headers=headers,
                payload=refinement_payload,
                label=(
                    f"OpenAI translation timing refinement batch {batch_number} "
                    f"attempt {refinement_attempt}"
                ),
            )
            response_ids.append(refinement_data.get("id"))
            usages.append(refinement_data.get("usage"))
            _, refined_segments, refined_indexes = _parse_translation_output_details(
                refinement_text,
                transcript=transcript,
                wants_segment_json=True,
            )
            refined_timing = _translation_timing_metrics(transcript, refined_segments)
            if refined_indexes == expected_indexes and _is_better_timed_translation(
                transcript,
                current_timing=timing,
                refined_timing=refined_timing,
            ):
                translated_segments = refined_segments
                timing = refined_timing
                refined = True
            else:
                break

        return translated_segments, refined, response_ids, usages

    async def _request_translation(
        self,
        client: httpx.AsyncClient,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        label: str,
    ) -> tuple[dict[str, Any], str]:
        response = await _post_with_retries(
            client,
            f"{self.base_url}/responses",
            headers=headers,
            json=payload,
            label=label,
        )
        _raise_for_provider(response, label)
        data = response.json()
        return data, data.get("output_text") or _extract_response_text(data)


def _segments_from_payload(items: list[dict[str, Any]]) -> list[Segment]:
    segments: list[Segment] = []
    for item in items:
        try:
            segments.append(
                Segment(
                    start=float(item.get("start", 0)),
                    end=float(item.get("end", 0)),
                    text=str(item.get("text", "")),
                    avg_logprob=_optional_float(item.get("avg_logprob")),
                    compression_ratio=_optional_float(item.get("compression_ratio")),
                    no_speech_prob=_optional_float(item.get("no_speech_prob")),
                )
            )
        except (TypeError, ValueError):
            continue
    return segments


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_response_text(payload: dict[str, Any]) -> str:
    pieces: list[str] = []
    for item in payload.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"} and "text" in content:
                pieces.append(content["text"])
    return "\n".join(pieces)


def _is_unsupported_response_format(response: httpx.Response) -> bool:
    if response.status_code != 400:
        return False
    try:
        error = response.json().get("error", {})
    except ValueError:
        return False
    message = str(error.get("message", "")).lower()
    return error.get("param") == "response_format" or "response_format" in message


async def _post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    json: dict[str, Any],
    label: str,
    attempts: int = 4,
) -> httpx.Response:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = await client.post(url, headers=headers, json=json)
            if _should_retry_response(response) and attempt < attempts:
                await asyncio.sleep(attempt * 3)
                continue
            return response
        except httpx.HTTPError as exc:
            last_error = exc
            if attempt == attempts:
                break
            await asyncio.sleep(attempt * 3)
    raise ProviderError(f"{label} failed after {attempts} connection attempts: {last_error}")


def _should_retry_response(response: httpx.Response) -> bool:
    return response.status_code in {408, 409, 429, 500, 502, 503, 504}


def _openai_timeout() -> httpx.Timeout:
    return httpx.Timeout(connect=30, read=300, write=120, pool=30)


def _translation_prompt(
    transcript: Transcript,
    wants_segment_json: bool,
    *,
    target_language: str,
    completeness_retry: bool = False,
) -> str:
    target_name = _spoken_target_name(target_language)
    if not wants_segment_json:
        return (
            f"Adapt this Chinese transcript into natural spoken {target_name} for narration. "
            "Return only the narration text.\n\n"
            f"Chinese transcript:\n{transcript.text}"
        )

    segments = [
        {
            "index": index,
            "start": segment.start,
            "end": segment.end,
            "duration_seconds": round(max(0.0, segment.end - segment.start), 3),
            "max_words": _target_word_count(segment),
            "text": segment.text,
        }
        for index, segment in enumerate(transcript.segments)
    ]
    total_word_budget = sum(int(segment["max_words"]) for segment in segments)
    completeness_instruction = ""
    if completeness_retry:
        expected = ", ".join(str(index) for index in range(len(segments)))
        completeness_instruction = (
            " Your previous answer omitted one or more items. This retry must contain exactly these "
            f"indexes, each once: {expected}."
        )
    return (
        f"Adapt every Chinese segment into conversational spoken {target_name}. "
        f"The complete translation must contain no more than {total_word_budget} words. "
        "Each segment's max_words value is a hard maximum, not a suggestion. Count the words before "
        "responding. Preserve every distinct factual claim, number, reason, and personal detail; use "
        "compact idiomatic phrasing and adjacent-window redistribution before omitting information. "
        "Never pad the narration, but use the available word budget when it protects source meaning. "
        "Keep every index exactly once and make adjacent segments sound like "
        "one continuous human conversation. Group related ideas into connected thought groups instead "
        "of ending every visual window as a separate sentence. The full text field must be the "
        "segments joined in order. "
        f"Return only the requested structured JSON.{completeness_instruction}\n\n"
        f"{json.dumps({'full_chinese_context': transcript.text, 'segments': segments}, ensure_ascii=False)}"
    )


def _long_narration_prompt(
    transcript: Transcript,
    narration_transcript: Transcript,
    *,
    target_words: int,
    max_words: int,
) -> str:
    windows = [
        {
            "index": index,
            "start": segment.start,
            "end": segment.end,
            "max_words": _target_word_count(segment),
            "chinese": segment.text,
        }
        for index, segment in enumerate(narration_transcript.segments)
    ]
    ideal_words = math.floor(target_words * 0.92)
    return (
        "Create one continuous target-language voiceover from the Chinese transcript below. "
        "Adapt the ideas as natural speech rather than translating line by line. Preserve every "
        "distinct factual claim, number, reason, first-person detail, and any letters or labels "
        "being explained on screen. Remove only true repetition and use compact idiomatic phrasing; "
        "do not shorten by dropping source information that can fit the available word budget. Follow "
        "the supplied windows in order so every idea occurs near its matching visual scene. Group "
        "related ideas into connected thought groups; use commas, semicolons, or em dashes inside a "
        "thought, and use periods only at genuine topic boundaries. Avoid repeated short declarations "
        "that make the voice end each phrase with a stiff falling cadence. "
        f"Aim for about {ideal_words} words and never exceed {max_words} words. Count the words "
        "before responding. Return only the requested structured output.\n\n"
        f"{json.dumps({'full_chinese_transcript': transcript.text, 'visual_windows': windows}, ensure_ascii=False)}"
    )


def _continuous_narration_expansion_prompt(
    transcript: Transcript,
    current_narration: str,
    *,
    minimum_words: int,
    target_words: int,
    maximum_words: int,
    retry: bool,
) -> str:
    retry_instruction = ""
    if retry:
        retry_instruction = (
            " The previous repair missed the required word range. Count the words before "
            "responding and stay inside the range exactly."
        )
    return (
        "The current target-language voiceover is too short and runs far ahead of the video. "
        "Rewrite it as one continuous, relaxed narration. Restore distinct facts, numbers, "
        "reasons, personal details, examples, and transitions from the complete Chinese source "
        "that the current draft compressed or omitted. Keep the original order so later ideas "
        "remain near the later visuals. Do not add facts, repeat ideas, pad with empty filler, or "
        "divide the result into scene-by-scene sentences. Use connected thought groups and natural "
        "emotional phrasing. "
        f"Use at least {minimum_words} words, aim for {target_words} words, and never exceed "
        f"{maximum_words} words.{retry_instruction} Return only the requested structured output.\n\n"
        f"{json.dumps({'full_chinese_transcript': transcript.text, 'current_english_voiceover': current_narration}, ensure_ascii=False)}"
    )


def _continuous_narration_chunk_prompt(
    transcript: Transcript,
    *,
    chunk_index: int,
    chunk_count: int,
    previous_english_tail: str,
    minimum_words: int,
    target_words: int,
    maximum_words: int,
    retry: bool,
) -> str:
    retry_instruction = ""
    if retry:
        retry_instruction = (
            " The previous version missed the word range. Count carefully before responding."
        )
    position = (
        "opening"
        if chunk_index == 1
        else "closing"
        if chunk_index == chunk_count
        else "middle"
    )
    return (
        f"Write the {position} thought group of one continuous target-language voiceover. "
        "Translate every distinct fact, number, example, and personal detail in this Chinese "
        "excerpt, in the same order. Use connected, conversational phrasing; do not add an "
        "introduction, summary, repeated setup, scene label, or filler. The previous narration tail "
        "is context only—continue naturally without repeating it. "
        f"Use at least {minimum_words} words, aim for {target_words}, and never exceed "
        f"{maximum_words}.{retry_instruction} Return only the requested structured output.\n\n"
        f"{json.dumps({'part': chunk_index, 'total_parts': chunk_count, 'previous_english_tail': previous_english_tail, 'chinese_excerpt': transcript.text}, ensure_ascii=False)}"
    )


def _continuous_narration_range_prompt(
    transcript: Transcript,
    current_narration: str,
    *,
    minimum_words: int,
    target_words: int,
    maximum_words: int,
    retry: bool,
) -> str:
    current_words = _word_count(current_narration)
    direction = "condense" if current_words > maximum_words else "expand"
    retry_instruction = ""
    if retry:
        retry_instruction = (
            " The previous adjustment still missed the range; count the final words carefully."
        )
    return (
        f"{direction.capitalize()} this complete continuous target-language voiceover to fit the video, "
        "while preserving every distinct source fact, number, relationship, personal detail, and "
        "the original order. Keep one connected, natural narration with no scene "
        "labels, repeated setup, invented facts, or empty filler. Combine wording rather than "
        "dropping facts when shortening. Restore omitted source detail rather than repeating ideas "
        "when lengthening. "
        f"The current version has {current_words} words. Use at least {minimum_words}, aim for "
        f"{target_words}, and never exceed {maximum_words}.{retry_instruction} Return only the "
        "requested structured output.\n\n"
        f"{json.dumps({'full_chinese_transcript': transcript.text, 'current_english_voiceover': current_narration}, ensure_ascii=False)}"
    )


def _continuous_coverage_audit_prompt(
    transcript: Transcript,
    narration: str,
    *,
    protected_tokens: list[str],
) -> str:
    segments = [
        {
            "index": index,
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "chinese": segment.text,
        }
        for index, segment in enumerate(transcript.segments)
    ]
    return (
        "Compare the complete Chinese source with the target-language narration for factual coverage. "
        "Treat adjacent source fragments as one thought, but report every distinct meaning that "
        "is absent, mistranslated, or moved so far that it describes the wrong visual. Pay special "
        "attention to every number, year, money amount, contrast, reason, personal detail, list "
        "item, and onscreen letter or label with its definition. Exact wording is not required. "
        "Do not flag style differences, harmless compression, or facts that are clearly expressed "
        "elsewhere in the narration. Every protected token must remain explicit and retain its "
        "correct source meaning. Return an empty missing_details array only when all distinct source "
        "content is covered in chronological order.\n\n"
        f"{json.dumps({'protected_tokens': protected_tokens, 'source_segments': segments, 'english_narration': narration}, ensure_ascii=False)}"
    )


def _continuous_coverage_repair_prompt(
    transcript: Transcript,
    narration: str,
    missing_details: list[dict[str, Any]],
    *,
    minimum_words: int,
    target_words: int,
    maximum_words: int,
    retry: bool,
) -> str:
    retry_instruction = (
        " This is a retry: verify each listed omission explicitly before responding."
        if retry
        else ""
    )
    missing_indexes = {
        int(index)
        for item in missing_details
        for index in item.get("source_indexes", [])
        if isinstance(index, int) or str(index).isdigit()
    }
    exact_values_to_restore = list(
        dict.fromkeys(
            token
            for index in sorted(missing_indexes)
            if 0 <= index < len(transcript.segments)
            for token in _protected_tokens_from_text(transcript.segments[index].text)
            if re.fullmatch(r"\d+(?:\.\d+)?", token)
        )
    )
    return (
        "Repair this continuous target-language voiceover so it preserves every distinct source "
        "fact while staying natural and conversational. Explicitly restore every listed missing or "
        "mistranslated detail, including onscreen letters and what each letter means. Keep all ideas "
        "in the original chronological order so the narration remains near the matching visuals. "
        "Keep the already-correct facts, combine wording to make room, and remove only true "
        "repetition or filler. Do not invent facts, summarize away list items, or create scene-by-"
        "scene headings. When a listed omission contains an exact number or money amount, keep its "
        "exact value; do not replace it only with a rounded approximation. Every value in "
        "exact_values_to_restore must be explicitly present with the same numeric value (commas "
        "or fully spelled-out number words are allowed). "
        f"Use at least {minimum_words} words, aim for {target_words}, and never exceed "
        f"{maximum_words}.{retry_instruction} Return only the requested structured output.\n\n"
        f"{json.dumps({'source_segments': [{'index': index, 'chinese': segment.text} for index, segment in enumerate(transcript.segments)], 'current_english_voiceover': narration, 'missing_details_to_restore': missing_details, 'exact_values_to_restore': exact_values_to_restore}, ensure_ascii=False)}"
    )


def _long_narration_refinement_prompt(
    narration: str,
    transcript: Transcript,
    narration_transcript: Transcript,
    *,
    target_words: int,
    max_words: int,
) -> str:
    windows = [
        {
            "index": index,
            "start": segment.start,
            "end": segment.end,
            "max_words": _target_word_count(segment),
            "chinese": segment.text,
        }
        for index, segment in enumerate(narration_transcript.segments)
    ]
    ideal_words = math.floor(target_words * 0.92)
    return (
        f"This voiceover has {_word_count(narration)} words and is too long. Rewrite it as relaxed, "
        f"natural spoken target-language narration at about {ideal_words} words, with a hard maximum of "
        f"{max_words} words. Preserve every distinct fact, number, reason, and personal detail. Remove "
        "only repetition and compress syntax without making it choppy or deleting source claims. "
        "Preserve any letters or labels "
        "being explained on screen, and keep each idea near its matching visual window. Group related "
        "ideas into connected thought groups; use periods only at genuine topic boundaries, not at "
        "the end of every visual window. Count the words before responding. Return only the requested "
        "structured output.\n\n"
        f"{json.dumps({'full_chinese_transcript': transcript.text, 'visual_windows': windows, 'current_voiceover': narration}, ensure_ascii=False)}"
    )


def _strict_narration_compression_prompt(
    narration: str,
    *,
    target_words: int,
    max_words: int,
) -> str:
    compact_target = min(
        max_words - 1,
        math.floor(target_words * ((_MAX_TIMING_BUDGET_RATIO + 1.0) / 2.0)),
    )
    return (
        "This is a final timing-compression pass, not a new translation. Rewrite only the current "
        "target-language voiceover below. Preserve every factual claim, number, relationship, first-person "
        "point of view, and the original story order. Keep it warm, conversational, and natural in "
        "the requested language. Remove redundant transitions, repeated modifiers, and expendable filler; "
        "combine closely related clauses instead of making the delivery rushed or choppy. Do not add "
        "facts or explanations. "
        f"The current draft has {_word_count(narration)} words. Aim for {compact_target} words and "
        f"never exceed {max_words} words. The word limit is mandatory: count the words before "
        "responding. Return only the requested structured output.\n\n"
        f"{json.dumps({'current_voiceover': narration}, ensure_ascii=False)}"
    )


def _narration_alignment_prompt(
    narration: str,
    transcript: Transcript,
    *,
    retry: bool,
) -> str:
    windows = [
        {
            "index": index,
            "start": segment.start,
            "end": segment.end,
            "max_words": _target_word_count(segment),
            "chinese_context": segment.text,
        }
        for index, segment in enumerate(transcript.segments)
    ]
    retry_instruction = ""
    if retry:
        retry_instruction = (
            " The previous alignment changed, omitted, duplicated, or reordered words. Correct that "
            "mistake in this attempt."
        )
    return (
        "Do not translate or rewrite anything. Divide the exact target-language narration below among the "
        "timestamped windows according to the matching Chinese meaning. Every narration token must "
        "appear exactly once and in its original order. Do not add, remove, repeat, replace, or "
        "reorder any word. Semantic matching is more important than distributing words evenly; put "
        "each idea in the window whose Chinese context expresses that idea. Respect max_words where "
        "possible. Return every index exactly once. Set the full text field to the unchanged "
        f"narration.{retry_instruction}\n\n"
        f"{json.dumps({'narration': narration, 'windows': windows}, ensure_ascii=False)}"
    )


def _scene_timing_refinement_prompt(
    transcript: Transcript,
    narration_transcript: Transcript,
    translated_segments: list[Segment],
    *,
    scene_timing: dict[str, Any],
    retry: bool,
) -> str:
    current_by_index = {
        index: segment.text for index, segment in enumerate(translated_segments)
    }
    windows = [
        {
            "index": index,
            "start": segment.start,
            "end": segment.end,
            "duration_seconds": round(max(0.0, segment.end - segment.start), 3),
            "max_words": _segment_word_limit(segment),
            "chinese": segment.text,
            "current_english": current_by_index.get(index, ""),
        }
        for index, segment in enumerate(narration_transcript.segments)
    ]
    retry_instruction = ""
    if retry:
        retry_instruction = (
            " The previous rewrite still exceeded one or more max_words limits. Make this attempt "
            "shorter in those windows and count every word before responding."
        )
    return (
        "Rewrite the aligned target-language voiceover so what is spoken matches each visual "
        "window and its subtitle. Every max_words value is a hard limit. Preserve every distinct "
        "fact, number, reason, first-person detail, and their order, while removing only repetition "
        "and expendable filler. Before deleting a source detail, move compact wording to an "
        "immediately adjacent window when that keeps the meaning aligned. Keep every index exactly "
        "once and give every index nonempty text. Make adjacent windows flow as one warm, natural "
        "conversation: use commas or continuing clauses where appropriate instead of forcing a "
        "stiff sentence ending at every boundary. The full text field must be all segment texts "
        f"joined in order. Return only the requested structured JSON.{retry_instruction}\n\n"
        f"{json.dumps({'full_chinese_transcript': transcript.text, 'overages': scene_timing['over_budget_segments'], 'windows': windows}, ensure_ascii=False)}"
    )


def _strict_scene_compression_prompt(
    narration_transcript: Transcript,
    translated_segments: list[Segment],
    *,
    overage_indexes: list[int],
    retry: bool,
) -> str:
    windows = []
    for local_index, original_index in enumerate(overage_indexes):
        source = narration_transcript.segments[original_index]
        windows.append(
            {
                "index": local_index,
                "source_window_index": original_index,
                "duration_seconds": round(max(0.0, source.end - source.start), 3),
                "max_words": _segment_word_limit(source),
                "chinese": source.text,
                "current_english": translated_segments[original_index].text,
            }
        )
    retry_instruction = ""
    if retry:
        retry_instruction = (
            " The previous attempt was not short enough. Use simpler clauses and remove every "
            "nonessential transition or modifier."
        )
    return (
        "Compress only the listed overfull target-language voiceover windows. Keep each window's factual "
        "meaning, numbers, first-person perspective, and conversational tone, but remove "
        "filler, repeated context, and unnecessary modifiers. Each max_words value is an absolute "
        "limit. Do not move information between windows and do not add facts. Keep every local index "
        "exactly once with nonempty text. The full text field must be the returned compact segments "
        f"joined in local-index order. Count every word before responding.{retry_instruction}\n\n"
        f"{json.dumps({'windows': windows}, ensure_ascii=False)}"
    )


def _single_scene_compression_prompt(
    source: Segment,
    current_english: str,
    *,
    retry: bool,
) -> str:
    max_words = max(2, _segment_word_limit(source) - 1)
    retry_instruction = ""
    if retry:
        retry_instruction = (
            " Your previous answer was still too long. Remove more filler and use the shortest "
            "natural wording that preserves the facts."
        )
    return (
        "Shorten this one target-language voiceover line for its exact visual scene. Preserve its "
        "essential meaning, every number, and first-person point of view. Do not add information. "
        "Keep it warm and conversational, not telegraphic. "
        f"The answer must contain no more than {max_words} words; count them before responding."
        f"{retry_instruction} Return only the requested structured output.\n\n"
        f"{json.dumps({'duration_seconds': round(max(0.0, source.end - source.start), 3), 'max_words': max_words, 'chinese': source.text, 'current_english': current_english}, ensure_ascii=False)}"
    )


def _spoken_target_name(target_language: str) -> str:
    if normalize_target_language(target_language) in {"en", "en-us"}:
        return "American English"
    return language_name(target_language)


def _spoken_translation_instructions(target_language: str) -> str:
    target_name = _spoken_target_name(target_language)
    regional_style = (
        "Use US spelling, vocabulary, and phrasing; avoid British English wording. "
        if normalize_target_language(target_language) in {"en", "en-us"}
        else "Use natural vocabulary, grammar, punctuation, and idioms for that language. "
    )
    return (
        "You are an experienced dialogue adapter for short-form video, not a literal translator. "
        f"Translate Chinese into natural {target_name} that sounds comfortably spoken by a real "
        f"person. {regional_style}Preserve "
        "the facts, intent, personality, emotion, names, numbers, and relationships. Rewrite Chinese "
        "sentence structure into idiomatic target-language speech, and use simple "
        "punctuation to guide pauses and emphasis. Group related ideas into connected thought groups: "
        "prefer commas, semicolons, or em dashes within a continuing idea, and use periods only at "
        "genuine topic boundaries. Avoid repeated short declarations that force a stiff falling "
        "cadence at the end of every phrase. Remove redundant wording only when the meaning stays "
        "intact. Never add facts, explanations, stage directions, emotion labels, or SSML. "
        "Never infer or change a currency: if the Chinese source omits the currency unit, do not add "
        "a dollar sign or words such as dollars, euros, pounds, or yuan. "
        "Do not imitate an accent with misspellings or broken grammar; accent belongs to the voice "
        "performance. Prefer a relaxed, warm, conversational delivery over formal or promotional "
        "language. Translate only the Chinese words assigned to each segment; never repeat meaning "
        "from a neighboring segment."
    )


def _target_word_count(segment: Segment) -> int:
    duration = max(0.0, segment.end - segment.start)
    return max(2, math.ceil(duration * _NATURAL_SPEECH_WORDS_PER_SECOND))


def _segment_word_limit(segment: Segment) -> int:
    duration = max(0.0, segment.end - segment.start)
    return max(2, math.floor(duration * _NATURAL_SPEECH_WORDS_PER_SECOND))


def _coalesce_transcript_segments(transcript: Transcript) -> Transcript:
    if len(transcript.segments) <= _TRANSLATION_BATCH_SIZE:
        return transcript

    merged: list[Segment] = []
    pending: list[Segment] = []
    for source in transcript.segments:
        if pending:
            proposed_duration = source.end - pending[0].start
            if proposed_duration > _MAX_NARRATION_SEGMENT_SECONDS:
                merged.append(_merge_segments(pending))
                pending = []
        pending.append(source)
        duration = pending[-1].end - pending[0].start
        if duration >= _MIN_NARRATION_SEGMENT_SECONDS:
            merged.append(_merge_segments(pending))
            pending = []
    if pending:
        if merged and pending[-1].end - pending[0].start < 2.0:
            previous = merged.pop()
            merged.append(_merge_segments([previous, *pending]))
        else:
            merged.append(_merge_segments(pending))

    return Transcript(
        language=transcript.language,
        text=transcript.text,
        segments=merged,
        provider_metadata=transcript.provider_metadata,
    )


def _merge_segments(segments: list[Segment]) -> Segment:
    return Segment(
        start=segments[0].start,
        end=segments[-1].end,
        text=" ".join(segment.text.strip() for segment in segments if segment.text.strip()),
        speaker=segments[0].speaker,
    )


def _partition_transcript_for_expansion(
    transcript: Transcript,
    *,
    count: int,
) -> list[Transcript]:
    if not transcript.segments:
        return [transcript] if transcript.text.strip() else []
    count = max(1, min(int(count), len(transcript.segments)))
    start = float(transcript.segments[0].start)
    end = float(transcript.segments[-1].end)
    total_duration = max(0.001, end - start)
    target_duration = total_duration / count
    groups: list[list[Segment]] = []
    pending: list[Segment] = []
    for segment in transcript.segments:
        pending.append(segment)
        groups_left = count - len(groups) - 1
        segments_left = len(transcript.segments) - sum(len(group) for group in groups) - len(pending)
        duration = pending[-1].end - pending[0].start
        if groups_left > 0 and segments_left >= groups_left and duration >= target_duration:
            groups.append(pending)
            pending = []
    if pending:
        groups.append(pending)
    return [
        Transcript(
            language=transcript.language,
            text=" ".join(
                segment.text.strip() for segment in group if segment.text.strip()
            ),
            segments=group,
            provider_metadata=transcript.provider_metadata,
        )
        for group in groups
        if group
    ]


def _allocate_narration_by_capacity(
    narration: str,
    transcript: Transcript,
) -> list[Segment]:
    """Create a temporary complete layout when the model cannot preserve exact words."""
    compact_script = not any(character.isspace() for character in narration) and any(
        "\u3040" <= character <= "\u30ff" or "\u3400" <= character <= "\u9fff"
        for character in narration
    )
    words = list(narration) if compact_script else narration.split()
    joiner = "" if compact_script else " "
    if not words or not transcript.segments:
        return []
    capacities = [_target_word_count(segment) for segment in transcript.segments]
    remaining_words = len(words)
    remaining_capacity = sum(capacities)
    offset = 0
    allocated: list[Segment] = []
    for index, (source, capacity) in enumerate(
        zip(transcript.segments, capacities, strict=False)
    ):
        segments_left = len(transcript.segments) - index
        if segments_left == 1:
            count = remaining_words
        else:
            proportional = round(remaining_words * capacity / max(1, remaining_capacity))
            count = max(1, min(proportional, remaining_words - (segments_left - 1)))
        allocated.append(
            Segment(
                start=source.start,
                end=source.end,
                text=joiner.join(words[offset : offset + count]),
                speaker=source.speaker,
            )
        )
        offset += count
        remaining_words -= count
        remaining_capacity -= capacity
    return allocated


def _translation_refinement_prompt(
    transcript: Transcript,
    translated_segments: list[Segment],
    *,
    timing: dict[str, Any],
) -> str:
    current_by_index = {
        index: segment.text for index, segment in enumerate(translated_segments)
    }
    segments = [
        {
            "index": index,
            "duration_seconds": round(max(0.0, source.end - source.start), 3),
            "max_words": _target_word_count(source),
            "chinese": source.text,
            "current_english": current_by_index.get(index, ""),
        }
        for index, source in enumerate(transcript.segments)
    ]
    return (
        "The draft is natural but too long for the speaker's on-screen timing. Rewrite it more "
        "compactly while preserving the essential facts, personality, and conversational tone. "
        f"It currently has {timing['actual_words']} words; the hard maximum is "
        f"{timing['target_words']} words. No segment may exceed its max_words value. Prefer direct "
        "phrasing and contractions; remove repetition and nonessential filler. Do not make the "
        "target-language speech choppy or telegraphic. Keep every index exactly once, and set the full text field "
        "to the segments joined in order. Count all words before responding. Return only the "
        "requested structured JSON.\n\n"
        f"{json.dumps({'segments': segments}, ensure_ascii=False)}"
    )


def _translation_timing_metrics(
    transcript: Transcript,
    translated_segments: list[Segment],
) -> dict[str, Any]:
    target_words = sum(_target_word_count(segment) for segment in transcript.segments)
    actual_words = sum(_word_count(segment.text) for segment in translated_segments)
    ratio = actual_words / target_words if target_words else 0.0
    expected_segments = len(transcript.segments)
    over_budget_segments = []
    for index, (source, translated) in enumerate(
        zip(transcript.segments, translated_segments, strict=False)
    ):
        actual_segment_words = _word_count(translated.text)
        max_segment_words = _segment_word_limit(source)
        if actual_segment_words > max_segment_words:
            over_budget_segments.append(
                {
                    "index": index,
                    "actual_words": actual_segment_words,
                    "max_words": max_segment_words,
                    "over_by": actual_segment_words - max_segment_words,
                }
            )
    return {
        "actual_words": actual_words,
        "target_words": target_words,
        "ratio": round(ratio, 3),
        "translated_segments": len(translated_segments),
        "expected_segments": expected_segments,
        "over_budget_segments": over_budget_segments,
        "over_budget": ratio > _MAX_TIMING_BUDGET_RATIO or bool(over_budget_segments),
    }


def _total_segment_overage(timing: dict[str, Any]) -> int:
    return sum(int(item["over_by"]) for item in timing.get("over_budget_segments", []))


def _word_count(text: str) -> int:
    return speech_unit_count(text)


def _is_better_timed_translation(
    transcript: Transcript,
    *,
    current_timing: dict[str, Any],
    refined_timing: dict[str, Any],
) -> bool:
    return (
        refined_timing["translated_segments"] == len(transcript.segments)
        and refined_timing["actual_words"] > 0
        and refined_timing["actual_words"] < current_timing["actual_words"]
    )


def _translation_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "name": "spoken_translation",
        "description": "A natural spoken translation aligned to the source video segments.",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "segments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "text": {"type": "string"},
                        },
                        "required": ["index", "text"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["text", "segments"],
            "additionalProperties": False,
        },
    }


def _narration_response_format(target_language: str) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "name": "natural_narration",
        "description": f"A compact, natural spoken {_spoken_target_name(target_language)} narration.",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    }


def _coverage_audit_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "name": "source_content_coverage_audit",
        "description": "Distinct source meanings missing or mistranslated in the narration.",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "missing_details": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source_indexes": {
                                "type": "array",
                                "items": {"type": "integer"},
                            },
                            "missing_meaning": {"type": "string"},
                        },
                        "required": ["source_indexes", "missing_meaning"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["missing_details"],
            "additionalProperties": False,
        },
    }


def _parse_coverage_audit_output(
    output: str,
    *,
    segment_count: int,
) -> list[dict[str, Any]]:
    try:
        payload = json.loads(_strip_code_fence(output.strip()))
    except json.JSONDecodeError as exc:
        raise ProviderError(f"OpenAI content coverage audit returned invalid JSON: {exc}") from exc
    missing: list[dict[str, Any]] = []
    for item in payload.get("missing_details", []):
        if not isinstance(item, dict):
            continue
        indexes = sorted(
            {
                int(index)
                for index in item.get("source_indexes", [])
                if isinstance(index, int) and 0 <= index < segment_count
            }
        )
        meaning = str(item.get("missing_meaning") or "").strip()
        if indexes and meaning:
            missing.append(
                {"source_indexes": indexes, "missing_meaning": meaning}
            )
    return missing


def _protected_source_tokens(transcript: Transcript) -> list[str]:
    return _protected_tokens_from_text(transcript.text)


def _protected_tokens_from_text(text: str) -> list[str]:
    tokens: list[str] = []
    for match in re.finditer(
        r"(?<![A-Za-z0-9])(?P<token>[A-Za-z]+|\d+(?:\.\d+)?)(?P<unit>[百千万亿]?)(?![A-Za-z0-9])",
        text,
    ):
        token = match.group("token")
        unit = match.group("unit")
        if token.isalpha():
            tokens.append(token.upper())
            continue
        prefix = text[max(0, match.start() - 4) : match.start()]
        suffix = text[match.end() : match.end() + 2]
        if (
            len(token) == 2
            and token.isdigit()
            and suffix.startswith("年")
            and (prefix.endswith("我是") or "出生" in prefix)
        ):
            short_year = int(token)
            tokens.append(str(1900 + short_year if short_year >= 50 else 2000 + short_year))
            continue
        tokens.append(_expand_chinese_number_unit(token, unit))
    return list(dict.fromkeys(tokens))


def _expand_chinese_number_unit(token: str, unit: str) -> str:
    multipliers = {"": 1, "百": 100, "千": 1_000, "万": 10_000, "亿": 100_000_000}
    multiplier = multipliers.get(unit, 1)
    value = float(token) * multiplier
    if value.is_integer():
        return str(int(value))
    return (f"{value:.8f}").rstrip("0").rstrip(".")


def _add_missing_protected_tokens(
    missing: list[dict[str, Any]],
    *,
    source_transcript: Transcript,
    narration: str,
    protected_tokens: list[str],
) -> list[dict[str, Any]]:
    combined = list(missing)
    narration_tokens = {
        token.upper() if token.isalpha() else token
        for token in re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", narration)
    }
    existing = {
        (tuple(item.get("source_indexes", [])), str(item.get("missing_meaning") or ""))
        for item in combined
    }
    for token in protected_tokens:
        indexes = [
            index
            for index, segment in enumerate(source_transcript.segments)
            if token in _protected_tokens_from_text(segment.text)
        ]
        if not indexes:
            continue
        if _protected_token_is_present(
            token,
            narration=narration,
            narration_tokens=narration_tokens,
        ) or _approximate_source_number_is_covered(
            token,
            source_transcript=source_transcript,
            source_indexes=indexes,
            narration=narration,
        ):
            continue
        detail = (
            f"The source token {token} and its correct meaning are missing from the narration."
        )
        key = (tuple(indexes), detail)
        if key not in existing:
            combined.append(
                {"source_indexes": indexes, "missing_meaning": detail}
            )
            existing.add(key)
    return combined


def _protected_token_is_present(
    token: str,
    *,
    narration: str,
    narration_tokens: set[str],
) -> bool:
    """Match protected facts across harmless spoken/printed number formatting."""

    if not re.fullmatch(r"\d+(?:\.\d+)?", token):
        return token in narration_tokens

    canonical = _canonical_number(token)
    numeric_literals = _numeric_literals(narration)
    if canonical in numeric_literals:
        return True
    if canonical.isdigit():
        year = int(canonical)
        if 1950 <= year <= 2049 and str(year % 100) in numeric_literals:
            return True

    normalized_words = " ".join(
        re.sub(r"[^a-z\s]", " ", narration.lower().replace("-", " ")).split()
    )
    padded = f" {normalized_words} "
    return any(f" {variant} " in padded for variant in _spoken_number_variants(token))


def _approximate_source_number_is_covered(
    token: str,
    *,
    source_transcript: Transcript,
    source_indexes: list[int],
    narration: str,
) -> bool:
    """Accept an exact nearby value for a source's explicitly rounded comparison."""

    if not re.fullmatch(r"\d+(?:\.\d+)?", token):
        return False
    approximate_markers = ("差不多", "大概", "约", "左右", "将近", "接近", "快")
    if not any(
        any(marker in source_transcript.segments[index].text for marker in approximate_markers)
        for index in source_indexes
        if 0 <= index < len(source_transcript.segments)
    ):
        return False
    target = float(token)
    tolerance = max(1.0, abs(target) * 0.01)
    return any(
        abs(float(value) - target) <= tolerance
        for value in _numeric_literals(narration)
    )


def _numeric_literals(text: str) -> set[str]:
    return {
        _canonical_number(match.group(0))
        for match in re.finditer(
            r"(?<![A-Za-z0-9])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9])",
            text,
        )
    }


def _canonical_number(value: str) -> str:
    clean = value.replace(",", "")
    if "." not in clean:
        return str(int(clean))
    whole, fraction = clean.split(".", 1)
    fraction = fraction.rstrip("0")
    return str(int(whole)) if not fraction else f"{int(whole)}.{fraction}"


def _spoken_number_variants(token: str) -> set[str]:
    canonical = _canonical_number(token)
    if "." not in canonical:
        value = int(canonical)
        variants = {_integer_to_english(value)} if 0 <= value < 1_000_000 else set()
        if 1000 <= value < 10_000 and value % 100 == 0:
            variants.add(f"{_integer_to_english(value // 100)} hundred")
        return {variant for variant in variants if variant}

    whole_text, fraction = canonical.split(".", 1)
    whole = int(whole_text)
    if not 0 <= whole < 1_000_000:
        return set()
    fraction_words = " ".join(_integer_to_english(int(digit)) for digit in fraction)
    variants = {f"{_integer_to_english(whole)} point {fraction_words}"}
    if fraction == "5":
        variants.add(f"{_integer_to_english(whole)} and a half")
    return variants


def _integer_to_english(value: int) -> str:
    small = (
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    )
    tens = (
        "",
        "",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
    )
    if value < 20:
        return small[value]
    if value < 100:
        quotient, remainder = divmod(value, 10)
        return tens[quotient] if not remainder else f"{tens[quotient]} {small[remainder]}"
    if value < 1000:
        quotient, remainder = divmod(value, 100)
        prefix = f"{small[quotient]} hundred"
        return prefix if not remainder else f"{prefix} {_integer_to_english(remainder)}"
    if value < 1_000_000:
        quotient, remainder = divmod(value, 1000)
        prefix = f"{_integer_to_english(quotient)} thousand"
        return prefix if not remainder else f"{prefix} {_integer_to_english(remainder)}"
    return ""


def _parse_narration_output(output: str) -> str:
    clean = _strip_code_fence(output.strip())
    try:
        payload = json.loads(clean)
    except json.JSONDecodeError:
        return clean
    return str(payload.get("text") or "").strip()


def _same_word_sequence(first: str, second: str) -> bool:
    return _word_tokens(first) == _word_tokens(second)


def _word_tokens(text: str) -> list[str]:
    # Character normalization supports both space-delimited languages and
    # scripts such as Japanese where words are not normally separated.
    return [character.casefold() for character in text if character.isalnum()]


def _parse_translation_output(
    output: str,
    *,
    transcript: Transcript,
    wants_segment_json: bool,
) -> tuple[str, list[Segment]]:
    translated_text, translated_segments, _ = _parse_translation_output_details(
        output,
        transcript=transcript,
        wants_segment_json=wants_segment_json,
    )
    return translated_text, translated_segments


def _parse_translation_output_details(
    output: str,
    *,
    transcript: Transcript,
    wants_segment_json: bool,
) -> tuple[str, list[Segment], set[int]]:
    clean = output.strip()
    if not wants_segment_json:
        return clean, [], set()

    try:
        payload = json.loads(_strip_code_fence(clean))
    except json.JSONDecodeError:
        return clean, [], set()

    translated_text = str(payload.get("text") or "").strip()
    translated_segments: list[Segment] = []
    translated_indexes: set[int] = set()
    segment_by_index = {index: segment for index, segment in enumerate(transcript.segments)}

    for item in payload.get("segments", []):
        try:
            index = int(item["index"])
            source = segment_by_index[index]
        except (KeyError, TypeError, ValueError):
            continue
        segment_text = str(item.get("text") or "").strip()
        if not segment_text or index in translated_indexes:
            continue
        translated_indexes.add(index)
        translated_segments.append(
            Segment(
                start=source.start,
                end=source.end,
                text=segment_text,
                speaker=source.speaker,
            )
        )

    if not translated_text:
        translated_text = " ".join(segment.text for segment in translated_segments).strip() or clean
    return translated_text, translated_segments, translated_indexes


def _strip_code_fence(text: str) -> str:
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _raise_for_provider(response: httpx.Response, label: str) -> None:
    if response.is_success:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    raise ProviderError(f"{label} failed with HTTP {response.status_code}: {detail}")
