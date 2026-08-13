from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from video_localizer.errors import ProviderError
from video_localizer.face_scenes import FaceScene
from video_localizer.models import (
    ConsentMetadata,
    Profile,
    ProviderResult,
    Segment,
    Translation,
)
from video_localizer.providers.elevenlabs import (
    ElevenLabsSubtitleGenerator,
    ElevenLabsVoiceGenerator,
)
from video_localizer.providers.heygen import HeyGenFaceRenderer
from video_localizer.providers.openai import (
    OpenAITranslator,
    OpenAITranscriber,
    _allocate_narration_by_capacity,
    _coalesce_transcript_segments,
)
from video_localizer.providers.piapi import PiAPIFaceSwapRenderer, _chunk_specs
from video_localizer.providers.speechmatics import SpeechmaticsSubtitleGenerator
from video_localizer.providers.sync_labs import SyncLabsLipSyncer
from video_localizer.providers.wavespeed import WaveSpeedFaceSwapRenderer
from video_localizer.providers.wavespeed_sync3 import WaveSpeedSync3LipSyncer


@respx.mock
async def test_openai_translator_repairs_one_measured_voice_timing_overflow() -> None:
    route = respx.post("https://api.openai.test/responses").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "resp-timing-repair",
                "output_text": json.dumps({"text": "Nurses still receive the full benefit."}),
                "usage": {"input_tokens": 80, "output_tokens": 10},
            },
        )
    )
    translation = Translation(
        source_language="zh",
        target_language="en",
        text=(
            "Before this point. Nurses in Germany still receive the complete important "
            "benefit that was described here in detail. After this point."
        ),
        segments=[
            Segment(start=0, end=4, text="Before this point."),
            Segment(
                start=4,
                end=14,
                text=(
                    "Nurses in Germany still receive the complete important benefit that was "
                    "described here in detail."
                ),
            ),
            Segment(start=14, end=18, text="After this point."),
        ],
        provider_metadata={"humanization_refined": False},
    )

    repaired = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).repair_timing_segment(
        translation,
        segment_index=1,
        maximum_words=8,
        repair_attempt=1,
        required_tempo=1.337,
        maximum_tempo=1.12,
    )

    assert route.call_count == 1
    assert repaired.segments[0].text == translation.segments[0].text
    assert repaired.segments[1].text == "Nurses still receive the full benefit."
    assert repaired.segments[2].text == translation.segments[2].text
    assert repaired.provider_metadata["humanization_refined"] is True
    repair = repaired.provider_metadata["measured_voice_timing_repairs"][0]
    assert repair["segment_index"] == 1
    assert repair["repaired_words"] == 6


@respx.mock
async def test_openai_timing_repair_accepts_shortest_improvement_for_remeasurement() -> None:
    candidate = "Nurses still receive this complete benefit after every shift."
    route = respx.post("https://api.openai.test/responses").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "resp-shorter-repair",
                "output_text": json.dumps({"text": candidate}),
            },
        )
    )
    translation = Translation(
        source_language="zh",
        target_language="en",
        text="Nurses still receive the complete important benefit after every difficult shift described here.",
        segments=[
            Segment(
                start=0,
                end=5,
                text=(
                    "Nurses still receive the complete important benefit after every difficult "
                    "shift described here."
                ),
            )
        ],
    )

    repaired = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).repair_timing_segment(
        translation,
        segment_index=0,
        maximum_words=8,
        repair_attempt=1,
        required_tempo=1.3,
        maximum_tempo=1.12,
    )

    assert route.call_count == 3
    assert repaired.segments[0].text == candidate
    repair = repaired.provider_metadata["measured_voice_timing_repairs"][0]
    assert repair["accepted_above_estimated_limit"] is True


@pytest.fixture
def profile() -> Profile:
    return Profile(
        provider="elevenlabs",
        provider_asset_id="asset-123",
        sample_path=None,
        consent=ConsentMetadata(
            owner_id="person-001",
            owner_name="Test Owner",
            consent_timestamp="2026-07-08T00:00:00Z",
            allowed_languages=["en"],
            allowed_usage=["localization", "voice_clone", "face_render", "lip_sync"],
            source_sample_path=None,
            provider_asset_id="asset-123",
            expires_at=None,
        ),
    )


@respx.mock
async def test_openai_transcriber_parses_verbose_json(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    respx.post("https://api.openai.test/audio/transcriptions").mock(
        return_value=httpx.Response(
            200,
            json={
                "language": "zh",
                "text": "你好",
                "segments": [
                    {
                        "start": 0,
                        "end": 1.2,
                        "text": "你好",
                        "avg_logprob": -1.2,
                        "compression_ratio": 1.8,
                        "no_speech_prob": 0.1,
                    }
                ],
            },
        )
    )

    result = await OpenAITranscriber(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-transcribe",
        response_format="verbose_json",
    ).transcribe(audio)

    assert result.text == "你好"
    assert result.segments[0].end == 1.2
    assert result.segments[0].avg_logprob == -1.2
    assert result.segments[0].compression_ratio == 1.8
    assert result.segments[0].no_speech_prob == 0.1


@respx.mock
async def test_openai_transcriber_falls_back_to_json_when_verbose_json_is_rejected(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    route = respx.post("https://api.openai.test/audio/transcriptions").mock(
        side_effect=[
            httpx.Response(
                400,
                json={
                    "error": {
                        "message": "response_format 'verbose_json' is not compatible",
                        "param": "response_format",
                    }
                },
            ),
            httpx.Response(200, json={"text": "你好"}),
        ]
    )

    result = await OpenAITranscriber(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-transcribe",
        response_format="verbose_json",
    ).transcribe(audio)

    assert route.call_count == 2
    assert result.text == "你好"
    assert result.provider_metadata["response_format"] == "json"


@respx.mock
async def test_openai_translator_uses_responses_api() -> None:
    route = respx.post("https://api.openai.test/responses").mock(
        return_value=httpx.Response(200, json={"id": "resp-1", "output_text": "Hello"})
    )

    from video_localizer.models import Transcript

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).translate(Transcript(language="zh", text="你好"), "en")

    assert result.text == "Hello"
    assert result.provider_metadata["response_id"] == "resp-1"
    assert b"natural American English" in route.calls[0].request.content
    assert b"avoid British English wording" in route.calls[0].request.content
    assert b"not a literal translator" in route.calls[0].request.content
    assert b"Do not imitate an accent" in route.calls[0].request.content
    assert b"Never infer or change a currency" in route.calls[0].request.content
    assert b"connected thought groups" in route.calls[0].request.content
    assert b"periods only at genuine topic boundaries" in route.calls[0].request.content
    assert (
        result.provider_metadata["translation_style"]
        == "full-detail-continuous-american-v9"
    )


@respx.mock
async def test_openai_translator_requests_selected_language() -> None:
    route = respx.post("https://api.openai.test/responses").mock(
        return_value=httpx.Response(200, json={"id": "resp-es", "output_text": "Hola"})
    )

    from video_localizer.models import Transcript

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).translate(Transcript(language="zh", text="你好"), "es")

    assert result.text == "Hola"
    assert result.target_language == "es"
    assert result.provider_metadata["translation_style"] == "full-detail-continuous-es-v1"
    assert b"natural Spanish" in route.calls[0].request.content
    assert b"avoid British English wording" not in route.calls[0].request.content


@respx.mock
async def test_openai_translator_retries_read_timeout() -> None:
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            httpx.ReadTimeout("timed out"),
            httpx.Response(200, json={"id": "resp-retry", "output_text": "Hello after retry"}),
        ]
    )

    from video_localizer.models import Transcript

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).translate(Transcript(language="zh", text="你好"), "en")

    assert route.call_count == 2
    assert result.text == "Hello after retry"


@respx.mock
async def test_openai_translator_preserves_segment_timings() -> None:
    route = respx.post("https://api.openai.test/responses").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "resp-2",
                "output_text": (
                    '{"text":"Hello. Welcome.",'
                    '"segments":[{"index":0,"text":"Hello."},{"index":1,"text":"Welcome."}]}'
                ),
            },
        )
    )

    from video_localizer.models import Segment, Transcript

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).translate(
        Transcript(
            language="zh",
            text="你好。欢迎。",
            segments=[
                Segment(start=0.0, end=1.0, text="你好。"),
                Segment(start=1.0, end=2.0, text="欢迎。"),
            ],
        ),
        "en",
    )

    assert result.text == "Hello. Welcome."
    assert [segment.text for segment in result.segments] == ["Hello.", "Welcome."]
    assert result.segments[1].start == 1.0
    request = json.loads(route.calls[0].request.content)
    assert request["text"]["format"]["type"] == "json_schema"
    assert request["text"]["format"]["strict"] is True
    assert '"max_words": 3' in request["input"][1]["content"]
    assert "hard maximum" in request["input"][1]["content"]


@respx.mock
async def test_openai_translator_refines_translation_that_exceeds_timing_budget() -> None:
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "id": "resp-long",
                    "output_text": (
                        '{"text":"This sentence is much too long for one second.",'
                        '"segments":[{"index":0,'
                        '"text":"This sentence is much too long for one second."}]}'
                    ),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-compact",
                    "output_text": (
                        '{"text":"Costs plenty.",'
                        '"segments":[{"index":0,"text":"Costs plenty."}]}'
                    ),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).translate(
        Transcript(
            language="zh",
            text="这个很贵。",
            segments=[Segment(start=0.0, end=1.0, text="这个很贵。")],
        ),
        "en",
    )

    assert route.call_count == 2
    assert result.text == "Costs plenty."
    assert result.provider_metadata["humanization_refined"] is True
    assert result.provider_metadata["response_ids"] == ["resp-long", "resp-compact"]
    assert result.provider_metadata["timing_word_budget"]["actual_words"] == 2


def test_openai_translator_groups_short_source_fragments_into_speech_windows() -> None:
    from video_localizer.models import Segment, Transcript

    transcript = Transcript(
        language="zh",
        text="完整上下文",
        segments=[
            Segment(start=float(index), end=float(index + 1), text=f"片段{index}")
            for index in range(10)
        ],
    )

    grouped = _coalesce_transcript_segments(transcript)

    assert len(grouped.segments) == 3
    assert [(segment.start, segment.end) for segment in grouped.segments] == [
        (0.0, 4.0),
        (4.0, 8.0),
        (8.0, 10.0),
    ]
    assert grouped.text == transcript.text


def test_openai_alignment_fallback_preserves_every_narration_word() -> None:
    from video_localizer.models import Segment, Transcript

    narration = "one two three four five six seven eight nine ten"
    transcript = Transcript(
        language="zh",
        text="context",
        segments=[
            Segment(start=0, end=2, text="first"),
            Segment(start=2, end=5, text="second"),
        ],
    )

    allocated = _allocate_narration_by_capacity(narration, transcript)

    assert " ".join(segment.text for segment in allocated) == narration
    assert [(segment.start, segment.end) for segment in allocated] == [(0.0, 2.0), (2.0, 5.0)]
    assert all(segment.text for segment in allocated)


@respx.mock
async def test_openai_translator_uses_verified_narration_for_long_transcripts() -> None:
    narration = "German nurses get generous benefits and still need more staff."
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "id": "resp-narration",
                    "output_text": json.dumps({"text": narration}),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-alignment",
                    "output_text": json.dumps(
                        {
                            "text": narration,
                            "segments": [
                                {"index": 0, "text": "German nurses get generous benefits"},
                                {"index": 1, "text": "and still need more staff."},
                            ],
                        }
                    ),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).translate(
        Transcript(
            language="zh",
            text="完整中文上下文",
            segments=[
                Segment(start=float(index), end=float(index + 1), text=f"片段{index}")
                for index in range(9)
            ],
        ),
        "en",
    )

    assert route.call_count == 2
    assert result.text == narration
    assert [segment.text for segment in result.segments] == [
        "German nurses get generous benefits",
        "and still need more staff.",
    ]
    assert result.provider_metadata["source_segment_count"] == 9
    assert result.provider_metadata["narration_segment_count"] == 2


@respx.mock
async def test_openai_long_narration_accepts_natural_timing_headroom() -> None:
    narration = (
        "German nurses receive strong benefits, flexible vacation, pay, and supportive "
        "teams, but hospitals still need qualified people caring for patients every day."
    )
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "id": "resp-narration",
                    "output_text": json.dumps({"text": narration}),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-alignment",
                    "output_text": json.dumps(
                        {
                            "text": narration,
                            "segments": [
                                {
                                    "index": 0,
                                    "text": (
                                        "German nurses receive strong benefits, flexible "
                                        "vacation, pay, and supportive"
                                    ),
                                },
                                {
                                    "index": 1,
                                    "text": (
                                        "teams, but hospitals still need qualified people "
                                        "caring for patients every day."
                                    ),
                                },
                            ],
                        }
                    ),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).translate(
        Transcript(
            language="zh",
            text="完整中文上下文",
            segments=[
                Segment(start=float(index), end=float(index + 1), text=f"片段{index}")
                for index in range(9)
            ],
        ),
        "en",
    )

    assert route.call_count == 2
    assert result.text == narration
    assert result.provider_metadata["timing_word_budget"]["actual_words"] == 22
    assert result.provider_metadata["timing_word_budget"]["target_words"] == 23
    assert result.provider_metadata["timing_word_budget"]["over_budget"] is False


@respx.mock
async def test_openai_expands_underlength_continuous_narration() -> None:
    expanded = (
        "Alex explains their full monthly pay, every allowance, the deductions, and what "
        "finally reaches their account before sharing their own background."
    )
    first = "Alex explains their full monthly pay, every allowance, the deductions,"
    second = "and what finally reaches their account before sharing their own background."
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "id": "resp-expanded",
                    "output_text": json.dumps({"text": expanded}),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-expanded-alignment",
                    "output_text": json.dumps(
                        {
                            "text": expanded,
                            "segments": [
                                {"index": 0, "text": first},
                                {"index": 1, "text": second},
                            ],
                        }
                    ),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript, Translation

    source = Transcript(
        language="zh",
        text="完整的中文工资说明和个人背景。",
        segments=[
            Segment(start=0.0, end=5.0, text="工资和津贴。"),
            Segment(start=5.0, end=10.0, text="扣税和个人背景。"),
        ],
    )
    original = Translation(
        source_language="zh",
        target_language="en",
        text="Alex explains their pay and background.",
        segments=[
            Segment(start=0.0, end=5.0, text="Alex explains their pay"),
            Segment(start=5.0, end=10.0, text="and background."),
        ],
        provider_metadata={"response_ids": [], "usages": []},
    )
    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).expand_continuous_narration(
        source_transcript=source,
        translation=original,
        minimum_words=18,
        target_words=20,
        maximum_words=24,
    )

    assert route.call_count == 2
    assert result.text == expanded
    assert [segment.text for segment in result.segments] == [first, second]
    assert result.provider_metadata["continuous_narration_repair"]["original_words"] == 6
    assert result.provider_metadata["continuous_narration_repair"]["repaired_words"] >= 18
    assert result.provider_metadata["timing_word_budget"]["ratio"] >= 0.69


@respx.mock
async def test_openai_underlength_repair_falls_back_to_thought_groups() -> None:
    parts = [
        f"part{index} one two three four five six seven eight nine ten"
        for index in range(1, 5)
    ]
    expanded = " ".join(parts)
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            *[
                httpx.Response(
                    200,
                    json={
                        "id": f"resp-short-{index}",
                        "output_text": json.dumps({"text": "still much too short"}),
                    },
                )
                for index in range(3)
            ],
            *[
                httpx.Response(
                    200,
                    json={
                        "id": f"resp-part-{index}",
                        "output_text": json.dumps({"text": part}),
                    },
                )
                for index, part in enumerate(parts, start=1)
            ],
            httpx.Response(
                200,
                json={
                    "id": "resp-thought-group-alignment",
                    "output_text": json.dumps(
                        {
                            "text": expanded,
                            "segments": [
                                {"index": index, "text": part}
                                for index, part in enumerate(parts)
                            ],
                        }
                    ),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript, Translation

    source = Transcript(
        language="zh",
        text="完整中文内容",
        segments=[
            Segment(start=index * 5.0, end=(index + 1) * 5.0, text=f"内容{index}")
            for index in range(4)
        ],
    )
    original = Translation(
        source_language="zh",
        target_language="en",
        text="This draft is too short.",
        segments=[Segment(start=0, end=20, text="This draft is too short.")],
    )
    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).expand_continuous_narration(
        source_transcript=source,
        translation=original,
        minimum_words=40,
        target_words=44,
        maximum_words=52,
    )

    assert route.call_count == 8
    assert result.text == expanded
    assert result.provider_metadata["continuous_narration_repair"]["mode"] == (
        "chronological_thought_groups"
    )
    assert result.provider_metadata["continuous_narration_repair"]["repaired_words"] == 44


@respx.mock
async def test_openai_underlength_repair_accepts_tiny_final_overage() -> None:
    expanded = " ".join(f"word{index}" for index in range(102))
    narration_response = {
        "id": "resp-soft-overage",
        "output_text": json.dumps({"text": expanded}),
    }
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            *[httpx.Response(200, json=narration_response) for _ in range(7)],
            httpx.Response(
                200,
                json={
                    "id": "resp-soft-overage-alignment",
                    "output_text": json.dumps(
                        {
                            "text": expanded,
                            "segments": [{"index": 0, "text": expanded}],
                        }
                    ),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript, Translation

    source = Transcript(
        language="zh",
        text="完整中文内容",
        segments=[Segment(start=0, end=40, text="完整中文内容")],
    )
    original = Translation(
        source_language="zh",
        target_language="en",
        text="This draft is too short.",
        segments=[Segment(start=0, end=40, text="This draft is too short.")],
    )

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).expand_continuous_narration(
        source_transcript=source,
        translation=original,
        minimum_words=86,
        target_words=93,
        maximum_words=100,
    )

    assert route.call_count == 8
    assert result.text == expanded
    repair = result.provider_metadata["continuous_narration_repair"]
    assert repair["repaired_words"] == 102
    assert repair["maximum_words"] == 100
    assert repair["soft_maximum_words"] == 103
    assert repair["accepted_above_estimated_limit"] is True


@respx.mock
async def test_openai_underlength_repair_accepts_tiny_final_underage() -> None:
    expanded = " ".join(f"word{index}" for index in range(98))
    narration_response = {
        "id": "resp-soft-underage",
        "output_text": json.dumps({"text": expanded}),
    }
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            *[httpx.Response(200, json=narration_response) for _ in range(7)],
            httpx.Response(
                200,
                json={
                    "id": "resp-soft-underage-alignment",
                    "output_text": json.dumps(
                        {
                            "text": expanded,
                            "segments": [{"index": 0, "text": expanded}],
                        }
                    ),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript, Translation

    source = Transcript(
        language="zh",
        text="完整中文内容",
        segments=[Segment(start=0, end=40, text="完整中文内容")],
    )
    original = Translation(
        source_language="zh",
        target_language="en",
        text="This draft is too short.",
        segments=[Segment(start=0, end=40, text="This draft is too short.")],
    )

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).expand_continuous_narration(
        source_transcript=source,
        translation=original,
        minimum_words=100,
        target_words=105,
        maximum_words=110,
    )

    assert route.call_count == 8
    repair = result.provider_metadata["continuous_narration_repair"]
    assert repair["repaired_words"] == 98
    assert repair["soft_minimum_words"] == 98
    assert repair["accepted_below_estimated_limit"] is True


@respx.mock
async def test_openai_repairs_missing_calendar_labels_before_generation() -> None:
    repaired = (
        "I graduated in 2015. On my calendar, X means a day off, "
        "U means paid annual leave, and N means a night shift."
    )
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "id": "resp-coverage-missing",
                    "output_text": json.dumps(
                        {
                            "missing_details": [
                                {
                                    "source_indexes": [1, 2, 3],
                                    "missing_meaning": (
                                        "The calendar definitions for X, U, and N are missing."
                                    ),
                                }
                            ]
                        }
                    ),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-coverage-repair",
                    "output_text": json.dumps({"text": repaired}),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-coverage-alignment",
                    "output_text": json.dumps(
                        {
                            "text": repaired,
                            "segments": [
                                {"index": 0, "text": "I graduated in 2015."},
                                {
                                    "index": 1,
                                    "text": "On my calendar, X means a day off,",
                                },
                                {"index": 2, "text": "U means paid annual leave,"},
                                {
                                    "index": 3,
                                    "text": "and N means a night shift.",
                                },
                            ],
                        }
                    ),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-coverage-pass",
                    "output_text": json.dumps({"missing_details": []}),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript, Translation

    source = Transcript(
        language="zh",
        text="2015å¹´æ¯•ä¸šï¼ŒXæ˜¯ä¼‘æ¯ï¼ŒUæ˜¯å¸¦è–ªå¹´å‡ï¼ŒNæ˜¯å¤œç­ã€‚",
        segments=[
            Segment(start=0.0, end=3.0, text="2015å¹´æ¯•ä¸š"),
            Segment(start=3.0, end=6.0, text="Xæ˜¯ä¼‘æ¯"),
            Segment(start=6.0, end=9.0, text="Uæ˜¯å¸¦è–ªå¹´å‡"),
            Segment(start=9.0, end=12.0, text="Næ˜¯å¤œç­"),
        ],
    )
    original = Translation(
        source_language="zh",
        target_language="en",
        text="I graduated in 2015 and only worked a few days this month.",
        segments=[
            Segment(
                start=0.0,
                end=12.0,
                text="I graduated in 2015 and only worked a few days this month.",
            )
        ],
        provider_metadata={"response_ids": [], "usages": []},
    )
    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).ensure_continuous_narration_coverage(
        source_transcript=source,
        translation=original,
        minimum_words=18,
        target_words=23,
        maximum_words=30,
    )

    assert route.call_count == 4
    assert result.text == repaired
    assert "X means a day off" in result.text
    assert "U means paid annual leave" in result.text
    assert "N means a night shift" in result.text
    coverage = result.provider_metadata["continuous_content_coverage"]
    assert coverage["passed"] is True
    assert coverage["repair_attempts"] == 1
    assert coverage["protected_tokens"] == ["2015", "X", "U", "N"]


def test_protected_numbers_accept_equivalent_spoken_and_comma_forms() -> None:
    from video_localizer.models import Segment, Transcript
    from video_localizer.providers.openai import (
        _add_missing_protected_tokens,
        _protected_source_tokens,
    )

    source = Transcript(
        language="zh",
        text="2.5 1600 9 3998 4000 31000 3000",
        segments=[
            Segment(start=index, end=index + 1, text=value)
            for index, value in enumerate(
                ["2.5", "1600", "9", "3998", "4000", "31000", "3000"]
            )
        ],
    )
    protected = _protected_source_tokens(source)
    narration = "Two and a half, 1,600, nine, nearly 4,000, 31,000, and 3,000."

    missing = _add_missing_protected_tokens(
        [],
        source_transcript=source,
        narration=narration,
        protected_tokens=protected,
    )

    assert [item["source_indexes"] for item in missing] == [[3]]
    assert "3998" in missing[0]["missing_meaning"]

    complete = _add_missing_protected_tokens(
        [],
        source_transcript=source,
        narration=narration.replace("nearly 4,000", "3,998, nearly 4,000"),
        protected_tokens=protected,
    )
    assert complete == []


def test_protected_numbers_expand_chinese_ten_thousand_units() -> None:
    from video_localizer.models import Segment, Transcript
    from video_localizer.providers.openai import (
        _add_missing_protected_tokens,
        _protected_source_tokens,
    )

    source = Transcript(
        language="zh",
        text="工资1万，月薪过3万，借了4万，基本工资3998欧",
        segments=[
            Segment(start=0, end=1, text="工资1万"),
            Segment(start=1, end=2, text="月薪过3万"),
            Segment(start=2, end=3, text="借了4万"),
            Segment(start=3, end=4, text="基本工资3998欧"),
        ],
    )
    protected = _protected_source_tokens(source)

    assert protected == ["10000", "30000", "40000", "3998"]
    missing = _add_missing_protected_tokens(
        [],
        source_transcript=source,
        narration=(
            "I made 10,000, later earned over 30,000, and borrowed 40,000. "
            "My exact base salary was 3,998 euros."
        ),
        protected_tokens=protected,
    )
    assert missing == []


def test_protected_numbers_normalize_colloquial_birth_year() -> None:
    from video_localizer.models import Segment, Transcript
    from video_localizer.providers.openai import (
        _add_missing_protected_tokens,
        _protected_source_tokens,
    )

    source = Transcript(
        language="zh",
        text="我是97年的，现在已经在德国9年了",
        segments=[
            Segment(start=0, end=1, text="我是97年的"),
            Segment(start=1, end=2, text="现在已经在德国9年了"),
        ],
    )
    protected = _protected_source_tokens(source)

    assert protected == ["1997", "9"]
    assert (
        _add_missing_protected_tokens(
            [],
            source_transcript=source,
            narration="I was born in 1997 and have now lived in Germany for nine years.",
            protected_tokens=protected,
        )
        == []
    )


def test_protected_numbers_accept_short_year_and_exact_nearby_rounded_value() -> None:
    from video_localizer.models import Segment, Transcript
    from video_localizer.providers.openai import (
        _add_missing_protected_tokens,
        _protected_source_tokens,
    )

    source = Transcript(
        language="zh",
        text="我是97年的，基本工资3998欧，差不多快4000欧，在德国9年",
        segments=[
            Segment(start=0, end=1, text="我是97年的"),
            Segment(start=1, end=2, text="基本工资3998欧"),
            Segment(start=2, end=3, text="差不多快4000欧"),
            Segment(start=3, end=4, text="在德国9年"),
        ],
    )
    protected = _protected_source_tokens(source)
    missing = _add_missing_protected_tokens(
        [],
        source_transcript=source,
        narration="I was born in '97. My base salary is 3,998 euros. I've been here nearly ten years.",
        protected_tokens=protected,
    )

    assert protected == ["1997", "3998", "4000", "9"]
    assert [item["source_indexes"] for item in missing] == [[3]]
    assert "9" in missing[0]["missing_meaning"]


def test_coverage_repair_prompt_requires_exact_missing_values() -> None:
    from video_localizer.models import Segment, Transcript
    from video_localizer.providers.openai import _continuous_coverage_repair_prompt

    source = Transcript(
        language="zh",
        text="每个月挣2.5万，基本工资3998欧",
        segments=[
            Segment(start=0, end=1, text="每个月挣2.5万"),
            Segment(start=1, end=2, text="基本工资3998欧"),
        ],
    )
    prompt = _continuous_coverage_repair_prompt(
        source,
        "I earn around 25,000 and nearly 4,000 euros.",
        [
            {"source_indexes": [0], "missing_meaning": "The exact income is wrong."},
            {"source_indexes": [1], "missing_meaning": "The base salary was rounded."},
        ],
        minimum_words=10,
        target_words=15,
        maximum_words=20,
        retry=False,
    )

    assert '"exact_values_to_restore": ["25000", "3998"]' in prompt


@respx.mock
async def test_openai_long_narration_refines_overfull_scene_windows() -> None:
    narration = " ".join(f"word{index}" for index in range(20))
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "id": "resp-narration",
                    "output_text": json.dumps({"text": narration}),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-alignment",
                    "output_text": json.dumps(
                        {
                            "text": narration,
                            "segments": [
                                {
                                    "index": 0,
                                    "text": " ".join(
                                        f"word{index}" for index in range(15)
                                    ),
                                },
                                {
                                    "index": 1,
                                    "text": " ".join(
                                        f"word{index}" for index in range(15, 20)
                                    ),
                                },
                            ],
                        }
                    ),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-scene-fit",
                    "output_text": json.dumps(
                        {
                            "text": narration,
                            "segments": [
                                {
                                    "index": 0,
                                    "text": " ".join(
                                        f"word{index}" for index in range(10)
                                    ),
                                },
                                {
                                    "index": 1,
                                    "text": " ".join(
                                        f"word{index}" for index in range(10, 20)
                                    ),
                                },
                            ],
                        }
                    ),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).translate(
        Transcript(
            language="zh",
            text="complete context",
            segments=[
                Segment(start=float(index), end=float(index + 1), text=f"part{index}")
                for index in range(9)
            ],
        ),
        "en",
    )

    assert route.call_count == 3
    assert [len(segment.text.split()) for segment in result.segments] == [10, 10]
    assert result.provider_metadata["humanization_refined"] is True
    assert result.provider_metadata["timing_word_budget"]["over_budget_segments"] == []


@respx.mock
async def test_openai_long_narration_uses_final_compression_pass() -> None:
    too_long = " ".join(f"word{index}" for index in range(26))
    compact = " ".join(f"word{index}" for index in range(22))
    route = respx.post("https://api.openai.test/responses").mock(
        side_effect=[
            *[
                httpx.Response(
                    200,
                    json={
                        "id": f"resp-long-{index}",
                        "output_text": json.dumps({"text": too_long}),
                    },
                )
                for index in range(3)
            ],
            httpx.Response(
                200,
                json={
                    "id": "resp-compact",
                    "output_text": json.dumps({"text": compact}),
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "resp-alignment",
                    "output_text": json.dumps(
                        {
                            "text": compact,
                            "segments": [
                                {
                                    "index": 0,
                                    "text": " ".join(
                                        f"word{index}" for index in range(10)
                                    ),
                                },
                                {
                                    "index": 1,
                                    "text": " ".join(
                                        f"word{index}" for index in range(10, 22)
                                    ),
                                },
                            ],
                        }
                    ),
                },
            ),
        ]
    )

    from video_localizer.models import Segment, Transcript

    result = await OpenAITranslator(
        api_key="key",
        base_url="https://api.openai.test",
        model="test-translate",
    ).translate(
        Transcript(
            language="zh",
            text="完整中文上下文",
            segments=[
                Segment(start=float(index), end=float(index + 1), text=f"片段{index}")
                for index in range(9)
            ],
        ),
        "en",
    )

    assert route.call_count == 5
    assert result.text == compact
    assert result.provider_metadata["humanization_refined"] is True
    compression_request = json.loads(route.calls[3].request.content)
    assert "final timing-compression pass" in compression_request["input"][1]["content"]


@respx.mock
async def test_elevenlabs_rejects_provider_error(tmp_path: Path, profile: Profile) -> None:
    respx.post("https://api.eleven.test/v1/text-to-speech/asset-123").mock(
        return_value=httpx.Response(400, json={"detail": "bad voice"})
    )
    generator = ElevenLabsVoiceGenerator(
        api_key="key",
        base_url="https://api.eleven.test",
        model="model",
        output_format="mp3_44100_128",
    )

    with pytest.raises(Exception, match="ElevenLabs text-to-speech failed"):
        await generator.synthesize(
            Translation(source_language="zh", target_language="en", text="Hello"),
            profile,
            tmp_path / "voice.wav",
        )


@respx.mock
async def test_elevenlabs_uses_profile_voice_settings(tmp_path: Path, profile: Profile) -> None:
    profile.metadata = {
        "model_id": "eleven_multilingual_v2",
        "language_code": "en",
        "target_accent": "american",
        "seed": 240727,
        "voice_settings": {
            "stability": 0.42,
            "similarity_boost": 0.8,
            "style": 0.0,
            "use_speaker_boost": True,
            "speed": 1.0,
        },
    }
    route = respx.post("https://api.eleven.test/v1/text-to-speech/asset-123").mock(
        return_value=httpx.Response(200, content=b"mp3")
    )
    generator = ElevenLabsVoiceGenerator(
        api_key="key",
        base_url="https://api.eleven.test",
        model="fallback-model",
        output_format="mp3_44100_128",
    )

    result = await generator.synthesize(
        Translation(source_language="zh", target_language="en", text="Hello"),
        profile,
        tmp_path / "voice.mp3",
    )

    payload = json.loads(route.calls[0].request.content)
    assert payload["model_id"] == "eleven_multilingual_v2"
    assert payload["language_code"] == "en"
    assert payload["voice_settings"]["stability"] == 0.42
    assert payload["voice_settings"]["style"] == 0.0
    assert payload["seed"] == 240727
    assert result.metadata["target_accent"] == "american"
    assert result.metadata["seed"] == 240727


@respx.mock
async def test_elevenlabs_tts_uses_run_target_language_not_profile_default(
    tmp_path: Path,
    profile: Profile,
) -> None:
    profile.metadata = {"model_id": "eleven_multilingual_v2", "language_code": "en"}
    route = respx.post("https://api.eleven.test/v1/text-to-speech/asset-123").mock(
        return_value=httpx.Response(200, content=b"mp3")
    )
    generator = ElevenLabsVoiceGenerator(
        api_key="key",
        base_url="https://api.eleven.test",
        model="fallback-model",
        output_format="mp3_44100_128",
    )

    result = await generator.synthesize(
        Translation(source_language="zh", target_language="es", text="Hola"),
        profile,
        tmp_path / "voice.mp3",
    )

    payload = json.loads(route.calls[0].request.content)
    assert payload["language_code"] == "es"
    assert result.metadata["language_code"] == "es"


@respx.mock
async def test_elevenlabs_selects_natural_speed_from_translation_timeline(
    tmp_path: Path,
    profile: Profile,
) -> None:
    profile.metadata = {
        "voice_settings": {"speed": 1.0},
        "natural_pacing": {
            "enabled": True,
            "reference_words_per_second": 2.5,
            "minimum_speed": 0.88,
            "maximum_speed": 1.08,
        },
    }
    route = respx.post("https://api.eleven.test/v1/text-to-speech/asset-123").mock(
        return_value=httpx.Response(200, content=b"mp3")
    )
    generator = ElevenLabsVoiceGenerator(
        api_key="key",
        base_url="https://api.eleven.test",
        model="eleven_multilingual_v2",
        output_format="mp3_44100_128",
    )
    translation = Translation(
        source_language="zh",
        target_language="en",
        text="One two three four five six seven eight nine.",
        segments=[
            Segment(
                start=0,
                end=4,
                text="One two three four five six seven eight nine.",
            )
        ],
    )

    result = await generator.synthesize(translation, profile, tmp_path / "voice.mp3")

    payload = json.loads(route.calls[0].request.content)
    assert payload["voice_settings"]["speed"] == 0.9
    assert result.metadata["natural_pacing"]["target_words_per_second"] == 2.25
    assert result.metadata["natural_pacing"]["selected_speed"] == 0.9


@respx.mock
async def test_elevenlabs_places_context_aware_segments_on_exact_timeline(
    tmp_path: Path,
    profile: Profile,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile.metadata = {
        "voice_settings": {"speed": 1.0},
        "natural_pacing": {
            "enabled": True,
            "reference_words_per_second": 2.5,
            "minimum_speed": 0.88,
            "maximum_speed": 1.08,
        },
        "timeline_alignment": {
            "enabled": True,
            "maximum_segment_tempo": 1.12,
        },
    }
    route = respx.post("https://api.eleven.test/v1/text-to-speech/asset-123").mock(
        side_effect=[
            httpx.Response(200, content=b"first", headers={"request-id": "req-1"}),
            httpx.Response(200, content=b"second", headers={"request-id": "req-2"}),
        ]
    )
    monkeypatch.setattr(
        "video_localizer.providers.elevenlabs.convert_audio_to_wav",
        lambda _source, output: output.write_bytes(b"wav"),
    )
    monkeypatch.setattr(
        "video_localizer.providers.elevenlabs.media_duration",
        lambda path: 2.1 if "002" in path.name else 1.8,
    )

    def fake_fit(_source: Path, output: Path, target: float) -> dict:
        output.write_bytes(b"fit")
        return {"target_duration": target, "tempo": 1.05}

    monkeypatch.setattr(
        "video_localizer.providers.elevenlabs.fit_audio_to_duration",
        fake_fit,
    )

    def fake_assemble(clips, output: Path, *, target_duration: float) -> dict:
        output.write_bytes(b"timeline")
        return {
            "clip_count": len(clips),
            "starts": [start for _, start in clips],
            "target_duration": target_duration,
        }

    monkeypatch.setattr(
        "video_localizer.providers.elevenlabs.assemble_timed_audio",
        fake_assemble,
    )
    translation = Translation(
        source_language="zh",
        target_language="en",
        text="One two three. Four five six seven eight.",
        segments=[
            Segment(start=0, end=2, text="One two three."),
            Segment(start=2, end=4, text="Four five six seven eight."),
        ],
    )
    generator = ElevenLabsVoiceGenerator(
        api_key="key",
        base_url="https://api.eleven.test",
        model="eleven_multilingual_v2",
        output_format="mp3_44100_128",
    )

    result = await generator.synthesize(translation, profile, tmp_path / "voice.wav")

    assert route.call_count == 2
    first_payload = json.loads(route.calls[0].request.content)
    second_payload = json.loads(route.calls[1].request.content)
    assert first_payload["next_text"] == translation.segments[1].text
    assert second_payload["previous_text"] == translation.segments[0].text
    assert second_payload["previous_request_ids"] == ["req-1"]
    assert result.metadata["timeline_alignment"]["assembly"]["starts"] == pytest.approx(
        [0.1, 2.0]
    )
    assert result.metadata["timeline_alignment"]["segments"][0]["speech_start"] == 0.1
    assert result.metadata["timeline_alignment"]["segments"][0]["speech_end"] == 1.9
    assert result.metadata["timeline_alignment"]["segments"][1]["duration_fit"]
    assert (tmp_path / "voice.wav").read_bytes() == b"timeline"


@respx.mock
async def test_elevenlabs_regenerates_slightly_long_segment_at_natural_speed(
    tmp_path: Path,
    profile: Profile,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile.metadata = {
        "voice_settings": {"speed": 1.0},
        "natural_pacing": {
            "enabled": True,
            "reference_words_per_second": 2.454,
            "minimum_speed": 0.88,
            "maximum_speed": 1.08,
        },
        "timeline_alignment": {
            "enabled": True,
            "minimum_segment_speed": 1.0,
            "maximum_segment_tempo": 1.12,
        },
    }
    route = respx.post("https://api.eleven.test/v1/text-to-speech/asset-123").mock(
        side_effect=[
            httpx.Response(200, content=b"first", headers={"request-id": "req-slow"}),
            httpx.Response(200, content=b"retry", headers={"request-id": "req-natural"}),
        ]
    )
    monkeypatch.setattr(
        "video_localizer.providers.elevenlabs.convert_audio_to_wav",
        lambda _source, output: output.write_bytes(b"wav"),
    )
    durations = iter([5.25, 4.9])
    monkeypatch.setattr(
        "video_localizer.providers.elevenlabs.media_duration",
        lambda _path: next(durations),
    )

    def fake_fit(_source: Path, output: Path, target: float) -> dict:
        output.write_bytes(b"fit")
        return {"target_duration": target, "tempo": round(4.9 / target, 3)}

    monkeypatch.setattr(
        "video_localizer.providers.elevenlabs.fit_audio_to_duration",
        fake_fit,
    )

    def fake_assemble(clips, output: Path, *, target_duration: float) -> dict:
        output.write_bytes(b"timeline")
        return {"clip_count": len(clips), "target_duration": target_duration}

    monkeypatch.setattr(
        "video_localizer.providers.elevenlabs.assemble_timed_audio",
        fake_assemble,
    )
    translation = Translation(
        source_language="zh",
        target_language="en",
        text="One two three four five six seven eight nine.",
        segments=[
            Segment(
                start=0,
                end=4.56,
                text="One two three four five six seven eight nine.",
            )
        ],
    )
    generator = ElevenLabsVoiceGenerator(
        api_key="key",
        base_url="https://api.eleven.test",
        model="eleven_multilingual_v2",
        output_format="mp3_44100_192",
    )

    result = await generator.synthesize(translation, profile, tmp_path / "voice.wav")

    assert route.call_count == 2
    first_payload = json.loads(route.calls[0].request.content)
    retry_payload = json.loads(route.calls[1].request.content)
    segment = result.metadata["timeline_alignment"]["segments"][0]
    assert first_payload["voice_settings"]["speed"] == 1.0
    assert 1.0 < retry_payload["voice_settings"]["speed"] <= 1.08
    assert segment["initial_speed"] == 1.0
    assert segment["selected_speed"] == retry_payload["voice_settings"]["speed"]
    assert segment["required_tempo"] <= 1.12
    assert len(segment["adaptive_speed_retries"]) == 1


@respx.mock
async def test_elevenlabs_uses_american_guide_then_original_pvc(
    tmp_path: Path,
    profile: Profile,
) -> None:
    profile.provider_asset_id = "authorized-pvc"
    profile.consent.provider_asset_id = "authorized-pvc"
    profile.metadata = {
        "guide_voice_asset_id": "authorized-american-guide",
        "voice_changer": {
            "enabled": True,
            "model_id": "eleven_multilingual_sts_v2",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.9,
            },
            "seed": 123,
        },
    }
    guide_route = respx.post("https://api.eleven.test/v1/text-to-speech/authorized-american-guide").mock(
        return_value=httpx.Response(200, content=b"american-guide")
    )
    changer_route = respx.post("https://api.eleven.test/v1/speech-to-speech/authorized-pvc").mock(
        return_value=httpx.Response(200, content=b"authorized-pvc-audio")
    )
    generator = ElevenLabsVoiceGenerator(
        api_key="key",
        base_url="https://api.eleven.test",
        model="eleven_multilingual_v2",
        output_format="mp3_44100_128",
    )

    result = await generator.synthesize(
        Translation(source_language="zh", target_language="en", text="Hello"),
        profile,
        tmp_path / "voice.mp3",
    )

    assert guide_route.called
    assert changer_route.called
    assert (tmp_path / "voice.mp3").read_bytes() == b"authorized-pvc-audio"
    assert b"eleven_multilingual_sts_v2" in changer_route.calls[0].request.content
    assert result.metadata["voice_asset_id"] == "authorized-pvc"
    assert result.metadata["guide_voice_asset_id"] == "authorized-american-guide"
    assert result.metadata["voice_changer"]["target_voice_asset_id"] == "authorized-pvc"


@respx.mock
async def test_elevenlabs_generates_translated_subtitle_files(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    create_route = respx.post("https://api.eleven.test/v1/dubbing").mock(
        return_value=httpx.Response(200, json={"dubbing_id": "dub-123"})
    )
    respx.get("https://api.eleven.test/v1/dubbing/dub-123").mock(
        return_value=httpx.Response(200, json={"status": "dubbed"})
    )
    respx.get("https://api.eleven.test/v1/dubbing/dub-123/transcripts/en/format/srt").mock(
        return_value=httpx.Response(
            200,
            json={
                "transcript_format": "srt",
                "srt": "1\n00:00:00,000 --> 00:00:01,000\nHello from ElevenLabs.\n",
            },
        )
    )
    respx.get("https://api.eleven.test/v1/dubbing/dub-123/transcripts/en/format/webvtt").mock(
        return_value=httpx.Response(
            200,
            json={
                "transcript_format": "webvtt",
                "webvtt": "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello from ElevenLabs.\n",
            },
        )
    )
    generator = ElevenLabsSubtitleGenerator(
        api_key="key",
        base_url="https://api.eleven.test",
        source_language="zh",
        poll_seconds=0,
        timeout_seconds=1,
        drop_background_audio=True,
        target_accent="american",
    )

    result = await generator.generate(
        audio_path=audio,
        target_language="en",
        srt_path=tmp_path / "subtitles.srt",
        vtt_path=tmp_path / "subtitles.vtt",
        json_path=tmp_path / "subtitles.json",
        job_id="local-job",
    )

    assert result.provider == "elevenlabs-dubbing-subtitles"
    assert "Hello from ElevenLabs" in (tmp_path / "subtitles.srt").read_text(encoding="utf-8")
    assert (tmp_path / "subtitles.vtt").read_text(encoding="utf-8").startswith("WEBVTT")
    assert (tmp_path / "subtitles.json").exists()
    assert result.metadata["target_accent"] == "american"
    request_body = create_route.calls[0].request.content
    assert b"american" in request_body
    assert b'name="target_accent"' in request_body
    assert b'name="disable_voice_cloning"' in request_body


@respx.mock
async def test_heygen_renderer_uploads_creates_polls_downloads(
    tmp_path: Path,
    profile: Profile,
) -> None:
    audio = tmp_path / "voice.wav"
    source = tmp_path / "source.mp4"
    audio.write_bytes(b"RIFF")
    source.write_bytes(b"video")
    profile.provider_asset_id = "look-123"
    profile.consent.provider_asset_id = "look-123"

    respx.get("https://api.heygen.test/v3/avatars/looks").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "look-123"}]})
    )
    respx.post("https://api.heygen.test/v3/assets").mock(
        return_value=httpx.Response(200, json={"data": {"asset_id": "audio-asset"}})
    )
    respx.post("https://api.heygen.test/v3/videos").mock(
        return_value=httpx.Response(200, json={"data": {"video_id": "video-123"}})
    )
    respx.get("https://api.heygen.test/v3/videos/video-123").mock(
        return_value=httpx.Response(200, json={"data": {"video_url": "https://files.test/out.mp4"}})
    )
    respx.get("https://files.test/out.mp4").mock(return_value=httpx.Response(200, content=b"mp4"))

    renderer = HeyGenFaceRenderer(
        api_key="key",
        base_url="https://api.heygen.test",
        poll_seconds=0,
        timeout_seconds=1,
        resolution="720p",
        aspect_ratio="16:9",
    )

    result = await renderer.render(
        source_video=source,
        voice_audio=audio,
        translation=Translation(source_language="zh", target_language="en", text="Hello"),
        face_profile=profile,
        output_path=tmp_path / "render.mp4",
        job_id="job-1",
    )

    assert result.metadata["video_id"] == "video-123"
    assert (tmp_path / "render.mp4").read_bytes() == b"mp4"


@respx.mock
async def test_speechmatics_generates_translated_subtitle_files(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    respx.post("https://asr.test/v2/jobs/").mock(
        return_value=httpx.Response(201, json={"id": "job-123"})
    )
    respx.get("https://asr.test/v2/jobs/job-123").mock(
        return_value=httpx.Response(200, json={"job": {"status": "done"}})
    )
    respx.get("https://asr.test/v2/jobs/job-123/transcript").mock(
        return_value=httpx.Response(
            200,
            json={
                "translations": {
                    "en": [
                        {"start_time": 0.0, "end_time": 1.0, "content": "Hello"},
                        {"start_time": 1.0, "end_time": 2.0, "content": "welcome"},
                        {"start_time": 2.0, "end_time": 2.1, "content": "."},
                    ]
                }
            },
        )
    )
    generator = SpeechmaticsSubtitleGenerator(
        api_key="key",
        base_url="https://asr.test/v2",
        source_language="cmn",
        model="enhanced",
        poll_seconds=0,
        timeout_seconds=1,
    )

    result = await generator.generate(
        audio_path=audio,
        target_language="en",
        srt_path=tmp_path / "subtitles.srt",
        vtt_path=tmp_path / "subtitles.vtt",
        json_path=tmp_path / "subtitles.json",
        job_id="local-job",
    )

    assert result.provider == "speechmatics-translated-subtitles"
    assert "Hello" in (tmp_path / "subtitles.srt").read_text(encoding="utf-8")
    assert "welcome." in (tmp_path / "subtitles.srt").read_text(encoding="utf-8")
    assert (tmp_path / "subtitles.vtt").read_text(encoding="utf-8").startswith("WEBVTT")
    assert (tmp_path / "subtitles.json").exists()


@respx.mock
async def test_piapi_renderer_uploads_creates_polls_downloads(
    tmp_path: Path,
    fixture_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "video_localizer.providers.piapi.normalize_video_like",
        lambda source_path, input_path, output_path: output_path.write_bytes(
            input_path.read_bytes()
        ),
    )
    face = tmp_path / "face.jpg"
    face.write_bytes(b"jpeg")
    profile = Profile(
        provider="piapi",
        provider_asset_id=str(face),
        sample_path=str(face),
        consent=ConsentMetadata(
            owner_id="face-owner",
            owner_name="Face Owner",
            consent_timestamp="2026-07-08T00:00:00Z",
            allowed_languages=["en"],
            allowed_usage=["localization", "face_render", "lip_sync"],
            source_sample_path=str(face),
            provider_asset_id=str(face),
            expires_at=None,
        ),
    )
    respx.post("https://upload.test/api/ephemeral_resource").mock(
        side_effect=[
            httpx.Response(200, json={"code": 200, "data": {"url": "https://files.test/face.jpg"}}),
            httpx.Response(
                200, json={"code": 200, "data": {"url": "https://files.test/video.mp4"}}
            ),
        ]
    )
    respx.post("https://api.piapi.test/api/v1/task").mock(
        return_value=httpx.Response(200, json={"code": 200, "data": {"task_id": "task-123"}})
    )
    respx.get("https://api.piapi.test/api/v1/task/task-123").mock(
        return_value=httpx.Response(
            200,
            json={
                "code": 200,
                "data": {
                    "task_id": "task-123",
                    "status": "completed",
                    "output": {"video_url": "https://files.test/result.mp4"},
                },
            },
        )
    )
    respx.get("https://files.test/result.mp4").mock(
        return_value=httpx.Response(200, content=b"mp4")
    )
    renderer = PiAPIFaceSwapRenderer(
        api_key="key",
        base_url="https://api.piapi.test",
        upload_base_url="https://upload.test",
        poll_seconds=0,
        timeout_seconds=1,
        swap_faces_index="0",
        target_faces_index="0",
    )

    result = await renderer.render(
        source_video=fixture_video,
        voice_audio=tmp_path / "voice.wav",
        translation=Translation(source_language="zh", target_language="en", text="Hello"),
        face_profile=profile,
        output_path=tmp_path / "render.mp4",
        job_id="job-1",
    )

    assert result.provider == "piapi-video-face-swap"
    assert result.metadata["task_id"] == "task-123"
    assert (tmp_path / "render.mp4").read_bytes() == b"mp4"


@respx.mock
async def test_piapi_renderer_can_use_external_urls(
    tmp_path: Path,
    fixture_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "video_localizer.providers.piapi.normalize_video_like",
        lambda source_path, input_path, output_path: output_path.write_bytes(
            input_path.read_bytes()
        ),
    )
    face = tmp_path / "face.jpg"
    face.write_bytes(b"jpeg")
    profile = Profile(
        provider="piapi",
        provider_asset_id=str(face),
        sample_path=str(face),
        consent=ConsentMetadata(
            owner_id="face-owner",
            owner_name="Face Owner",
            consent_timestamp="2026-07-08T00:00:00Z",
            allowed_languages=["en"],
            allowed_usage=["localization", "face_render", "lip_sync"],
            source_sample_path=str(face),
            provider_asset_id=str(face),
            expires_at=None,
        ),
    )
    respx.post("https://api.piapi.test/api/v1/task").mock(
        return_value=httpx.Response(200, json={"code": 200, "data": {"task_id": "task-456"}})
    )
    respx.get("https://api.piapi.test/api/v1/task/task-456").mock(
        return_value=httpx.Response(
            200,
            json={
                "code": 200,
                "data": {
                    "task_id": "task-456",
                    "status": "completed",
                    "output": {"video_url": "https://files.test/result.mp4"},
                },
            },
        )
    )
    respx.get("https://files.test/result.mp4").mock(
        return_value=httpx.Response(200, content=b"mp4")
    )
    renderer = PiAPIFaceSwapRenderer(
        api_key="key",
        base_url="https://api.piapi.test",
        upload_base_url="https://upload.test",
        poll_seconds=0,
        timeout_seconds=1,
        swap_faces_index="0",
        target_faces_index="0",
        swap_image_url="https://files.test/face.jpg",
        target_video_url="https://files.test/video.mp4",
    )

    result = await renderer.render(
        source_video=fixture_video,
        voice_audio=tmp_path / "voice.wav",
        translation=Translation(source_language="zh", target_language="en", text="Hello"),
        face_profile=profile,
        output_path=tmp_path / "render.mp4",
        job_id="job-1",
    )

    assert result.metadata["used_external_swap_image_url"] is True
    assert result.metadata["used_external_target_video_url"] is True


def test_piapi_chunk_specs_include_tail(fixture_video: Path) -> None:
    chunks = _chunk_specs(fixture_video, chunk_duration=0.4)

    assert chunks == [(0.0, 0.4), (0.4, 0.4), (0.8, 0.2)]


@respx.mock
async def test_piapi_polling_retries_temporary_html_502() -> None:
    respx.get("https://api.piapi.test/api/v1/task/task-502").mock(
        side_effect=[
            httpx.Response(
                502,
                text="<!DOCTYPE html><html><head></head><body>Bad gateway</body></html>",
                headers={"content-type": "text/html"},
            ),
            httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "task_id": "task-502",
                        "status": "completed",
                        "output": {"video_url": "https://files.test/result.mp4"},
                    },
                },
            ),
        ]
    )
    renderer = PiAPIFaceSwapRenderer(
        api_key="key",
        base_url="https://api.piapi.test",
        upload_base_url="https://upload.test",
        poll_seconds=0,
        timeout_seconds=1,
        swap_faces_index="0",
        target_faces_index="0",
    )

    async with httpx.AsyncClient() as client:
        result_url, payload = await renderer._poll_task(client, "task-502")

    assert result_url == "https://files.test/result.mp4"
    assert payload["status"] == "completed"


@respx.mock
async def test_piapi_upload_403_has_actionable_message(tmp_path: Path) -> None:
    path = tmp_path / "face.jpg"
    path.write_bytes(b"jpeg")
    respx.post("https://upload.test/api/ephemeral_resource").mock(
        return_value=httpx.Response(
            403,
            json={"code": 403, "message": "your plan not allowed to upload, please upgrade"},
        )
    )
    renderer = PiAPIFaceSwapRenderer(
        api_key="key",
        base_url="https://api.piapi.test",
        upload_base_url="https://upload.test",
        poll_seconds=0,
        timeout_seconds=1,
        swap_faces_index="0",
        target_faces_index="0",
    )

    with pytest.raises(Exception, match="PIAPI_TARGET_VIDEO_URL"):
        async with httpx.AsyncClient() as client:
            await renderer._upload_file(client, path)


@respx.mock
async def test_wavespeed_renderer_uploads_creates_polls_downloads(
    tmp_path: Path,
    fixture_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed.normalize_video_like",
        lambda source_path, input_path, output_path: output_path.write_bytes(
            input_path.read_bytes()
        ),
    )
    face = tmp_path / "face.jpg"
    face.write_bytes(b"jpeg")
    profile = Profile(
        provider="wavespeed",
        provider_asset_id=str(face),
        sample_path=str(face),
        consent=ConsentMetadata(
            owner_id="face-owner",
            owner_name="Face Owner",
            consent_timestamp="2026-07-08T00:00:00Z",
            allowed_languages=["en"],
            allowed_usage=["localization", "face_render", "lip_sync"],
            source_sample_path=str(face),
            provider_asset_id=str(face),
            expires_at=None,
        ),
    )
    respx.post("https://api.wavespeed.test/api/v3/media/upload/binary").mock(
        side_effect=[
            httpx.Response(
                200, json={"code": 200, "data": {"download_url": "https://files.test/video.mp4"}}
            ),
            httpx.Response(
                200, json={"code": 200, "data": {"download_url": "https://files.test/face.jpg"}}
            ),
        ]
    )
    respx.post("https://api.wavespeed.test/api/v3/wavespeed-ai/video-face-swap").mock(
        return_value=httpx.Response(200, json={"code": 200, "data": {"id": "ws-task-123"}})
    )
    respx.get("https://api.wavespeed.test/api/v3/predictions/ws-task-123/result").mock(
        return_value=httpx.Response(
            200,
            json={
                "code": 200,
                "data": {
                    "id": "ws-task-123",
                    "status": "completed",
                    "outputs": ["https://files.test/result.mp4"],
                },
            },
        )
    )
    respx.get("https://files.test/result.mp4").mock(
        return_value=httpx.Response(200, content=b"mp4")
    )
    renderer = WaveSpeedFaceSwapRenderer(
        api_key="key",
        base_url="https://api.wavespeed.test",
        poll_seconds=0,
        timeout_seconds=1,
        target_index=0,
        target_gender="all",
    )

    result = await renderer.render(
        source_video=fixture_video,
        voice_audio=tmp_path / "voice.wav",
        translation=Translation(source_language="zh", target_language="en", text="Hello"),
        face_profile=profile,
        output_path=tmp_path / "render.mp4",
        job_id="job-1",
    )

    assert result.provider == "wavespeed-video-face-swap"
    assert result.metadata["task_id"] == "ws-task-123"
    assert result.metadata["reused_task"] is False
    assert result.metadata["used_external_video_url"] is False
    assert (tmp_path / "render.mp4").read_bytes() == b"mp4"
    task_state = json.loads((tmp_path / "render.wavespeed-task.json").read_text())
    assert task_state["task_id"] == "ws-task-123"
    assert task_state["status"] == "completed"


@respx.mock
async def test_wavespeed_renderer_reuses_saved_task_after_polling_disconnect(
    tmp_path: Path,
    fixture_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed.normalize_video_like",
        lambda source_path, input_path, output_path: output_path.write_bytes(
            input_path.read_bytes()
        ),
    )
    face = tmp_path / "face.jpg"
    face.write_bytes(b"jpeg")
    profile = Profile(
        provider="wavespeed",
        provider_asset_id=str(face),
        sample_path=str(face),
        consent=ConsentMetadata(
            owner_id="face-owner",
            owner_name="Face Owner",
            consent_timestamp="2026-07-08T00:00:00Z",
            allowed_languages=["en"],
            allowed_usage=["localization", "face_render", "lip_sync"],
            source_sample_path=str(face),
            provider_asset_id=str(face),
            expires_at=None,
        ),
    )
    (tmp_path / "render.wavespeed-task.json").write_text(
        json.dumps(
            {
                "version": 1,
                "job_id": "job-2",
                "task_id": "ws-task-recovered",
                "status": "created",
                "video_url": "https://files.test/video.mp4",
                "face_image_url": "https://files.test/face.jpg",
                "create_details": {"id": "ws-task-recovered"},
            }
        ),
        encoding="utf-8",
    )
    respx.get(
        "https://api.wavespeed.test/api/v3/predictions/ws-task-recovered/result"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "code": 200,
                "data": {
                    "id": "ws-task-recovered",
                    "status": "completed",
                    "outputs": ["https://files.test/recovered.mp4"],
                },
            },
        )
    )
    respx.get("https://files.test/recovered.mp4").mock(
        return_value=httpx.Response(200, content=b"recovered-mp4")
    )
    renderer = WaveSpeedFaceSwapRenderer(
        api_key="key",
        base_url="https://api.wavespeed.test",
        poll_seconds=0,
        timeout_seconds=1,
        target_index=0,
        target_gender="all",
    )

    result = await renderer.render(
        source_video=fixture_video,
        voice_audio=tmp_path / "voice.wav",
        translation=Translation(source_language="zh", target_language="en", text="Hello"),
        face_profile=profile,
        output_path=tmp_path / "render.mp4",
        job_id="job-2",
    )

    assert result.metadata["task_id"] == "ws-task-recovered"
    assert result.metadata["reused_task"] is True
    assert (tmp_path / "render.mp4").read_bytes() == b"recovered-mp4"


@respx.mock
async def test_sync_labs_lip_syncer_creates_polls_downloads(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    audio = tmp_path / "audio.wav"
    video.write_bytes(b"mp4")
    audio.write_bytes(b"wav")
    respx.post("https://api.sync.test/v2/generate").mock(
        return_value=httpx.Response(200, json={"id": "sync-123"})
    )
    respx.get("https://api.sync.test/v2/generate/sync-123").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "sync-123",
                "status": "COMPLETED",
                "outputUrl": "https://files.test/lipsync.mp4",
            },
        )
    )
    respx.get("https://files.test/lipsync.mp4").mock(
        return_value=httpx.Response(200, content=b"lipsync")
    )
    syncer = SyncLabsLipSyncer(
        api_key="key",
        base_url="https://api.sync.test",
        model="lipsync-2",
        poll_seconds=0,
        timeout_seconds=1,
        direct_upload_limit_mb=20,
    )

    result = await syncer.sync(
        video_path=video,
        audio_path=audio,
        output_path=tmp_path / "out.mp4",
        job_id="job-1",
    )

    assert result.provider == "sync-labs-lip-sync"
    assert result.metadata["task_id"] == "sync-123"
    assert (tmp_path / "out.mp4").read_bytes() == b"lipsync"


@respx.mock
async def test_wavespeed_sync3_uploads_creates_polls_and_saves_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "video.mp4"
    audio = tmp_path / "audio.wav"
    video.write_bytes(b"mp4")
    audio.write_bytes(b"wav")
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.normalize_video_like",
        lambda source_path, input_path, output_path: output_path.write_bytes(
            input_path.read_bytes()
        ),
    )
    respx.post("https://api.wavespeed.test/api/v3/media/upload/binary").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"data": {"download_url": "https://files.test/video.mp4"}},
            ),
            httpx.Response(
                200,
                json={"data": {"download_url": "https://files.test/audio.wav"}},
            ),
        ]
    )
    respx.post("https://api.wavespeed.test/api/v3/sync/lipsync-3").mock(
        return_value=httpx.Response(200, json={"data": {"id": "sync3-123"}})
    )
    respx.get("https://api.wavespeed.test/api/v3/predictions/sync3-123/result").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "id": "sync3-123",
                    "status": "completed",
                    "outputs": ["https://files.test/sync3.mp4"],
                }
            },
        )
    )
    respx.get("https://files.test/sync3.mp4").mock(
        return_value=httpx.Response(200, content=b"sync3")
    )
    syncer = WaveSpeedSync3LipSyncer(
        api_key="key",
        base_url="https://api.wavespeed.test",
        poll_seconds=0,
        timeout_seconds=1,
        sync_mode="cut_off",
        max_chunk_seconds=0,
    )

    result = await syncer.sync(
        video_path=video,
        audio_path=audio,
        output_path=tmp_path / "out.mp4",
        job_id="job-sync3",
    )

    assert result.provider == "wavespeed-sync3-lip-sync"
    assert result.metadata["task_id"] == "sync3-123"
    assert result.metadata["reused_task"] is False
    assert (tmp_path / "out.mp4").read_bytes() == b"sync3"
    state = json.loads(
        (tmp_path / "out.wavespeed-sync3-task.json").read_text(encoding="utf-8")
    )
    assert state["task_id"] == "sync3-123"
    assert state["status"] == "completed"


async def test_wavespeed_sync3_selective_syncs_only_eligible_scenes_and_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "video.mp4"
    audio = tmp_path / "audio.wav"
    video.write_bytes(b"full-video")
    audio.write_bytes(b"full-audio")
    scenes = [
        FaceScene(1, 0.0, 3.0, 3.0, True, "stable_visible_face", 7, 1.0, 1.0, 0.2, 0.01),
        FaceScene(2, 3.0, 6.0, 3.0, False, "no_stable_single_face", 7, 0.2, 0.2, 0.1, 0.02),
        FaceScene(3, 6.0, 9.0, 3.0, True, "stable_visible_face", 7, 1.0, 1.0, 0.2, 0.01),
    ]

    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.detect_face_scenes",
        lambda *args, **kwargs: scenes,
    )

    def prepare(*args, **kwargs):
        output_dir = args[3]
        output_dir.mkdir(parents=True, exist_ok=True)
        prepared = []
        for index in range(1, 4):
            scene_video = output_dir / f"scene-{index:03}.mp4"
            scene_audio = output_dir / f"scene-{index:03}.wav"
            scene_video.write_bytes(f"original-{index}".encode())
            scene_audio.write_bytes(f"audio-{index}".encode())
            prepared.append((scene_video, scene_audio))
        return prepared

    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.prepare_selective_lip_sync_sections",
        prepare,
    )
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.concat_video_segments",
        lambda segments, output: output.write_bytes(b"|".join(path.read_bytes() for path in segments)),
    )
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.normalize_video_like",
        lambda source, input_path, output: output.write_bytes(input_path.read_bytes()),
    )
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.media_duration",
        lambda path: 9.0,
    )

    syncer = WaveSpeedSync3LipSyncer(
        api_key="key",
        base_url="https://api.wavespeed.test",
        poll_seconds=0,
        timeout_seconds=1,
        sync_mode="cut_off",
        selective=True,
    )
    called_scenes: list[str] = []

    async def sync_single(*, video_path, audio_path, output_path, job_id):
        called_scenes.append(video_path.name)
        if video_path.name == "scene-003.mp4":
            raise ProviderError("scene rejected with code 1406")
        output_path.write_bytes(b"synced-1")
        return ProviderResult(
            provider=syncer.name,
            path=output_path,
            metadata={
                "task_id": "selective-1",
                "sync_mode": "cut_off",
                "result_details": {"status": "completed"},
            },
        )

    monkeypatch.setattr(syncer, "_sync_single", sync_single)
    output = tmp_path / "selective.mp4"

    result = await syncer.sync(
        video_path=video,
        audio_path=audio,
        output_path=output,
        job_id="job-selective",
    )

    assert called_scenes == ["scene-001.mp4", "scene-003.mp4"]
    assert output.read_bytes() == b"synced-1|original-2|original-3"
    assert [scene["status"] for scene in result.metadata["scenes"]] == [
        "synced",
        "skipped_face_detection",
        "skipped_provider_failure",
    ]
    assert result.metadata["synced_seconds"] == 3.0
    assert len(result.metadata["provider_failed_scenes"]) == 1


async def test_wavespeed_sync3_selective_stops_after_repeated_provider_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "video.mp4"
    audio = tmp_path / "audio.wav"
    video.write_bytes(b"full-video")
    audio.write_bytes(b"full-audio")
    scenes = [
        FaceScene(index, float(index - 1), float(index), 1.0, True,
                  "stable_visible_face", 7, 1.0, 1.0, 0.2, 0.01)
        for index in range(1, 5)
    ]
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.detect_face_scenes",
        lambda *args, **kwargs: scenes,
    )

    def prepare(*args, **kwargs):
        output_dir = args[3]
        output_dir.mkdir(parents=True, exist_ok=True)
        prepared = []
        for index in range(1, 5):
            scene_video = output_dir / f"scene-{index:03}.mp4"
            scene_audio = output_dir / f"scene-{index:03}.wav"
            scene_video.write_bytes(f"original-{index}".encode())
            scene_audio.write_bytes(f"audio-{index}".encode())
            prepared.append((scene_video, scene_audio))
        return prepared

    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.prepare_selective_lip_sync_sections",
        prepare,
    )
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.concat_video_segments",
        lambda segments, output: output.write_bytes(
            b"|".join(path.read_bytes() for path in segments)
        ),
    )
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.normalize_video_like",
        lambda source, input_path, output: output.write_bytes(input_path.read_bytes()),
    )
    monkeypatch.setattr(
        "video_localizer.providers.wavespeed_sync3.media_duration",
        lambda path: 4.0,
    )
    syncer = WaveSpeedSync3LipSyncer(
        api_key="key",
        base_url="https://api.wavespeed.test",
        poll_seconds=0,
        timeout_seconds=1,
        sync_mode="cut_off",
        selective=True,
        selective_max_consecutive_provider_failures=2,
    )
    called_scenes: list[str] = []

    async def reject(*, video_path, audio_path, output_path, job_id):
        called_scenes.append(video_path.name)
        raise ProviderError("upstream provider timed out with code 5004")

    monkeypatch.setattr(syncer, "_sync_single", reject)
    output = tmp_path / "selective.mp4"
    result = await syncer.sync(
        video_path=video,
        audio_path=audio,
        output_path=output,
        job_id="job-selective-breaker",
    )

    assert called_scenes == ["scene-001.mp4", "scene-002.mp4"]
    assert [scene["status"] for scene in result.metadata["scenes"]] == [
        "skipped_provider_failure",
        "skipped_provider_failure",
        "skipped_provider_circuit_breaker",
        "skipped_provider_circuit_breaker",
    ]
    assert result.metadata["provider_circuit_breaker"]["tripped"] is True
    assert len(result.metadata["provider_circuit_breaker"]["skipped_scenes"]) == 2
