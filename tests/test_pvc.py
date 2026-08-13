from __future__ import annotations

import base64
import json
from pathlib import Path

from typer.testing import CliRunner

from video_localizer.clone_voice import _update_profiles
from video_localizer.models import (
    ConsentMetadata,
    Profile,
    ProviderResult,
    Segment,
    Transcript,
    Translation,
)
from video_localizer.pipeline import (
    _generate_subtitles,
    _retime_subtitles_to_voice,
    _uses_profile_tts,
)
from video_localizer.profiles import load_profiles
from video_localizer.provider_factory import ProviderBundle
from video_localizer.providers.mock import (
    MockFaceRenderer,
    MockTranscriber,
    MockTranslator,
    MockVoiceGenerator,
)
from video_localizer.pvc import PvcSampleState, _decode_captcha, _update_separation, app


def _profile(metadata: dict | None = None) -> Profile:
    return Profile(
        provider="elevenlabs",
        provider_asset_id="voice-123",
        metadata=metadata or {},
        consent=ConsentMetadata(
            owner_id="owner-123",
            owner_name="Owner",
            consent_timestamp="2026-07-15T00:00:00Z",
            allowed_languages=["en"],
            allowed_usage=["localization", "voice_clone"],
            provider_asset_id="voice-123",
        ),
    )


def test_professional_profile_uses_profile_tts() -> None:
    assert _uses_profile_tts(_profile({"voice_clone_type": "professional"}))
    assert not _uses_profile_tts(_profile())


def test_activate_metadata_is_written_to_profiles(tmp_path: Path) -> None:
    profiles_path = tmp_path / "profiles.yaml"
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"audio")
    state_path = tmp_path / "state.json"

    _update_profiles(
        profiles_path=profiles_path,
        profile="target_voice",
        voice_id="pvc-123",
        sample_paths=[sample],
        owner_name="Owner",
        owner_id="owner-123",
        clone_type="professional",
        model_id="eleven_multilingual_v2",
        state_path=state_path,
    )

    profile = load_profiles(profiles_path).voice_profiles["target_voice"]
    assert profile.provider_asset_id == "pvc-123"
    assert profile.metadata["voice_clone_type"] == "professional"
    assert profile.metadata["localization_mode"] == "profile_tts"
    assert profile.metadata["model_id"] == "eleven_multilingual_v2"
    assert profile.metadata["sample_paths"] == [str(sample)]


def test_captcha_decoder_accepts_base64_json_string() -> None:
    png = b"\x89PNG\r\n\x1a\ncontent"
    encoded = base64.b64encode(png).decode("ascii")

    assert _decode_captcha(f'"{encoded}"'.encode()) == png


def test_separation_state_accepts_https_fallback_payload() -> None:
    sample = PvcSampleState(sample_id="sample-123")

    status = _update_separation(
        sample,
        {
            "status": "completed",
            "selected_speaker_ids": [],
            "speakers": {
                "speaker_0": {"speaker_id": "speaker_0", "duration_secs": 120.5},
                "speaker_1": {"speaker_id": "speaker_1", "duration_secs": 0},
            },
        },
    )

    assert status == "completed"
    assert sample.speakers == {"speaker_0": 120.5, "speaker_1": 0.0}


def test_create_requires_explicit_consent(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        ["create", "--profile", "test", "--state-dir", str(tmp_path)],
    )

    assert result.exit_code != 0
    assert "--confirm-consent" in result.output


async def test_professional_profile_can_bypass_dubbing_subtitle_provider(
    tmp_path: Path,
) -> None:
    class UnexpectedSubtitleGenerator:
        name = "unexpected"

        async def generate(self, **kwargs):
            raise AssertionError("The dubbing subtitle provider should have been bypassed")

    providers = ProviderBundle(
        transcriber=MockTranscriber(),
        translator=MockTranslator(),
        voice_generator=MockVoiceGenerator(),
        face_renderer=MockFaceRenderer(),
        subtitle_generator=UnexpectedSubtitleGenerator(),
    )
    transcript = Transcript(
        language="zh",
        text="source",
        segments=[Segment(start=0, end=1, text="source")],
    )
    translation = Translation(
        source_language="zh",
        target_language="en",
        text="Hello",
        segments=[Segment(start=0, end=1, text="Hello")],
    )

    result = await _generate_subtitles(
        providers=providers,
        transcript=transcript,
        translation=translation,
        target_language="en",
        audio_path=tmp_path / "source.wav",
        srt_path=tmp_path / "subtitles.srt",
        vtt_path=tmp_path / "subtitles.vtt",
        json_path=tmp_path / "subtitles.json",
        job_id="job-123",
        prefer_translation_segments=True,
    )

    assert result.provider == "openai-translation-segments"
    assert "Hello" in (tmp_path / "subtitles.srt").read_text(encoding="utf-8-sig")


def test_scene_timed_voice_retimes_subtitles_to_actual_speech(tmp_path: Path) -> None:
    translation = Translation(
        source_language="zh",
        target_language="en",
        text="First line. Second line.",
        segments=[
            Segment(start=0.0, end=2.0, text="First line."),
            Segment(start=2.0, end=5.0, text="Second line."),
        ],
    )
    voice_result = ProviderResult(
        provider="elevenlabs",
        metadata={
            "timeline_alignment": {
                "segments": [
                    {"speech_start": 0.25, "speech_end": 1.75},
                    {"speech_start": 2.5, "speech_end": 4.5},
                ]
            }
        },
    )
    subtitle_result = ProviderResult(provider="openai-translation-segments")
    srt_path = tmp_path / "subtitles.srt"
    vtt_path = tmp_path / "subtitles.vtt"
    json_path = tmp_path / "subtitles.json"

    _retime_subtitles_to_voice(
        translation=translation,
        voice_result=voice_result,
        subtitle_result=subtitle_result,
        srt_path=srt_path,
        vtt_path=vtt_path,
        json_path=json_path,
    )

    srt = srt_path.read_text(encoding="utf-8-sig")
    assert "00:00:00,250 --> 00:00:01,750" in srt
    assert "00:00:02,500 --> 00:00:04,500" in srt
    assert subtitle_result.metadata["timeline_aligned_to_voice"] is True


def test_continuous_voice_distributes_subtitles_across_measured_narration(
    tmp_path: Path,
    monkeypatch,
) -> None:
    translation = Translation(
        source_language="zh",
        target_language="en",
        text="A short thought. This thought contains several more words.",
        segments=[
            Segment(start=4.0, end=6.0, text="A short thought."),
            Segment(
                start=10.0,
                end=14.0,
                text="This thought contains several more words.",
            ),
        ],
    )
    voice_path = tmp_path / "voice.wav"
    voice_path.write_bytes(b"voice")
    voice_result = ProviderResult(
        provider="elevenlabs",
        path=voice_path,
        metadata={"natural_pacing": {"enabled": True}},
    )
    subtitle_result = ProviderResult(provider="openai-translation-segments")
    srt_path = tmp_path / "subtitles.srt"
    vtt_path = tmp_path / "subtitles.vtt"
    json_path = tmp_path / "subtitles.json"
    monkeypatch.setattr("video_localizer.pipeline.media_duration", lambda _: 8.0)

    _retime_subtitles_to_voice(
        translation=translation,
        voice_result=voice_result,
        subtitle_result=subtitle_result,
        srt_path=srt_path,
        vtt_path=vtt_path,
        json_path=json_path,
    )

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["alignment_mode"] == "continuous"
    assert payload["segments"][0]["start"] == 0.0
    assert payload["segments"][-1]["end"] == 8.0
    assert payload["segments"][0]["start"] != translation.segments[0].start
    assert subtitle_result.metadata["alignment_mode"] == "continuous"
