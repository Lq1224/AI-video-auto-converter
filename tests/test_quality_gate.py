from __future__ import annotations

import json
from pathlib import Path

from video_localizer.media import probe_video
from video_localizer.models import (
    ConsentMetadata,
    Profile,
    ProviderResult,
    Segment,
    Translation,
)
from video_localizer.quality_gate import evaluate_quality_standard


def _voice_profile() -> Profile:
    voice_id = "authorized-professional-voice"
    return Profile(
        provider="elevenlabs",
        provider_asset_id=voice_id,
        metadata={
            "voice_clone_type": "professional",
            "localization_mode": "profile_tts",
            "target_accent": "american_english_with_chinese_accent",
            "model_id": "eleven_multilingual_v2",
            "seed": 240727,
            "voice_settings": {
                "stability": 0.38,
                "similarity_boost": 1.0,
                "style": 0.15,
                "use_speaker_boost": True,
                "speed": 1.0,
            },
            "quality_standard": {
                "enabled": True,
                "name": "newest-reference-v1",
                "required_voice_asset_id": voice_id,
                "required_voice_provider": "elevenlabs-tts",
                "required_model_id": "eleven_multilingual_v2",
                "required_output_format": "mp3_44100_192",
                "required_seed": 240727,
                "required_voice_settings": {
                    "stability": 0.38,
                    "similarity_boost": 1.0,
                    "style": 0.15,
                    "use_speaker_boost": True,
                    "speed": 1.0,
                },
                "required_target_accent": "american_english_with_chinese_accent",
                "minimum_similarity_boost": 0.95,
                "require_continuity_context": True,
                "required_timeline_placement": "centered",
                "maximum_segment_tempo": 1.12,
                "maximum_added_silence_seconds": 1.75,
                "minimum_timing_budget_ratio": 0.82,
                "required_background_provider": "demucs",
                "required_background_model": "htdemucs",
                "required_background_gain_db": -3.5,
                "required_mix_loudness_lufs": -19.0,
                "required_mix_true_peak_dbfs": -1.5,
                "required_face_asset_id": "face.jpg",
                "required_face_provider": "wavespeed-video-face-swap",
                "required_lip_sync_provider": "wavespeed-sync3-lip-sync",
                "required_lip_sync_mode": "cut_off",
                "require_chunk_seam_smoothing": True,
                "maximum_duration_delta_seconds": 0.25,
            },
        },
        consent=ConsentMetadata(
            owner_id="voice-owner",
            owner_name="Voice Owner",
            consent_timestamp="2026-07-22T00:00:00Z",
            allowed_languages=["en"],
            allowed_usage=["localization", "voice_clone"],
            provider_asset_id=voice_id,
        ),
    )


def _face_profile() -> Profile:
    return Profile(
        provider="wavespeed",
        provider_asset_id="face.jpg",
        consent=ConsentMetadata(
            owner_id="face-owner",
            owner_name="Face Owner",
            consent_timestamp="2026-07-22T00:00:00Z",
            allowed_languages=["en"],
            allowed_usage=["localization", "face_render", "lip_sync"],
            provider_asset_id="face.jpg",
        ),
    )


def _translation() -> Translation:
    return Translation(
        source_language="zh",
        target_language="en",
        text="Hello there. Welcome back.",
        segments=[
            Segment(start=0.0, end=0.5, text="Hello there."),
            Segment(start=0.5, end=1.0, text="Welcome back."),
        ],
        provider_metadata={
            "timing_word_budget": {
                "actual_words": 4,
                "target_words": 4,
                "translated_segments": 2,
                "expected_segments": 2,
                "over_budget_segments": [],
                "over_budget": False,
            }
        },
    )


def _voice_result() -> ProviderResult:
    return ProviderResult(
        provider="elevenlabs-tts",
        metadata={
            "voice_asset_id": "authorized-professional-voice",
            "model": "eleven_multilingual_v2",
            "output_format": "mp3_44100_192",
            "seed": 240727,
            "timeline_alignment": {
                "continuity_context": True,
                "placement": "centered",
                "segments": [
                    {
                        "speech_start": 0.0,
                        "speech_end": 0.5,
                        "required_tempo": 1.0,
                    },
                    {
                        "speech_start": 0.5,
                        "speech_end": 1.0,
                        "required_tempo": 1.0,
                    },
                ]
            },
        },
    )


def _completed_result(provider: str) -> ProviderResult:
    return ProviderResult(
        provider=provider,
        metadata={"result_details": {"status": "completed"}},
    )


def _background_result() -> dict:
    return {
        "preserved": True,
        "separation": {"provider": "demucs", "model": "htdemucs"},
        "mix": {
            "background_gain_db": -3.5,
            "target_loudness_lufs": -19.0,
            "target_true_peak_dbfs": -1.5,
        },
    }


def _lip_sync_result(*, status: str = "completed") -> ProviderResult:
    return ProviderResult(
        provider="wavespeed-sync3-lip-sync",
        metadata={
            "sync_mode": "cut_off",
            "result_details": {"status": status},
        },
    )


def _write_subtitles(path: Path, translation: Translation) -> ProviderResult:
    payload = {
        "provider": "openai-translation-segments",
        "target_language": "en",
        "timeline_aligned_to_voice": True,
        "segments": [
            {"start": 0.0, "end": 0.5, "text": translation.segments[0].text},
            {"start": 0.5, "end": 1.0, "text": translation.segments[1].text},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return ProviderResult(
        provider="openai-translation-segments",
        metadata={"timeline_aligned_to_voice": True},
    )


def test_newest_quality_gate_passes_complete_cloned_voice_pipeline(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    translation = _translation()
    subtitles_json = tmp_path / "subtitles.json"
    subtitle_result = _write_subtitles(subtitles_json, translation)

    result = evaluate_quality_standard(
        voice_profile=_voice_profile(),
        face_profile=_face_profile(),
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=_voice_result(),
        render_result=_completed_result("wavespeed-video-face-swap"),
        lip_sync_result=_lip_sync_result(),
        background_result=_background_result(),
        subtitles_json=subtitles_json,
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="burn",
    )

    assert result["enabled"] is True
    assert result["passed"] is True
    assert result["failures"] == []


def test_newest_quality_gate_accepts_continuous_voice_and_subtitles(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    translation = _translation()
    subtitles_json = tmp_path / "subtitles.json"
    subtitle_result = _write_subtitles(subtitles_json, translation)
    subtitle_payload = json.loads(subtitles_json.read_text(encoding="utf-8"))
    subtitle_payload.update(
        {
            "alignment_mode": "continuous",
            "voice_duration_seconds": 1.0,
        }
    )
    subtitles_json.write_text(json.dumps(subtitle_payload), encoding="utf-8")
    subtitle_result.metadata.update(
        {
            "alignment_mode": "continuous",
            "voice_duration_seconds": 1.0,
        }
    )
    voice_profile = _voice_profile()
    quality_standard = voice_profile.metadata["quality_standard"]
    quality_standard["required_narration_timing"] = "continuous"
    quality_standard["require_full_source_content_coverage"] = True
    translation.provider_metadata["continuous_content_coverage"] = {
        "passed": True,
        "coverage_ratio": 1.0,
        "source_segments": 2,
        "protected_tokens": [],
        "repair_attempts": 0,
    }
    voice_result = _voice_result()
    voice_result.metadata.pop("timeline_alignment")
    voice_result.metadata["natural_pacing"] = {
        "enabled": True,
        "target_timeline_seconds": 1.0,
    }
    voice_result.metadata["measured_duration_seconds"] = 1.0

    result = evaluate_quality_standard(
        voice_profile=voice_profile,
        face_profile=_face_profile(),
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=voice_result,
        render_result=_completed_result("wavespeed-video-face-swap"),
        lip_sync_result=_lip_sync_result(),
        background_result=_background_result(),
        subtitles_json=subtitles_json,
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="burn",
    )

    assert result["passed"] is True
    assert result["failures"] == []
    assert any(
        check["name"] == "continuous_natural_voice" and check["passed"]
        for check in result["checks"]
    )
    assert any(
        check["name"] == "full_source_content_coverage" and check["passed"]
        for check in result["checks"]
    )

    translation.provider_metadata.pop("continuous_content_coverage")
    blocked = evaluate_quality_standard(
        voice_profile=voice_profile,
        face_profile=_face_profile(),
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=voice_result,
        render_result=_completed_result("wavespeed-video-face-swap"),
        lip_sync_result=_lip_sync_result(),
        background_result=_background_result(),
        subtitles_json=subtitles_json,
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="burn",
    )
    assert "full_source_content_coverage" in blocked["failures"]


def test_newest_quality_gate_blocks_wrong_voice_subtitles_and_failed_lip_sync(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    translation = _translation()
    subtitles_json = tmp_path / "subtitles.json"
    subtitle_result = _write_subtitles(subtitles_json, translation)
    subtitle_payload = json.loads(subtitles_json.read_text(encoding="utf-8"))
    subtitle_payload["segments"][1]["text"] = "Different words."
    subtitles_json.write_text(json.dumps(subtitle_payload), encoding="utf-8")
    voice_result = _voice_result()
    voice_result.metadata["voice_asset_id"] = "wrong-voice"

    result = evaluate_quality_standard(
        voice_profile=_voice_profile(),
        face_profile=_face_profile(),
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=voice_result,
        render_result=_completed_result("wavespeed-video-face-swap"),
        lip_sync_result=ProviderResult(
            provider="wavespeed-sync3-lip-sync",
            metadata={
                "sync_mode": "cut_off",
                "result_details": {"status": "failed"},
            },
        ),
        background_result=None,
        subtitles_json=subtitles_json,
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="soft",
    )

    assert result["passed"] is False
    assert "cloned_voice_used_for_generation" in result["failures"]
    assert "voice_matched_subtitles" in result["failures"]
    assert "background_music_preserved" in result["failures"]
    assert "completed_lip_sync" in result["failures"]


def test_newest_quality_gate_allows_explicit_lip_sync_failure_fallback(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    translation = _translation()
    subtitles_json = tmp_path / "subtitles.json"
    subtitle_result = _write_subtitles(subtitles_json, translation)
    fallback = ProviderResult(
        provider="wavespeed-sync3-lip-sync",
        metadata={
            "status": "skipped_after_provider_failure",
            "fallback_applied": True,
            "failure_policy": "skip",
            "error": "WaveSpeed Sync 3 failed with code 1406",
        },
    )

    result = evaluate_quality_standard(
        voice_profile=_voice_profile(),
        face_profile=_face_profile(),
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=_voice_result(),
        render_result=_completed_result("wavespeed-video-face-swap"),
        lip_sync_result=fallback,
        background_result=_background_result(),
        subtitles_json=subtitles_json,
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="burn",
        allow_lip_sync_failure_fallback=True,
    )

    assert result["passed"] is True
    assert result["degraded"] is True
    assert result["failures"] == []
    assert result["warnings"] == ["completed_lip_sync"]
    assert any(
        check["name"] == "approved_lip_sync_fallback" and check["passed"]
        for check in result["checks"]
    )


def test_newest_quality_gate_warns_when_one_selective_scene_falls_back(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    translation = _translation()
    subtitles_json = tmp_path / "subtitles.json"
    subtitle_result = _write_subtitles(subtitles_json, translation)
    completed_scene = _lip_sync_result().model_dump(mode="json")
    selective_result = ProviderResult(
        provider="wavespeed-sync3-lip-sync",
        metadata={
            "selective": True,
            "chunked": False,
            "sync_mode": "cut_off",
            "scenes": [
                {"index": 1, "status": "synced"},
                {"index": 2, "status": "skipped_face_detection"},
                {"index": 3, "status": "skipped_provider_failure"},
            ],
            "chunks": [completed_scene],
            "provider_failed_scenes": [
                {"index": 3, "error": "provider rejected this scene"}
            ],
            "synced_seconds": 0.5,
            "skipped_seconds": 0.5,
        },
    )

    result = evaluate_quality_standard(
        voice_profile=_voice_profile(),
        face_profile=_face_profile(),
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=_voice_result(),
        render_result=_completed_result("wavespeed-video-face-swap"),
        lip_sync_result=selective_result,
        background_result=_background_result(),
        subtitles_json=subtitles_json,
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="burn",
        allow_lip_sync_failure_fallback=True,
    )

    assert result["passed"] is True
    assert result["failures"] == []
    assert result["warnings"] == ["selective_lip_sync_provider_failures"]
    assert any(
        check["name"] == "selective_lip_sync_scene_routing" and check["passed"]
        for check in result["checks"]
    )


def test_newest_quality_gate_blocks_changed_reference_voice_configuration(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    translation = _translation()
    subtitles_json = tmp_path / "subtitles.json"
    subtitle_result = _write_subtitles(subtitles_json, translation)
    voice_profile = _voice_profile()
    voice_profile.metadata["voice_settings"]["stability"] = 0.75

    result = evaluate_quality_standard(
        voice_profile=voice_profile,
        face_profile=_face_profile(),
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=_voice_result(),
        render_result=_completed_result("wavespeed-video-face-swap"),
        lip_sync_result=_lip_sync_result(),
        background_result=_background_result(),
        subtitles_json=subtitles_json,
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="burn",
    )

    assert result["passed"] is False
    assert "newest_voice_configuration" in result["failures"]


def test_newest_quality_gate_best_effort_warns_for_noncritical_stages(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    translation = _translation()
    subtitles_json = tmp_path / "subtitles.json"
    subtitle_result = _write_subtitles(subtitles_json, translation)
    render_fallback = ProviderResult(
        provider="wavespeed-video-face-swap",
        metadata={
            "fallback_applied": True,
            "failure_policy": "best_effort",
            "error": "face render rejected",
        },
    )
    lip_fallback = ProviderResult(
        provider="wavespeed-sync3-lip-sync",
        metadata={
            "fallback_applied": True,
            "failure_policy": "skip",
            "error": "lip sync rejected",
        },
    )

    result = evaluate_quality_standard(
        voice_profile=_voice_profile(),
        face_profile=_face_profile(),
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=_voice_result(),
        render_result=render_fallback,
        lip_sync_result=lip_fallback,
        background_result={
            "preserved": False,
            "fallback_applied": True,
            "error": "background separation failed",
        },
        subtitles_json=subtitles_json,
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="none",
        allow_lip_sync_failure_fallback=True,
        allow_best_effort_quality_fallback=True,
    )

    assert result["passed"] is True
    assert result["failures"] == []
    assert result["best_effort_allowed"] is True
    assert {
        "voice_matched_subtitles",
        "background_music_preserved",
        "standard_face_render",
        "completed_lip_sync",
    }.issubset(result["warnings"])


def test_newest_quality_gate_best_effort_still_blocks_wrong_cloned_voice(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    translation = _translation()
    subtitles_json = tmp_path / "subtitles.json"
    subtitle_result = _write_subtitles(subtitles_json, translation)
    wrong_voice = _voice_result()
    wrong_voice.metadata["voice_asset_id"] = "wrong-voice"

    result = evaluate_quality_standard(
        voice_profile=_voice_profile(),
        face_profile=_face_profile(),
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=wrong_voice,
        render_result=_completed_result("wavespeed-video-face-swap"),
        lip_sync_result=_lip_sync_result(),
        background_result=_background_result(),
        subtitles_json=subtitles_json,
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="burn",
        allow_best_effort_quality_fallback=True,
    )

    assert result["passed"] is False
    assert result["failures"] == ["cloned_voice_used_for_generation"]


def test_quality_gate_is_opt_in_for_nonstandard_profiles(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    voice_profile = _voice_profile()
    voice_profile.metadata.pop("quality_standard")

    result = evaluate_quality_standard(
        voice_profile=voice_profile,
        face_profile=_face_profile(),
        translation=_translation(),
        subtitle_result=ProviderResult(provider="mock"),
        voice_result=ProviderResult(provider="mock"),
        render_result=ProviderResult(provider="mock"),
        lip_sync_result=None,
        background_result=None,
        subtitles_json=tmp_path / "missing.json",
        source_media_info=probe_video(fixture_video),
        final_video=fixture_video,
        subtitle_mode="soft",
    )

    assert result == {
        "enabled": False,
        "passed": True,
        "standard": "not-configured",
        "checks": [],
        "failures": [],
    }
