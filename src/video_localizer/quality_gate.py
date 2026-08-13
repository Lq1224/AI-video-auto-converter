from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from video_localizer.media import probe_video
from video_localizer.languages import normalize_target_language
from video_localizer.models import Profile, ProviderResult, Translation
from video_localizer.text_metrics import speech_unit_count


def evaluate_quality_standard(
    *,
    voice_profile: Profile,
    face_profile: Profile,
    translation: Translation,
    subtitle_result: ProviderResult,
    voice_result: ProviderResult,
    render_result: ProviderResult,
    lip_sync_result: ProviderResult | None,
    background_result: dict[str, Any] | None,
    subtitles_json: Path,
    source_media_info: dict[str, Any],
    final_video: Path,
    subtitle_mode: str,
    project_root: Path | None = None,
    allow_lip_sync_failure_fallback: bool = False,
    allow_best_effort_quality_fallback: bool = False,
) -> dict[str, Any]:
    """Evaluate the profile's opt-in quality standard before publishing an output."""
    standard = voice_profile.metadata.get("quality_standard")
    if not isinstance(standard, dict) or not standard.get("enabled", False):
        return {
            "enabled": False,
            "passed": True,
            "standard": "not-configured",
            "checks": [],
            "failures": [],
        }

    checks: list[dict[str, Any]] = []

    def add(
        name: str,
        passed: bool,
        details: Any,
        *,
        blocking: bool = True,
    ) -> None:
        check = {"name": name, "passed": bool(passed), "details": details}
        if not blocking:
            check["blocking"] = False
        checks.append(check)

    reference_manifest = standard.get("reference_manifest")
    reference_video_sha256 = str(standard.get("reference_video_sha256") or "").lower()
    if reference_manifest:
        manifest_path = Path(str(reference_manifest))
        if not manifest_path.is_absolute():
            manifest_path = (project_root or Path.cwd()) / manifest_path
        manifest_problems: list[str] = []
        manifest_payload: dict[str, Any] = {}
        try:
            loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_manifest, dict):
                manifest_payload = loaded_manifest
            else:
                manifest_problems.append("reference manifest is not an object")
        except (OSError, json.JSONDecodeError) as exc:
            manifest_problems.append(f"reference manifest could not be read: {exc}")
        manifest_reference = manifest_payload.get("reference_video")
        manifest_sha256 = ""
        if isinstance(manifest_reference, dict):
            manifest_sha256 = str(manifest_reference.get("sha256") or "").lower()
        else:
            manifest_problems.append("reference_video is missing")
        if reference_video_sha256 and manifest_sha256 != reference_video_sha256:
            manifest_problems.append("reference video fingerprint differs from the profile lock")
        if str(manifest_payload.get("name") or "") != "newest":
            manifest_problems.append("reference manifest is not named newest")
        add(
            "newest_reference_manifest",
            not manifest_problems,
            {
                "path": str(manifest_path),
                "reference_video_sha256": manifest_sha256,
                "expected_video_sha256": reference_video_sha256,
                "problems": manifest_problems,
            },
        )

    required_voice_id = str(
        standard.get("required_voice_asset_id") or voice_profile.provider_asset_id or ""
    )
    english_target = normalize_target_language(translation.target_language) in {"en", "en-us"}
    required_accent = (
        str(
            standard.get("required_target_accent")
            or "american_english_with_chinese_accent"
        )
        if english_target
        else None
    )
    consent_voice_id = str(voice_profile.consent.provider_asset_id or "")
    professional_profile = (
        voice_profile.provider == "elevenlabs"
        and voice_profile.metadata.get("voice_clone_type") == "professional"
        and voice_profile.metadata.get("localization_mode") == "profile_tts"
        and bool(required_voice_id)
        and voice_profile.provider_asset_id == required_voice_id
        and consent_voice_id == required_voice_id
    )
    add(
        "professional_voice_profile",
        professional_profile,
        {
            "provider": voice_profile.provider,
            "clone_type": voice_profile.metadata.get("voice_clone_type"),
            "localization_mode": voice_profile.metadata.get("localization_mode"),
            "voice_asset_matches_standard": voice_profile.provider_asset_id
            == required_voice_id,
            "consent_asset_matches_standard": consent_voice_id == required_voice_id,
        },
    )

    voice_settings = voice_profile.metadata.get("voice_settings")
    if not isinstance(voice_settings, dict):
        voice_settings = {}
    minimum_similarity = float(standard.get("minimum_similarity_boost") or 0.95)
    voice_character_passed = (
        (not english_target or str(voice_profile.metadata.get("target_accent") or "") == required_accent)
        and float(voice_settings.get("similarity_boost") or 0) >= minimum_similarity
        and voice_settings.get("use_speaker_boost") is True
    )
    add(
        "cloned_voice_character",
        voice_character_passed,
        {
            "target_accent": voice_profile.metadata.get("target_accent"),
            "required_target_accent": required_accent,
            "target_language": translation.target_language,
            "similarity_boost": voice_settings.get("similarity_boost"),
            "minimum_similarity_boost": minimum_similarity,
            "speaker_boost": voice_settings.get("use_speaker_boost"),
        },
    )

    required_model = standard.get("required_model_id")
    required_output_format = standard.get("required_output_format")
    required_seed = standard.get("required_seed")
    required_voice_settings = standard.get("required_voice_settings")
    if any(
        value is not None
        for value in (
            required_model,
            required_output_format,
            required_seed,
            required_voice_settings,
        )
    ):
        reference_config_problems: list[str] = []
        profile_model = voice_profile.metadata.get("model_id")
        generated_model = voice_result.metadata.get("model")
        generated_output_format = voice_result.metadata.get("output_format")
        profile_seed = voice_profile.metadata.get("seed")
        generated_seed = voice_result.metadata.get("seed")
        if required_model is not None and (
            profile_model != required_model or generated_model != required_model
        ):
            reference_config_problems.append("ElevenLabs model differs from newest")
        if (
            required_output_format is not None
            and generated_output_format != required_output_format
        ):
            reference_config_problems.append("ElevenLabs output format differs from newest")
        if required_seed is not None and (
            not _values_match(profile_seed, required_seed)
            or not _values_match(generated_seed, required_seed)
        ):
            reference_config_problems.append("ElevenLabs seed differs from newest")
        setting_results: dict[str, dict[str, Any]] = {}
        if isinstance(required_voice_settings, dict):
            for key, required_value in required_voice_settings.items():
                actual_value = voice_settings.get(key)
                matched = _values_match(actual_value, required_value)
                setting_results[str(key)] = {
                    "actual": actual_value,
                    "required": required_value,
                    "matched": matched,
                }
                if not matched:
                    reference_config_problems.append(
                        f"voice setting {key} differs from newest"
                    )
        add(
            "newest_voice_configuration",
            not reference_config_problems,
            {
                "profile_model": profile_model,
                "generated_model": generated_model,
                "required_model": required_model,
                "generated_output_format": generated_output_format,
                "required_output_format": required_output_format,
                "profile_seed": profile_seed,
                "generated_seed": generated_seed,
                "required_seed": required_seed,
                "voice_settings": setting_results,
                "problems": reference_config_problems,
            },
        )

    required_voice_provider = str(
        standard.get("required_voice_provider") or "elevenlabs-tts"
    )
    generated_voice_id = str(voice_result.metadata.get("voice_asset_id") or "")
    add(
        "cloned_voice_used_for_generation",
        voice_result.provider == required_voice_provider
        and generated_voice_id == required_voice_id,
        {
            "provider": voice_result.provider,
            "required_provider": required_voice_provider,
            "voice_asset_matches_standard": generated_voice_id == required_voice_id,
        },
    )

    timing = voice_result.metadata.get("timeline_alignment")
    timing_segments = timing.get("segments") if isinstance(timing, dict) else None
    required_narration_timing = str(
        standard.get("required_narration_timing") or "scene_timed"
    ).strip().lower()
    continuous_narration = required_narration_timing == "continuous"
    maximum_tempo = float(standard.get("maximum_segment_tempo") or 1.12)
    timing_failures: list[str] = []
    max_required_tempo = 0.0
    max_added_silence = 0.0
    if not isinstance(timing_segments, list):
        timing_failures.append("timeline metadata is missing")
        timing_segments = []
    if len(timing_segments) != len(translation.segments):
        timing_failures.append(
            f"timeline has {len(timing_segments)} segments; translation has "
            f"{len(translation.segments)}"
        )
    if any(not segment.text.strip() for segment in translation.segments):
        timing_failures.append("one or more translated scene windows are empty")
    if standard.get("require_continuity_context") is True and (
        not isinstance(timing, dict) or timing.get("continuity_context") is not True
    ):
        timing_failures.append("cross-segment voice continuity context is not enabled")
    required_placement = standard.get("required_timeline_placement")
    if required_placement is not None and (
        not isinstance(timing, dict) or timing.get("placement") != required_placement
    ):
        timing_failures.append(
            f"timeline placement is not {required_placement}"
        )
    for index, (translated, item) in enumerate(
        zip(translation.segments, timing_segments),
        start=1,
    ):
        if not isinstance(item, dict):
            timing_failures.append(f"timeline segment {index} is invalid")
            continue
        try:
            speech_start = float(item["speech_start"])
            speech_end = float(item["speech_end"])
            required_tempo = float(item["required_tempo"])
        except (KeyError, TypeError, ValueError):
            timing_failures.append(f"timeline segment {index} lacks speech timing")
            continue
        max_required_tempo = max(max_required_tempo, required_tempo)
        if speech_end <= speech_start:
            timing_failures.append(f"timeline segment {index} has no positive duration")
        if speech_start < translated.start - 0.05 or speech_end > translated.end + 0.05:
            timing_failures.append(f"timeline segment {index} leaves its visual window")
        if required_tempo > maximum_tempo + 0.001:
            timing_failures.append(
                f"timeline segment {index} requires {required_tempo:.3f}x tempo"
            )
    for index in range(1, min(len(translation.segments), len(timing_segments))):
        previous = timing_segments[index - 1]
        current = timing_segments[index]
        if not isinstance(previous, dict) or not isinstance(current, dict):
            continue
        try:
            actual_gap = max(
                0.0,
                float(current["speech_start"]) - float(previous["speech_end"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        source_gap = max(
            0.0,
            float(translation.segments[index].start)
            - float(translation.segments[index - 1].end),
        )
        max_added_silence = max(max_added_silence, max(0.0, actual_gap - source_gap))
    maximum_added_silence = float(
        standard.get("maximum_added_silence_seconds") or 1.75
    )
    if max_added_silence > maximum_added_silence + 0.001:
        timing_failures.append(
            f"added silence reaches {max_added_silence:.3f}s; maximum is "
            f"{maximum_added_silence:.3f}s"
        )
    if continuous_narration:
        continuous_problems: list[str] = []
        natural_pacing = voice_result.metadata.get("natural_pacing")
        if isinstance(timing, dict):
            continuous_problems.append("scene-timed voice metadata is still present")
        if not isinstance(natural_pacing, dict) or natural_pacing.get("enabled") is not True:
            continuous_problems.append("continuous natural pacing metadata is missing")
        target_duration = float(
            (natural_pacing.get("target_timeline_seconds") or 0)
            if isinstance(natural_pacing, dict)
            else 0
        )
        measured_duration = float(
            voice_result.metadata.get("measured_duration_seconds") or 0
        )
        duration_ratio = (
            measured_duration / target_duration if target_duration > 0 else 0.0
        )
        minimum_duration_ratio = float(
            standard.get("minimum_continuous_duration_ratio") or 0.9
        )
        if target_duration <= 0 or duration_ratio < minimum_duration_ratio:
            continuous_problems.append(
                "continuous narration does not cover enough of the source speaking span"
            )
        add(
            "continuous_natural_voice",
            not continuous_problems,
            {
                "required_narration_timing": required_narration_timing,
                "scene_timed_metadata_present": isinstance(timing, dict),
                "natural_pacing": natural_pacing,
                "measured_duration_seconds": round(measured_duration, 3),
                "target_timeline_seconds": round(target_duration, 3),
                "duration_ratio": round(duration_ratio, 3),
                "minimum_duration_ratio": minimum_duration_ratio,
                "problems": continuous_problems,
            },
        )
        timing_segments = []
    else:
        add(
            "scene_timed_natural_voice",
            not timing_failures,
            {
                "translation_segments": len(translation.segments),
                "timeline_segments": len(timing_segments),
                "maximum_required_tempo": round(max_required_tempo, 3),
                "allowed_maximum_tempo": maximum_tempo,
                "maximum_added_silence_seconds": round(max_added_silence, 3),
                "allowed_added_silence_seconds": maximum_added_silence,
                "problems": timing_failures,
            },
        )

    timing_budget = translation.provider_metadata.get("timing_word_budget")
    target_words = 0
    if isinstance(timing_budget, dict):
        target_words = int(timing_budget.get("target_words") or 0)
    if target_words <= 0:
        target_words = sum(
            max(2, math.ceil(max(0.0, item.end - item.start) * 2.5))
            for item in translation.segments
        )
    actual_words = speech_unit_count(translation.text)
    content_ratio = actual_words / target_words if target_words else 1.0
    minimum_content_ratio = float(
        standard.get("minimum_timing_budget_ratio") or 0.82
    )
    coverage = translation.provider_metadata.get("continuous_content_coverage")
    coverage_passed = isinstance(coverage, dict) and coverage.get("passed") is True
    soft_minimum_content_ratio = (
        minimum_content_ratio * 0.98
        if standard.get("require_full_source_content_coverage") is True
        and coverage_passed
        else minimum_content_ratio
    )
    add(
        "full_detail_narration",
        target_words > 0
        and content_ratio + 0.0001 >= soft_minimum_content_ratio,
        {
            "actual_words": actual_words,
            "timing_word_budget": target_words,
            "ratio": round(content_ratio, 3),
            "minimum_ratio": minimum_content_ratio,
            "effective_minimum_ratio": round(soft_minimum_content_ratio, 3),
            "full_content_audit_passed": coverage_passed,
        },
    )
    if standard.get("require_full_source_content_coverage") is True:
        add(
            "full_source_content_coverage",
            coverage_passed,
            coverage
            if isinstance(coverage, dict)
            else {
                "passed": False,
                "problems": ["source-content coverage audit metadata is missing"],
            },
        )

    subtitle_problems: list[str] = []
    subtitle_segments: list[Any] = []
    subtitle_payload: dict[str, Any] = {}
    try:
        loaded = json.loads(subtitles_json.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            subtitle_payload = loaded
        else:
            subtitle_problems.append("subtitle JSON is not an object")
    except (OSError, json.JSONDecodeError) as exc:
        subtitle_problems.append(f"subtitle JSON could not be read: {exc}")
    raw_subtitle_segments = subtitle_payload.get("segments")
    if isinstance(raw_subtitle_segments, list):
        subtitle_segments = raw_subtitle_segments
    else:
        subtitle_problems.append("subtitle segments are missing")
    if not subtitle_result.metadata.get("timeline_aligned_to_voice"):
        subtitle_problems.append("subtitle provider result is not marked voice-aligned")
    if not subtitle_payload.get("timeline_aligned_to_voice"):
        subtitle_problems.append("subtitle artifact is not marked voice-aligned")
    if len(subtitle_segments) != len(translation.segments):
        subtitle_problems.append(
            f"subtitle has {len(subtitle_segments)} segments; translation has "
            f"{len(translation.segments)}"
        )
    if continuous_narration:
        if subtitle_result.metadata.get("alignment_mode") != "continuous":
            subtitle_problems.append("subtitle provider result is not continuously aligned")
        if subtitle_payload.get("alignment_mode") != "continuous":
            subtitle_problems.append("subtitle artifact is not continuously aligned")
        previous_end = 0.0
        for index, (translated, subtitle) in enumerate(
            zip(translation.segments, subtitle_segments),
            start=1,
        ):
            if not isinstance(subtitle, dict):
                subtitle_problems.append(f"subtitle segment {index} is invalid")
                continue
            if " ".join(str(subtitle.get("text") or "").split()) != " ".join(
                translated.text.split()
            ):
                subtitle_problems.append(f"subtitle text {index} differs from narration")
            try:
                start = float(subtitle["start"])
                end = float(subtitle["end"])
            except (KeyError, TypeError, ValueError):
                subtitle_problems.append(f"subtitle timing {index} is invalid")
                continue
            if end <= start or start + 0.02 < previous_end:
                subtitle_problems.append(f"subtitle timing {index} is not continuous")
            previous_end = end
        expected_duration = float(
            subtitle_result.metadata.get("voice_duration_seconds") or 0
        )
        if subtitle_segments and expected_duration > 0:
            try:
                final_subtitle_end = float(subtitle_segments[-1]["end"])
            except (KeyError, TypeError, ValueError):
                final_subtitle_end = 0.0
            if abs(final_subtitle_end - expected_duration) > 0.05:
                subtitle_problems.append(
                    "continuous subtitles do not cover the measured voice duration"
                )
    else:
        for index, (translated, subtitle, item) in enumerate(
            zip(translation.segments, subtitle_segments, timing_segments),
            start=1,
        ):
            if not isinstance(subtitle, dict) or not isinstance(item, dict):
                subtitle_problems.append(f"subtitle segment {index} is invalid")
                continue
            if " ".join(str(subtitle.get("text") or "").split()) != " ".join(
                translated.text.split()
            ):
                subtitle_problems.append(f"subtitle text {index} differs from narration")
            try:
                start_delta = abs(float(subtitle["start"]) - float(item["speech_start"]))
                end_delta = abs(float(subtitle["end"]) - float(item["speech_end"]))
            except (KeyError, TypeError, ValueError):
                subtitle_problems.append(f"subtitle timing {index} is invalid")
                continue
            if start_delta > 0.02 or end_delta > 0.02:
                subtitle_problems.append(f"subtitle timing {index} differs from narration")
    add(
        "voice_matched_subtitles",
        subtitle_mode == "burn" and not subtitle_problems,
        {
            "subtitle_mode": subtitle_mode,
            "segments": len(subtitle_segments),
            "problems": subtitle_problems,
        },
    )

    background_problems: list[str] = []
    separation = background_result.get("separation") if background_result else None
    mix = background_result.get("mix") if background_result else None
    if not background_result or background_result.get("preserved") is not True:
        background_problems.append("background music is not marked preserved")
    required_background_provider = standard.get("required_background_provider")
    required_background_model = standard.get("required_background_model")
    if required_background_provider is not None and (
        not isinstance(separation, dict)
        or separation.get("provider") != required_background_provider
    ):
        background_problems.append("background separation provider differs from newest")
    if required_background_model is not None and (
        not isinstance(separation, dict)
        or separation.get("model") != required_background_model
    ):
        background_problems.append("background separation model differs from newest")
    required_mix_values = {
        "background_gain_db": standard.get("required_background_gain_db"),
        "target_loudness_lufs": standard.get("required_mix_loudness_lufs"),
        "target_true_peak_dbfs": standard.get("required_mix_true_peak_dbfs"),
    }
    for key, required_value in required_mix_values.items():
        if required_value is not None and (
            not isinstance(mix, dict)
            or not _values_match(mix.get(key), required_value)
        ):
            background_problems.append(f"background mix {key} differs from newest")
    add(
        "background_music_preserved",
        not background_problems,
        {
            "preserved": bool(
                background_result and background_result.get("preserved") is True
            ),
            "separation": separation,
            "mix": mix,
            "problems": background_problems,
        },
    )

    required_face_provider = str(
        standard.get("required_face_provider") or "wavespeed-video-face-swap"
    )
    required_face_asset = str(
        standard.get("required_face_asset_id") or face_profile.provider_asset_id or ""
    )
    render_completed = _provider_result_completed(render_result)
    add(
        "standard_face_render",
        render_result.provider == required_face_provider
        and face_profile.provider_asset_id == required_face_asset
        and render_completed,
        {
            "provider": render_result.provider,
            "required_provider": required_face_provider,
            "face_asset_matches_standard": face_profile.provider_asset_id
            == required_face_asset,
            "provider_task_completed": render_completed,
        },
    )

    required_lip_sync_provider = str(
        standard.get("required_lip_sync_provider") or "wavespeed-sync3-lip-sync"
    )
    lip_sync_completed = bool(
        lip_sync_result and _provider_result_completed(lip_sync_result)
    )
    required_lip_sync_mode = standard.get("required_lip_sync_mode")
    actual_lip_sync_modes = _lip_sync_modes(lip_sync_result)
    lip_sync_mode_passed = (
        required_lip_sync_mode is None
        or actual_lip_sync_modes == {str(required_lip_sync_mode)}
    )
    lip_sync_fallback_applied = bool(
        allow_lip_sync_failure_fallback
        and lip_sync_result
        and lip_sync_result.provider == required_lip_sync_provider
        and lip_sync_result.metadata.get("fallback_applied") is True
        and lip_sync_result.metadata.get("failure_policy") == "skip"
        and lip_sync_result.metadata.get("error")
    )
    add(
        "completed_lip_sync",
        bool(
            lip_sync_result
            and lip_sync_result.provider == required_lip_sync_provider
            and lip_sync_completed
            and lip_sync_mode_passed
        ),
        {
            "provider": lip_sync_result.provider if lip_sync_result else None,
            "required_provider": required_lip_sync_provider,
            "provider_task_completed": lip_sync_completed,
            "sync_modes": sorted(actual_lip_sync_modes),
            "required_sync_mode": required_lip_sync_mode,
            "fallback_applied": lip_sync_fallback_applied,
        },
        blocking=not lip_sync_fallback_applied,
    )
    if lip_sync_fallback_applied:
        add(
            "approved_lip_sync_fallback",
            True,
            {
                "policy": "skip",
                "reason": lip_sync_result.metadata.get("error"),
                "published_without_generated_lip_sync": True,
            },
        )

    lip_metadata = lip_sync_result.metadata if lip_sync_result else {}
    if lip_metadata.get("selective") is True:
        selective_scenes = lip_metadata.get("scenes")
        if not isinstance(selective_scenes, list):
            selective_scenes = []
        synced_scenes = [
            scene
            for scene in selective_scenes
            if isinstance(scene, dict) and scene.get("status") == "synced"
        ]
        face_skipped_scenes = [
            scene
            for scene in selective_scenes
            if isinstance(scene, dict)
            and scene.get("status") == "skipped_face_detection"
        ]
        provider_failed_scenes = lip_metadata.get("provider_failed_scenes")
        if not isinstance(provider_failed_scenes, list):
            provider_failed_scenes = []
        add(
            "selective_lip_sync_scene_routing",
            bool(selective_scenes),
            {
                "scene_count": len(selective_scenes),
                "synced_scene_count": len(synced_scenes),
                "face_skipped_scene_count": len(face_skipped_scenes),
                "provider_failed_scene_count": len(provider_failed_scenes),
                "synced_seconds": lip_metadata.get("synced_seconds"),
                "skipped_seconds": lip_metadata.get("skipped_seconds"),
            },
        )
        if provider_failed_scenes:
            add(
                "selective_lip_sync_provider_failures",
                False,
                {
                    "failed_scenes": provider_failed_scenes,
                    "fallback": "original scene motion retained",
                },
                blocking=False,
            )

    if standard.get("require_chunk_seam_smoothing") is True:
        chunked = lip_metadata.get("chunked") is True
        seam_smoothing = lip_metadata.get("seam_smoothing")
        smoothing_passed = not chunked or (
            isinstance(seam_smoothing, dict)
            and seam_smoothing.get("applied") is True
        )
        add(
            "smooth_generated_seams",
            smoothing_passed,
            {
                "chunked": chunked,
                "seam_smoothing": seam_smoothing,
                "single_pass_reference": not chunked,
            },
        )

    final_problems: list[str] = []
    final_info: dict[str, Any] = {}
    try:
        final_info = probe_video(final_video)
    except Exception as exc:
        final_problems.append(f"final media probe failed: {exc}")
    source_duration = _format_duration(source_media_info)
    final_duration = _format_duration(final_info)
    maximum_duration_delta = float(
        standard.get("maximum_duration_delta_seconds") or 0.25
    )
    if source_duration <= 0 or final_duration <= 0:
        final_problems.append("source or final duration is unavailable")
    elif abs(source_duration - final_duration) > maximum_duration_delta:
        final_problems.append(
            f"final duration differs by {abs(source_duration - final_duration):.3f}s"
        )
    source_video_stream = _first_stream(source_media_info, "video")
    final_video_stream = _first_stream(final_info, "video")
    final_audio_stream = _first_stream(final_info, "audio")
    if not final_video_stream:
        final_problems.append("final video stream is missing")
    if not final_audio_stream:
        final_problems.append("final audio stream is missing")
    if source_video_stream and final_video_stream:
        source_size = (
            int(source_video_stream.get("width") or 0),
            int(source_video_stream.get("height") or 0),
        )
        final_size = (
            int(final_video_stream.get("width") or 0),
            int(final_video_stream.get("height") or 0),
        )
        if source_size != final_size:
            final_problems.append(
                f"final resolution {final_size} differs from source {source_size}"
            )
    add(
        "valid_final_media",
        final_video.exists() and not final_problems,
        {
            "source_duration": round(source_duration, 3),
            "final_duration": round(final_duration, 3),
            "maximum_duration_delta": maximum_duration_delta,
            "video_codec": final_video_stream.get("codec_name")
            if final_video_stream
            else None,
            "audio_codec": final_audio_stream.get("codec_name")
            if final_audio_stream
            else None,
            "problems": final_problems,
        },
    )

    if allow_best_effort_quality_fallback:
        critical_checks = {
            "newest_reference_manifest",
            "professional_voice_profile",
            "cloned_voice_character",
            "newest_voice_configuration",
            "cloned_voice_used_for_generation",
            "valid_final_media",
        }
        for check in checks:
            if not check["passed"] and check["name"] not in critical_checks:
                check["blocking"] = False

    failures = [
        check["name"]
        for check in checks
        if not check["passed"] and check.get("blocking", True)
    ]
    warnings = [
        check["name"]
        for check in checks
        if not check["passed"] and not check.get("blocking", True)
    ]
    return {
        "enabled": True,
        "passed": not failures,
        "standard": str(standard.get("name") or "newest"),
        "reference": {
            "manifest": str(reference_manifest or ""),
            "video_sha256": reference_video_sha256,
        },
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
        "degraded": bool(warnings),
        "best_effort_allowed": allow_best_effort_quality_fallback,
    }


def _provider_result_completed(result: ProviderResult) -> bool:
    metadata = result.metadata
    if metadata.get("fallback_applied") is True:
        return False
    chunks = metadata.get("chunks")
    if isinstance(chunks, list) and chunks:
        return all(
            isinstance(chunk, dict)
            and isinstance(chunk.get("metadata"), dict)
            and _status_completed(chunk["metadata"])
            for chunk in chunks
        )
    return _status_completed(metadata)


def _status_completed(metadata: dict[str, Any]) -> bool:
    details = metadata.get("result_details")
    if isinstance(details, dict):
        return str(details.get("status") or "").lower() == "completed"
    # Providers without asynchronous task metadata are treated as complete when
    # their result exists; the required real providers above do expose statuses.
    return not any(key in metadata for key in ("task_id", "chunks"))


def _lip_sync_modes(result: ProviderResult | None) -> set[str]:
    if result is None:
        return set()
    direct_mode = result.metadata.get("sync_mode")
    if direct_mode:
        return {str(direct_mode)}
    modes: set[str] = set()
    chunks = result.metadata.get("chunks")
    if isinstance(chunks, list):
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            metadata = chunk.get("metadata")
            if isinstance(metadata, dict) and metadata.get("sync_mode"):
                modes.add(str(metadata["sync_mode"]))
    return modes


def _values_match(actual: Any, required: Any) -> bool:
    if isinstance(required, bool):
        return actual is required
    if isinstance(required, (int, float)) and not isinstance(required, bool):
        try:
            return math.isclose(float(actual), float(required), abs_tol=0.0001)
        except (TypeError, ValueError):
            return False
    return actual == required


def _format_duration(info: dict[str, Any]) -> float:
    try:
        return float(info.get("format", {}).get("duration") or 0)
    except (TypeError, ValueError):
        return 0.0


def _first_stream(info: dict[str, Any], codec_type: str) -> dict[str, Any] | None:
    streams = info.get("streams")
    if not isinstance(streams, list):
        return None
    return next(
        (
            stream
            for stream in streams
            if isinstance(stream, dict) and stream.get("codec_type") == codec_type
        ),
        None,
    )
