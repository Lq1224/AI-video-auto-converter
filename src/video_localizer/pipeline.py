from __future__ import annotations

import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

from video_localizer.burn_subtitles import burn_srt_with_overlay
from video_localizer.config import Settings
from video_localizer.errors import NarrationTimingError, ProviderError
from video_localizer.job_store import JobStore, sha256_file
from video_localizer.languages import language_name, safe_language_suffix
from video_localizer.media import (
    extract_background_audio,
    extract_audio,
    fit_audio_to_duration,
    media_duration,
    mix_narration_with_background,
    mute_audio_intervals,
    mux_audio,
    mux_audio_with_soft_subtitles,
    normalize_audio_loudness,
    probe_video,
    require_media_tools,
    separate_background_audio,
    stretch_video_to_duration,
)
from video_localizer.models import (
    PipelineRequest,
    Profile,
    ProviderResult,
    Segment,
    Transcript,
    Translation,
)
from video_localizer.profiles import load_profiles, require_profile
from video_localizer.provider_factory import ProviderBundle
from video_localizer.quality_gate import evaluate_quality_standard
from video_localizer.self_check import RunSelfCheck
from video_localizer.speech_quality import (
    UnclearSpeechInterval,
    filter_transcript,
    find_unclear_speech_intervals,
)
from video_localizer.subtitles import (
    remove_cues_overlapping,
    scale_subtitle_times,
    subtitle_segments,
    write_srt,
    write_vtt,
)
from video_localizer.text_metrics import speech_unit_count


VOICE_USAGES = {"localization", "voice_clone"}
FACE_USAGES = {"localization", "face_render", "lip_sync"}


async def run_pipeline(
    request: PipelineRequest,
    providers: ProviderBundle,
    settings: Settings,
) -> dict[str, Any]:
    start = time.monotonic()
    best_effort = settings.generation_failure_policy == "best_effort"
    fallbacks: list[dict[str, Any]] = []
    job_store = JobStore(request.runs_dir)
    paths = job_store.create(request.input_path, request.target_language)
    target_language_name = language_name(request.target_language)
    self_check = RunSelfCheck(
        paths.root / "self-check.json",
        job_id=paths.job_id,
        source=request.input_path,
    )

    with self_check.monitor("preflight", "Checking source, tools, profiles, and consent."):
        require_media_tools()
        media_info = probe_video(request.input_path)
        profiles = load_profiles(request.profiles_path)
        voice_profile = require_profile(
            profiles.voice_profiles, request.voice_profile_name, "voice"
        )
        face_profile = require_profile(
            profiles.face_profiles, request.face_profile_name, "face"
        )
        _validate_consent(voice_profile, face_profile, request.target_language)
        use_profile_tts = _uses_profile_tts(voice_profile)
        use_dubbing_audio = settings.elevenlabs_use_dubbing_audio and not use_profile_tts
    self_check.pass_stage(
        "preflight",
        "Source, local tools, voice profile, face profile, and consent are valid.",
        {
            "source_duration_seconds": round(media_duration(paths.source_video), 3),
            "voice_profile": request.voice_profile_name,
            "face_profile": request.face_profile_name,
            "best_effort": best_effort,
        },
    )

    with self_check.monitor("source_audio", "Extracting and validating source audio."):
        extract_audio(paths.source_video, paths.extracted_audio)
        source_audio_duration = media_duration(paths.extracted_audio)
    self_check.pass_stage(
        "source_audio",
        "Source audio is readable.",
        {"duration_seconds": round(source_audio_duration, 3)},
    )

    with self_check.monitor("transcription", "Transcribing the Chinese source speech."):
        transcript = await providers.transcriber.transcribe(paths.extracted_audio)
        transcript = _normalize_known_asr_shorthand(transcript)
        unclear_intervals = _find_unclear_intervals(transcript, settings)
        confidence_available = any(
            segment.avg_logprob is not None
            or segment.compression_ratio is not None
            or segment.no_speech_prob is not None
            for segment in transcript.segments
        )
        transcript.provider_metadata["unclear_speech_filter"] = {
            "enabled": settings.skip_unclear_speech,
            "confidence_available": confidence_available,
            "intervals": [interval.as_dict() for interval in unclear_intervals],
        }
        job_store.write_json(paths.transcript_json, transcript)
    transcription_details = {
        "language": transcript.language,
        "segments": len(transcript.segments),
        "unclear_intervals": len(unclear_intervals),
    }
    if transcript.segments:
        self_check.pass_stage(
            "transcription", "Chinese speech transcription is available.", transcription_details
        )
    else:
        self_check.warn_stage(
            "transcription",
            "No clear timestamped speech was detected; generation will continue.",
            transcription_details,
        )

    scene_timed_narration = _uses_scene_timed_narration(voice_profile)
    translation_activity = (
        f"Creating scene-timed {target_language_name} narration."
        if scene_timed_narration
        else f"Creating continuous {target_language_name} narration."
    )
    with self_check.monitor("translation", translation_activity):
        translation_input = filter_transcript(transcript, unclear_intervals)
        if transcript.segments and not translation_input.segments:
            translation = Translation(
                source_language=transcript.language,
                target_language=request.target_language,
                text="",
                segments=[],
                provider_metadata={"skipped": "all timestamped speech was unclear"},
            )
        else:
            translation = await providers.translator.translate(
                translation_input, request.target_language
            )
        job_store.write_json(paths.translation_json, translation)
    timing_budget = translation.provider_metadata.get("timing_word_budget")
    minimum_content_ratio = _minimum_continuous_narration_ratio(voice_profile)
    if (
        not scene_timed_narration
        and isinstance(timing_budget, dict)
        and float(timing_budget.get("ratio") or 0) < minimum_content_ratio
        and translation.segments
    ):
        repair = getattr(providers.translator, "expand_continuous_narration", None)
        if not callable(repair):
            raise ProviderError(
                "Continuous narration is too short and the translator cannot repair it."
            )
        target_words = int(timing_budget.get("target_words") or 0)
        minimum_words = max(1, math.ceil(target_words * minimum_content_ratio))
        desired_words = max(minimum_words, round(target_words * 0.93))
        self_check.start(
            "continuous_narration_repair",
            f"Expanding the {target_language_name} narration to match the full speaking span.",
        )
        translation = await repair(
            source_transcript=translation_input,
            translation=translation,
            minimum_words=minimum_words,
            target_words=desired_words,
            maximum_words=target_words,
        )
        job_store.write_json(paths.translation_json, translation)
        timing_budget = translation.provider_metadata.get("timing_word_budget")
        repaired_ratio = float(
            timing_budget.get("ratio") if isinstance(timing_budget, dict) else 0
        )
        soft_minimum_content_ratio = (
            minimum_content_ratio * 0.98
            if _requires_full_source_content_coverage(voice_profile)
            else minimum_content_ratio
        )
        if repaired_ratio < soft_minimum_content_ratio:
            raise ProviderError(
                "Continuous narration remained too short after automatic repair: "
                f"{repaired_ratio:.3f} < {soft_minimum_content_ratio:.3f}."
            )
        self_check.pass_stage(
            "continuous_narration_repair",
            "Continuous narration now covers the required speaking budget.",
            {
                "minimum_words": minimum_words,
                "target_words": desired_words,
                "actual_words": timing_budget.get("actual_words"),
                "ratio": repaired_ratio,
                "soft_minimum_ratio": round(soft_minimum_content_ratio, 3),
                "pending_full_content_audit": (
                    repaired_ratio < minimum_content_ratio
                    and _requires_full_source_content_coverage(voice_profile)
                ),
            },
        )
    if (
        not scene_timed_narration
        and translation.segments
        and _requires_full_source_content_coverage(voice_profile)
    ):
        coverage_repair = getattr(
            providers.translator,
            "ensure_continuous_narration_coverage",
            None,
        )
        if not callable(coverage_repair) and not best_effort:
            raise ProviderError(
                "Full source-content coverage is required, but the translator cannot audit it."
            )
        timing_budget = translation.provider_metadata.get("timing_word_budget")
        timing_target_words = int(
            timing_budget.get("target_words")
            if isinstance(timing_budget, dict)
            else 0
        )
        if timing_target_words <= 0:
            timing_target_words = max(1, speech_unit_count(translation.text))
        coverage_minimum_words = max(
            1,
            math.ceil(timing_target_words * minimum_content_ratio),
        )
        coverage_maximum_words = max(
            timing_target_words,
            math.ceil(timing_target_words * 1.08),
        )
        coverage_target_words = max(
            coverage_minimum_words,
            min(
                coverage_maximum_words,
                max(
                    speech_unit_count(translation.text),
                    round(timing_target_words * 0.95),
                ),
            ),
        )
        self_check.start(
            "continuous_content_coverage",
            "Checking every source fact, number, label, and definition.",
        )
        coverage_error: str | None = None
        if callable(coverage_repair):
            try:
                translation = await coverage_repair(
                    source_transcript=translation_input,
                    translation=translation,
                    minimum_words=coverage_minimum_words,
                    target_words=coverage_target_words,
                    maximum_words=coverage_maximum_words,
                )
            except Exception as exc:
                if not best_effort:
                    raise
                coverage_error = f"{type(exc).__name__}: {exc}"
        else:
            coverage_error = "The translator cannot run a full source-content audit."
        if coverage_error:
            metadata = dict(translation.provider_metadata)
            metadata["continuous_content_coverage"] = {
                "passed": False,
                "degraded": True,
                "best_effort_fallback": True,
                "error": coverage_error,
            }
            translation = Translation(
                source_language=translation.source_language,
                target_language=translation.target_language,
                text=translation.text,
                segments=translation.segments,
                provider_metadata=metadata,
            )
        job_store.write_json(paths.translation_json, translation)
        coverage = translation.provider_metadata.get("continuous_content_coverage")
        if not isinstance(coverage, dict) or coverage.get("passed") is not True:
            if not best_effort:
                raise ProviderError(
                    "Continuous narration did not pass full source-content coverage."
                )
            self_check.warn_stage(
                "continuous_content_coverage",
                "Content audit did not fully pass; continuing with the closest narration.",
                coverage if isinstance(coverage, dict) else {},
            )
        else:
            self_check.pass_stage(
                "continuous_content_coverage",
                f"Every distinct source detail is represented in the {target_language_name} narration.",
                {
                    "coverage_ratio": coverage.get("coverage_ratio"),
                    "source_segments": coverage.get("source_segments"),
                    "protected_tokens": coverage.get("protected_tokens"),
                    "repair_attempts": coverage.get("repair_attempts"),
                    "words": speech_unit_count(translation.text),
                },
            )
        timing_budget = translation.provider_metadata.get("timing_word_budget")
    translation_details = {
        "target_language": translation.target_language,
        "segments": len(translation.segments),
        "words": speech_unit_count(translation.text),
    }
    if scene_timed_narration:
        estimated_over_budget = bool(
            isinstance(timing_budget, dict) and timing_budget.get("over_budget")
        )
    else:
        estimated_over_budget = bool(
            isinstance(timing_budget, dict)
            and float(timing_budget.get("ratio") or 0) > 1.1
        )
    if translation.segments and not estimated_over_budget:
        self_check.pass_stage(
            "translation",
            (
                f"Scene-timed {target_language_name} narration is available."
                if scene_timed_narration
                else f"Continuous {target_language_name} narration is available."
            ),
            translation_details,
        )
    elif translation.segments:
        if scene_timed_narration:
            self_check.warn_stage(
                "translation",
                "Estimated timing is tight; measured cloned-voice repair will adjust only scenes that need it.",
                {
                    **translation_details,
                    "over_budget_segments": timing_budget.get("over_budget_segments", []),
                },
            )
        else:
            self_check.warn_stage(
                "translation",
                "Continuous narration is slightly above the estimated word budget; natural global pacing will be used.",
                {
                    **translation_details,
                    "over_budget_segments": timing_budget.get("over_budget_segments", []),
                },
            )
    else:
        self_check.warn_stage(
            "translation",
            "No clear speech required translation; generation will continue.",
            translation_details,
        )

    with self_check.monitor("subtitle_generation", "Generating narration-matched subtitles."):
        subtitle_result = await _generate_subtitles(
            providers=providers,
            transcript=transcript,
            translation=translation,
            target_language=request.target_language,
            audio_path=paths.extracted_audio,
            srt_path=paths.subtitles_srt,
            vtt_path=paths.subtitles_vtt,
            json_path=paths.subtitles_json,
            job_id=paths.job_id,
            dubbed_audio_path=paths.voice_audio if use_dubbing_audio else None,
            prefer_translation_segments=(
                use_profile_tts and settings.subtitle_provider == "elevenlabs"
            ),
        )
        interval_pairs = [(interval.start, interval.end) for interval in unclear_intervals]
        if interval_pairs:
            subtitle_result.metadata["unclear_speech_filter"] = {
                "intervals": [interval.as_dict() for interval in unclear_intervals],
                "removed_srt_cues": remove_cues_overlapping(
                    paths.subtitles_srt, interval_pairs
                ),
                "removed_vtt_cues": remove_cues_overlapping(
                    paths.subtitles_vtt, interval_pairs
                ),
            }
    self_check.pass_stage(
        "subtitle_generation",
        "Subtitle artifacts were generated.",
        {"provider": subtitle_result.provider, "srt": str(paths.subtitles_srt)},
    )

    self_check.start(
        "cloned_voice",
        f"Generating and validating the consented {target_language_name} narration.",
    )
    measured_timing_repairs: list[dict[str, Any]] = []
    if subtitle_result.metadata.get("dubbed_audio_path"):
        voice_result = ProviderResult(
            provider=f"{subtitle_result.provider}-audio",
            path=paths.voice_audio,
            metadata={
                "source": "elevenlabs_dubbing",
                "dubbing_id": subtitle_result.metadata.get("dubbing_id"),
                "voice_profile_skipped": request.voice_profile_name,
            },
        )
        if interval_pairs:
            filtered_audio = paths.voice_audio.with_name("voice.clear-only.wav")
            mute_metadata = mute_audio_intervals(
                paths.voice_audio,
                filtered_audio,
                interval_pairs,
            )
            filtered_audio.replace(paths.voice_audio)
            voice_result.metadata["unclear_speech_filter"] = mute_metadata
    else:
        voice_result, translation, measured_timing_repairs = (
            await _synthesize_voice_with_timing_repairs(
                providers=providers,
                translation=translation,
                voice_profile=voice_profile,
                output_path=paths.voice_audio,
                best_effort=best_effort,
                self_check=self_check,
                job_store=job_store,
                translation_path=paths.translation_json,
            )
        )
        natural_pacing = voice_result.metadata.get("natural_pacing")
        natural_pacing_enabled = isinstance(natural_pacing, dict)
        if natural_pacing_enabled:
            target_duration = float(natural_pacing.get("target_timeline_seconds") or 0)
            maximum_adjustment = float(
                natural_pacing.get("maximum_post_tempo_adjustment") or 0
            )
            input_duration = media_duration(paths.voice_audio)
            tempo = input_duration / target_duration if target_duration > 0 else 0
            if target_duration > 0 and abs(tempo - 1.0) <= maximum_adjustment:
                fitted_audio = paths.voice_audio.with_name("voice.natural-fit.wav")
                fit_metadata = fit_audio_to_duration(
                    paths.voice_audio,
                    fitted_audio,
                    target_duration,
                )
                fitted_audio.replace(paths.voice_audio)
                voice_result.metadata["natural_pacing"]["duration_fit"] = fit_metadata
            elif target_duration > 0:
                voice_result.metadata["natural_pacing"]["duration_fit_skipped"] = {
                    "input_duration": round(input_duration, 3),
                    "target_duration": round(target_duration, 3),
                    "tempo": round(tempo, 3),
                    "reason": "Required adjustment exceeds configured natural-pacing limit.",
                }
            target_loudness_lufs = natural_pacing.get("target_loudness_lufs")
            target_true_peak_dbfs = natural_pacing.get("target_true_peak_dbfs")
            if target_loudness_lufs is not None and target_true_peak_dbfs is not None:
                normalized_audio = paths.voice_audio.with_name("voice.natural-loudness.wav")
                loudness_metadata = normalize_audio_loudness(
                    paths.voice_audio,
                    normalized_audio,
                    target_loudness_lufs=float(target_loudness_lufs),
                    target_true_peak_dbfs=float(target_true_peak_dbfs),
                )
                normalized_audio.replace(paths.voice_audio)
                voice_result.metadata["natural_pacing"]["loudness"] = loudness_metadata
        if settings.fit_generated_voice_to_source_duration or (
            use_profile_tts and not natural_pacing_enabled
        ):
            fitted_audio = paths.voice_audio.with_name("voice.fit.wav")
            fit_metadata = fit_audio_to_duration(
                paths.voice_audio,
                fitted_audio,
                media_duration(paths.source_video),
            )
            fitted_audio.replace(paths.voice_audio)
            voice_result.metadata["duration_fit"] = fit_metadata
        _retime_subtitles_to_voice(
            translation=translation,
            voice_result=voice_result,
            subtitle_result=subtitle_result,
            srt_path=paths.subtitles_srt,
            vtt_path=paths.subtitles_vtt,
            json_path=paths.subtitles_json,
        )
    if settings.lip_sync_max_seconds > 0:
        voice_duration = media_duration(paths.voice_audio)
        if voice_duration > settings.lip_sync_max_seconds:
            fitted_audio = paths.voice_audio.with_name("voice.lipsync-fit.wav")
            fit_metadata = fit_audio_to_duration(
                paths.voice_audio,
                fitted_audio,
                settings.lip_sync_max_seconds,
            )
            fitted_audio.replace(paths.voice_audio)
            voice_result.metadata["lip_sync_duration_fit"] = fit_metadata
    voice_duration = media_duration(paths.voice_audio)
    voice_result.metadata["measured_duration_seconds"] = round(voice_duration, 3)
    continuous_duration_ratio: float | None = None
    if not scene_timed_narration:
        natural_pacing = voice_result.metadata.get("natural_pacing")
        target_timeline = float(
            (natural_pacing.get("target_timeline_seconds") or 0)
            if isinstance(natural_pacing, dict)
            else 0
        )
        if target_timeline > 0:
            continuous_duration_ratio = voice_duration / target_timeline
            minimum_duration_ratio = _minimum_continuous_duration_ratio(voice_profile)
            if continuous_duration_ratio < minimum_duration_ratio:
                raise ProviderError(
                    "Continuous cloned narration is still too short for the source speaking "
                    f"span: {continuous_duration_ratio:.3f} < "
                    f"{minimum_duration_ratio:.3f}."
                )
    self_check.pass_stage(
        "cloned_voice",
        "The cloned narration is readable and ready for the video timeline.",
        {
            "provider": voice_result.provider,
            "duration_seconds": round(voice_duration, 3),
            "automatic_timing_repairs": len(measured_timing_repairs),
            "continuous_duration_ratio": round(continuous_duration_ratio, 3)
            if continuous_duration_ratio is not None
            else None,
            "voice_asset_matches_profile": (
                voice_result.metadata.get("voice_asset_id")
                in {None, voice_profile.provider_asset_id}
            ),
        },
    )

    final_audio_path = paths.voice_audio
    background_result: dict[str, Any] | None = None
    self_check.start("background_audio", "Separating and preserving background music.")
    if settings.preserve_background_audio and request.provider_mode == "real":
        try:
            background_source = paths.audio_dir / "source.background.wav"
            extract_background_audio(paths.source_video, background_source)
            background_path, separation_metadata = separate_background_audio(
                background_source,
                paths.root / "background" / "separated",
                model=settings.background_separation_model,
            )
            final_audio_path = paths.root / "voice-with-background.wav"
            mix_metadata = mix_narration_with_background(
                paths.voice_audio,
                background_path,
                final_audio_path,
                target_duration=media_duration(paths.source_video),
                background_gain_db=settings.background_music_gain_db,
                target_loudness_lufs=settings.final_mix_loudness_lufs,
                target_true_peak_dbfs=settings.final_mix_true_peak_dbfs,
            )
            background_result = {
                "preserved": True,
                "separation": separation_metadata,
                "mix": mix_metadata,
            }
        except Exception as exc:
            if not best_effort:
                raise
            final_audio_path = paths.voice_audio
            background_result = {
                "preserved": False,
                "status": "skipped_after_failure",
                "fallback_applied": True,
                "failure_policy": "best_effort",
                "fallback": "cloned_voice_only",
                "error": f"{type(exc).__name__}: {exc}",
            }
            fallbacks.append({"stage": "background_audio", **background_result})
            job_store.write_json(paths.root / "background-fallback.json", background_result)
            self_check.warn_stage(
                "background_audio",
                "Background preservation failed; continuing with cloned narration only.",
                {"error": background_result["error"]},
            )
        else:
            self_check.pass_stage(
                "background_audio",
                "Background music was separated and mixed at the newest balance.",
                {"model": settings.background_separation_model},
            )
    else:
        self_check.pass_stage(
            "background_audio",
            "Background separation is not required for this run mode.",
            {"preserve_background_audio": settings.preserve_background_audio},
        )

    self_check.start("face_render", "Applying the newest face-render stage.")
    face_render_degraded = False
    try:
        render_result = await providers.face_renderer.render(
            source_video=paths.source_video,
            voice_audio=paths.voice_audio,
            translation=translation,
            face_profile=face_profile,
            output_path=paths.render_video,
            job_id=paths.job_id,
        )
    except Exception as exc:
        if not best_effort:
            raise
        face_render_degraded = True
        shutil.copy2(paths.source_video, paths.render_video)
        render_result = ProviderResult(
            provider=providers.face_renderer.name,
            path=paths.render_video,
            metadata={
                "status": "skipped_after_failure",
                "fallback_applied": True,
                "failure_policy": "best_effort",
                "fallback": "original_source_video",
                "error": f"{type(exc).__name__}: {exc}",
                "job_id": paths.job_id,
            },
        )
        fallbacks.append({"stage": "face_render", **render_result.metadata})
        job_store.write_json(paths.root / "face-render-fallback.json", render_result)
        self_check.warn_stage(
            "face_render",
            "Face rendering failed; the original source video was retained.",
            {"error": render_result.metadata["error"]},
        )
    if (
        settings.stretch_video_to_voice_duration
        and not use_dubbing_audio
        and not (settings.fit_generated_voice_to_source_duration or use_profile_tts)
    ):
        source_duration = media_duration(paths.source_video)
        voice_duration = media_duration(paths.voice_audio)
        if voice_duration > source_duration + 0.25:
            stretched_video = paths.render_video.with_name("render.stretched.mp4")
            stretch_metadata = stretch_video_to_duration(
                paths.render_video,
                stretched_video,
                voice_duration,
            )
            stretched_video.replace(paths.render_video)
            factor = voice_duration / source_duration
            scale_subtitle_times(paths.subtitles_srt, factor)
            scale_subtitle_times(paths.subtitles_vtt, factor)
            render_result.metadata["duration_stretch"] = stretch_metadata
            render_result.metadata["subtitle_time_scale"] = round(factor, 3)
    if not face_render_degraded:
        self_check.pass_stage(
            "face_render",
            "Face-render output is available.",
            {"provider": render_result.provider, "video": str(paths.render_video)},
        )

    lip_sync_result: ProviderResult | None = None
    self_check.start("lip_sync", "Checking faces and applying selective Sync3 lip sync.")
    if providers.lip_syncer is not None:
        lip_sync_video = paths.render_video.with_name("render.lipsync.mp4")
        try:
            lip_sync_result = await providers.lip_syncer.sync(
                video_path=paths.render_video,
                audio_path=paths.voice_audio,
                output_path=lip_sync_video,
                job_id=paths.job_id,
            )
        except Exception as exc:
            if settings.lip_sync_failure_policy != "skip" and not best_effort:
                raise
            lip_sync_result = ProviderResult(
                provider=providers.lip_syncer.name,
                path=paths.render_video,
                metadata={
                    "status": "skipped_after_provider_failure",
                    "fallback_applied": True,
                    "failure_policy": "skip",
                    "error": f"{type(exc).__name__}: {exc}",
                    "input_video": str(paths.render_video),
                    "input_audio": str(paths.voice_audio),
                    "job_id": paths.job_id,
                },
            )
            job_store.write_json(
                paths.root / "lip-sync-fallback.json",
                lip_sync_result,
            )
            fallbacks.append({"stage": "lip_sync", **lip_sync_result.metadata})
            self_check.warn_stage(
                "lip_sync",
                "Sync3 failed; original motion was retained.",
                {"error": lip_sync_result.metadata["error"]},
            )
        else:
            if lip_sync_result.metadata.get("selective") is True:
                job_store.write_json(
                    paths.root / "selective-lip-sync.json",
                    lip_sync_result,
                )
            lip_sync_video.replace(paths.render_video)
            failed_scenes = lip_sync_result.metadata.get("provider_failed_scenes")
            if lip_sync_result.metadata.get("fallback_applied") or failed_scenes:
                self_check.warn_stage(
                    "lip_sync",
                    "Sync3 completed selectively; original motion was retained where needed.",
                    {
                        "provider": lip_sync_result.provider,
                        "provider_failed_scenes": len(failed_scenes or []),
                    },
                )
            else:
                self_check.pass_stage(
                    "lip_sync",
                    "Eligible face scenes passed lip synchronization.",
                    {"provider": lip_sync_result.provider},
                )
    else:
        self_check.pass_stage(
            "lip_sync",
            "No lip-sync provider is required for this run mode.",
            {"provider": "none"},
        )

    self_check.start("final_mux", "Combining the best video with narration and background.")
    try:
        mux_audio(paths.render_video, final_audio_path, paths.subtitled_video)
    except Exception as exc:
        if not best_effort:
            raise
        mux_audio(paths.source_video, paths.voice_audio, paths.subtitled_video)
        mux_fallback = {
            "stage": "final_mux",
            "status": "retried_after_failure",
            "fallback_applied": True,
            "failure_policy": "best_effort",
            "fallback": "original_source_video_with_cloned_voice",
            "error": f"{type(exc).__name__}: {exc}",
        }
        fallbacks.append(mux_fallback)
        job_store.write_json(paths.root / "final-mux-fallback.json", mux_fallback)
        self_check.warn_stage(
            "final_mux",
            "The preferred mux failed; original video plus cloned narration was used.",
            {"error": mux_fallback["error"]},
        )
    else:
        self_check.pass_stage(
            "final_mux",
            "Video and final audio were combined successfully.",
            {"audio": str(final_audio_path)},
        )

    actual_subtitle_mode = request.subtitle_mode
    has_subtitle_cues = "-->" in paths.subtitles_srt.read_text(encoding="utf-8-sig")
    self_check.start("subtitle_render", "Embedding the newest subtitle style.")
    try:
        if request.subtitle_mode == "burn" and has_subtitle_cues:
            burn_srt_with_overlay(paths.subtitled_video, paths.subtitles_srt, paths.final_video)
        elif request.subtitle_mode == "soft" and has_subtitle_cues:
            mux_audio_with_soft_subtitles(
                paths.render_video,
                final_audio_path,
                paths.subtitles_srt,
                paths.final_video,
                language=request.target_language,
            )
        else:
            shutil.copy2(paths.subtitled_video, paths.final_video)
    except Exception as exc:
        if not best_effort:
            raise
        shutil.copy2(paths.subtitled_video, paths.final_video)
        actual_subtitle_mode = "none"
        subtitle_fallback = {
            "stage": "subtitle_render",
            "status": "skipped_after_failure",
            "fallback_applied": True,
            "failure_policy": "best_effort",
            "fallback": "localized_video_without_embedded_subtitles",
            "error": f"{type(exc).__name__}: {exc}",
        }
        fallbacks.append(subtitle_fallback)
        job_store.write_json(paths.root / "subtitle-render-fallback.json", subtitle_fallback)
        self_check.warn_stage(
            "subtitle_render",
            "Subtitle embedding failed; the localized video was retained without embedded subtitles.",
            {"error": subtitle_fallback["error"]},
        )
    else:
        self_check.pass_stage(
            "subtitle_render",
            "Subtitle output is ready.",
            {"mode": actual_subtitle_mode, "cue_text_present": has_subtitle_cues},
        )

    self_check.start("quality_gate", "Comparing the result with the newest standard.")
    quality_gate = evaluate_quality_standard(
        voice_profile=voice_profile,
        face_profile=face_profile,
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=voice_result,
        render_result=render_result,
        lip_sync_result=lip_sync_result,
        background_result=background_result,
        subtitles_json=paths.subtitles_json,
        source_media_info=media_info,
        final_video=paths.final_video,
        subtitle_mode=actual_subtitle_mode,
        project_root=request.profiles_path.resolve().parent,
        allow_lip_sync_failure_fallback=(
            settings.lip_sync_failure_policy == "skip" or best_effort
        ),
        allow_best_effort_quality_fallback=best_effort,
    )
    quality_gate_path = paths.root / "quality-gate.json"
    job_store.write_json(quality_gate_path, quality_gate)
    if not quality_gate["passed"]:
        failures = ", ".join(quality_gate["failures"])
        self_check.fail_stage(
            "quality_gate",
            "Critical newest-standard checks failed.",
            {"failures": quality_gate["failures"], "warnings": quality_gate["warnings"]},
        )
        raise ProviderError(
            "The newest quality standard blocked this video from being published. "
            f"Failed checks: {failures}. Details: {quality_gate_path}"
        )
    if quality_gate.get("degraded"):
        self_check.warn_stage(
            "quality_gate",
            "Critical checks passed with best-effort warnings.",
            {"warnings": quality_gate["warnings"]},
        )
    else:
        self_check.pass_stage(
            "quality_gate",
            "All newest-standard checks passed.",
            {"warnings": quality_gate.get("warnings", [])},
        )

    self_check.start("publish", "Publishing the verified localized video.")
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(paths.final_video, request.output_path)

    report = _build_report(
        request=request,
        settings=settings,
        job_id=paths.job_id,
        media_info=media_info,
        voice_profile=voice_profile,
        face_profile=face_profile,
        providers=providers,
        subtitle_result=subtitle_result.model_dump(mode="json"),
        voice_result=voice_result.model_dump(mode="json"),
        render_result=render_result.model_dump(mode="json"),
        lip_sync_result=lip_sync_result.model_dump(mode="json") if lip_sync_result else None,
        background_result=background_result,
        final_audio_path=final_audio_path,
        source_path=paths.source_video,
        final_path=paths.final_video,
        output_path=request.output_path,
        quality_gate=quality_gate,
        fallbacks=fallbacks,
        actual_subtitle_mode=actual_subtitle_mode,
        elapsed_seconds=round(time.monotonic() - start, 3),
    )
    job_store.write_json(paths.report_json, report)
    self_check.pass_stage(
        "publish",
        "Verified output and report were published.",
        {"output": str(request.output_path), "report": str(paths.report_json)},
    )
    self_check.complete(
        degraded=bool(quality_gate.get("degraded") or fallbacks),
        output=request.output_path,
    )
    return report


async def _synthesize_voice_with_timing_repairs(
    *,
    providers: ProviderBundle,
    translation: Translation,
    voice_profile: Profile,
    output_path: Path,
    best_effort: bool,
    self_check: RunSelfCheck,
    job_store: JobStore,
    translation_path: Path,
) -> tuple[ProviderResult, Translation, list[dict[str, Any]]]:
    current = translation
    repairs: list[dict[str, Any]] = []
    repair_method = getattr(providers.translator, "repair_timing_segment", None)
    for synthesis_attempt in range(4):
        try:
            result = await providers.voice_generator.synthesize(
                current,
                voice_profile,
                output_path,
            )
            return result, current, repairs
        except NarrationTimingError as exc:
            if (
                not best_effort
                or repair_method is None
                or synthesis_attempt >= 3
            ):
                raise
            repair_attempt = synthesis_attempt + 1
            safety = max(0.88, 0.97 - (repair_attempt - 1) * 0.03)
            maximum_words = max(
                2,
                math.floor(
                    exc.word_count
                    * exc.maximum_tempo
                    / exc.required_tempo
                    * safety
                ),
            )
            repair_stage = f"cloned_voice_repair_{repair_attempt}"
            with self_check.monitor(
                repair_stage,
                (
                    f"Repairing segment {exc.segment_index + 1} to fit the selected voice's "
                    "measured natural delivery."
                ),
            ):
                repaired = await repair_method(
                    current,
                    segment_index=exc.segment_index,
                    maximum_words=maximum_words,
                    repair_attempt=repair_attempt,
                    required_tempo=exc.required_tempo,
                    maximum_tempo=exc.maximum_tempo,
                )
                if len(repaired.segments) != len(current.segments):
                    raise ProviderError(
                        "Automatic timing repair changed the number of scene windows."
                    )
                original_words = speech_unit_count(
                    current.segments[exc.segment_index].text
                )
                repaired_words = speech_unit_count(
                    repaired.segments[exc.segment_index].text
                )
                if repaired_words <= 0 or repaired_words >= original_words:
                    raise ProviderError(
                        "Automatic timing repair did not shorten the overflowing segment."
                    )
                current = repaired
                job_store.write_json(translation_path, current)
            repair_details = {
                "segment": exc.segment_index + 1,
                "original_words": original_words,
                "repaired_words": repaired_words,
                "maximum_words": maximum_words,
                "measured_required_tempo": round(exc.required_tempo, 3),
                "maximum_natural_tempo": round(exc.maximum_tempo, 3),
                "repair_attempt": repair_attempt,
            }
            repairs.append(repair_details)
            self_check.warn_stage(
                repair_stage,
                "The overflowing narration segment was rewritten and will be rechecked.",
                repair_details,
            )
            self_check.start(
                "cloned_voice",
                "Regenerating cloned narration after automatic timing repair.",
            )
    raise ProviderError("Automatic cloned-voice timing repair exhausted all attempts.")


def _find_unclear_intervals(
    transcript: Transcript, settings: Settings
) -> list[UnclearSpeechInterval]:
    if not settings.skip_unclear_speech:
        return []
    return find_unclear_speech_intervals(
        transcript,
        avg_logprob_threshold=settings.unclear_speech_avg_logprob_threshold,
        max_compression_ratio=settings.unclear_speech_max_compression_ratio,
        min_no_speech_probability=settings.unclear_speech_min_no_speech_probability,
        padding_seconds=settings.unclear_speech_padding_seconds,
        merge_gap_seconds=settings.unclear_speech_merge_gap_seconds,
    )


def _validate_consent(voice_profile: Profile, face_profile: Profile, language: str) -> None:
    voice_profile.consent.assert_allows(
        language=language,
        usages=VOICE_USAGES,
        profile_name="voice",
    )
    face_profile.consent.assert_allows(
        language=language,
        usages=FACE_USAGES,
        profile_name="face",
    )


def _uses_profile_tts(voice_profile: Profile) -> bool:
    """Return whether this profile must be used instead of automatic dubbing audio."""
    return (
        voice_profile.metadata.get("localization_mode") == "profile_tts"
        or voice_profile.metadata.get("voice_clone_type") == "professional"
    )


def _normalize_known_asr_shorthand(transcript: Transcript) -> Transcript:
    """Correct narrow, unambiguous Mandarin shorthand errors before translation."""

    def normalize(text: str) -> str:
        text = re.sub(r"(?<!\d)(\d+\.\d+)个人民币", r"\1万人民币", text)
        text = re.sub(
            r"上班休假能做到(\d)\.(\d)分",
            r"上班和休假能做到\1比\2",
            text,
        )
        return text

    corrections: list[dict[str, Any]] = []
    segments: list[Segment] = []
    for index, segment in enumerate(transcript.segments):
        corrected = normalize(segment.text)
        if corrected != segment.text:
            corrections.append(
                {"segment_index": index, "original": segment.text, "corrected": corrected}
            )
        segments.append(segment.model_copy(update={"text": corrected}))
    text = normalize(transcript.text)
    if not corrections and text == transcript.text:
        return transcript
    metadata = dict(transcript.provider_metadata)
    metadata["asr_shorthand_normalization"] = {
        "applied": True,
        "corrections": corrections,
    }
    return Transcript(
        language=transcript.language,
        text=text,
        segments=segments,
        provider_metadata=metadata,
    )


def _uses_scene_timed_narration(voice_profile: Profile) -> bool:
    value = voice_profile.metadata.get("timeline_alignment")
    return isinstance(value, dict) and value.get("enabled", True) is True


def _minimum_continuous_narration_ratio(voice_profile: Profile) -> float:
    standard = voice_profile.metadata.get("quality_standard")
    if not isinstance(standard, dict):
        return 0.86
    return max(
        0.5,
        min(1.0, float(standard.get("minimum_timing_budget_ratio") or 0.86)),
    )


def _minimum_continuous_duration_ratio(voice_profile: Profile) -> float:
    standard = voice_profile.metadata.get("quality_standard")
    if not isinstance(standard, dict):
        return 0.9
    return max(
        0.5,
        min(
            1.0,
            float(standard.get("minimum_continuous_duration_ratio") or 0.9),
        ),
    )


def _requires_full_source_content_coverage(voice_profile: Profile) -> bool:
    standard = voice_profile.metadata.get("quality_standard")
    return (
        isinstance(standard, dict)
        and standard.get("require_full_source_content_coverage") is True
    )


def _retime_subtitles_to_voice(
    *,
    translation: Translation,
    voice_result: ProviderResult,
    subtitle_result: ProviderResult,
    srt_path: Path,
    vtt_path: Path,
    json_path: Path,
) -> None:
    """Match subtitle cues to the narration's actual timing mode."""
    timeline = voice_result.metadata.get("timeline_alignment")
    if not isinstance(timeline, dict):
        if voice_result.path is None or not translation.segments:
            return
        voice_duration = media_duration(voice_result.path)
        if voice_duration <= 0:
            return
        valid_translation = [
            segment for segment in translation.segments if segment.text.strip()
        ]
        if not valid_translation:
            return
        minimum_duration = min(0.5, voice_duration / len(valid_translation))
        remaining_duration = max(
            0.0,
            voice_duration - minimum_duration * len(valid_translation),
        )
        weights = [max(1, speech_unit_count(segment.text)) for segment in valid_translation]
        total_weight = sum(weights)
        subtitles: list[Segment] = []
        cursor = 0.0
        for index, (translated, weight) in enumerate(
            zip(valid_translation, weights, strict=True)
        ):
            if index + 1 == len(valid_translation):
                end = voice_duration
            else:
                end = cursor + minimum_duration + remaining_duration * weight / total_weight
            subtitles.append(
                Segment(
                    start=cursor,
                    end=max(cursor + 0.001, end),
                    text=translated.text,
                    speaker=translated.speaker,
                )
            )
            cursor = end
        _write_voice_aligned_subtitles(
            translation=translation,
            subtitle_result=subtitle_result,
            subtitles=subtitles,
            srt_path=srt_path,
            vtt_path=vtt_path,
            json_path=json_path,
            alignment_mode="continuous",
            voice_duration=voice_duration,
        )
        return
    timing_segments = timeline.get("segments")
    if not isinstance(timing_segments, list) or len(timing_segments) != len(
        translation.segments
    ):
        return

    subtitles: list[Segment] = []
    for translated, timing in zip(translation.segments, timing_segments, strict=True):
        if not isinstance(timing, dict):
            return
        speech_start = timing.get("speech_start")
        speech_end = timing.get("speech_end")
        if speech_start is None or speech_end is None:
            return
        start = float(speech_start)
        end = float(speech_end)
        if end <= start:
            return
        subtitles.append(
            Segment(
                start=start,
                end=end,
                text=translated.text,
                speaker=translated.speaker,
            )
        )

    _write_voice_aligned_subtitles(
        translation=translation,
        subtitle_result=subtitle_result,
        subtitles=subtitles,
        srt_path=srt_path,
        vtt_path=vtt_path,
        json_path=json_path,
        alignment_mode="scene_timed",
        voice_duration=max(segment.end for segment in subtitles),
    )


def _write_voice_aligned_subtitles(
    *,
    translation: Translation,
    subtitle_result: ProviderResult,
    subtitles: list[Segment],
    srt_path: Path,
    vtt_path: Path,
    json_path: Path,
    alignment_mode: str,
    voice_duration: float,
) -> None:
    write_srt(srt_path, subtitles)
    write_vtt(vtt_path, subtitles)
    JobStore.write_json(
        json_path,
        {
            "provider": subtitle_result.provider,
            "target_language": translation.target_language,
            "timeline_aligned_to_voice": True,
            "alignment_mode": alignment_mode,
            "voice_duration_seconds": round(voice_duration, 3),
            "segments": [segment.model_dump(mode="json") for segment in subtitles],
        },
    )
    subtitle_result.metadata.update(
        {
            "segments": len(subtitles),
            "timeline_aligned_to_voice": True,
            "alignment_mode": alignment_mode,
            "voice_duration_seconds": round(voice_duration, 3),
            "srt_path": str(srt_path),
            "vtt_path": str(vtt_path),
            "json_path": str(json_path),
        }
    )


async def _generate_subtitles(
    *,
    providers: ProviderBundle,
    transcript,
    translation,
    target_language: str,
    audio_path: Path,
    srt_path: Path,
    vtt_path: Path,
    json_path: Path,
    job_id: str,
    dubbed_audio_path: Path | None = None,
    prefer_translation_segments: bool = False,
) -> ProviderResult:
    if providers.subtitle_generator is not None and not prefer_translation_segments:
        return await providers.subtitle_generator.generate(
            audio_path=audio_path,
            target_language=target_language,
            srt_path=srt_path,
            vtt_path=vtt_path,
            json_path=json_path,
            job_id=job_id,
            dubbed_audio_path=dubbed_audio_path,
        )

    subtitles = subtitle_segments(translation, transcript)
    write_srt(srt_path, subtitles)
    write_vtt(vtt_path, subtitles)
    JobStore.write_json(
        json_path,
        {
            "provider": "openai-translation-segments",
            "target_language": target_language,
            "segments": [segment.model_dump(mode="json") for segment in subtitles],
        },
    )
    return ProviderResult(
        provider="openai-translation-segments",
        metadata={
            "segments": len(subtitles),
            "srt_path": str(srt_path),
            "vtt_path": str(vtt_path),
            "json_path": str(json_path),
        },
    )


def _build_report(
    *,
    request: PipelineRequest,
    settings: Settings,
    job_id: str,
    media_info: dict[str, Any],
    voice_profile: Profile,
    face_profile: Profile,
    providers: ProviderBundle,
    subtitle_result: dict[str, Any],
    voice_result: dict[str, Any],
    render_result: dict[str, Any],
    lip_sync_result: dict[str, Any] | None,
    background_result: dict[str, Any] | None,
    final_audio_path: Path,
    source_path: Path,
    final_path: Path,
    output_path: Path,
    quality_gate: dict[str, Any],
    fallbacks: list[dict[str, Any]],
    actual_subtitle_mode: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "target_language": request.target_language,
        "provider_mode": request.provider_mode,
        "providers": {
            "transcriber": providers.transcriber.name,
            "translator": providers.translator.name,
            "voice_generator": providers.voice_generator.name,
            "face_renderer": providers.face_renderer.name,
            "lip_syncer": providers.lip_syncer.name if providers.lip_syncer else "none",
            "lip_sync_failure_policy": settings.lip_sync_failure_policy,
            "generation_failure_policy": settings.generation_failure_policy,
            "subtitle_generator": subtitle_result.get("provider", "openai-translation-segments"),
            "openai_transcribe_model": settings.openai_transcribe_model,
            "skip_unclear_speech": settings.skip_unclear_speech,
            "unclear_speech_thresholds": {
                "avg_logprob": settings.unclear_speech_avg_logprob_threshold,
                "max_compression_ratio": settings.unclear_speech_max_compression_ratio,
                "min_no_speech_probability": (settings.unclear_speech_min_no_speech_probability),
            },
            "openai_translation_model": settings.openai_translation_model,
            "elevenlabs_tts_model": settings.elevenlabs_tts_model,
            "elevenlabs_drop_background_audio": settings.elevenlabs_drop_background_audio,
            "elevenlabs_use_dubbing_audio": settings.elevenlabs_use_dubbing_audio,
            "fit_generated_voice_to_source_duration": (
                settings.fit_generated_voice_to_source_duration
            ),
            "stretch_video_to_voice_duration": settings.stretch_video_to_voice_duration,
            "preserve_background_audio": settings.preserve_background_audio,
            "background_separation_model": settings.background_separation_model,
            "background_music_gain_db": settings.background_music_gain_db,
            "final_mix_loudness_lufs": settings.final_mix_loudness_lufs,
            "final_mix_true_peak_dbfs": settings.final_mix_true_peak_dbfs,
            "subtitle_provider": settings.subtitle_provider,
        },
        "profiles": {
            "voice": {
                "name": request.voice_profile_name,
                "provider": voice_profile.provider,
                "asset_id": voice_profile.provider_asset_id,
                "owner_id": voice_profile.consent.owner_id,
                "metadata": voice_profile.metadata,
            },
            "face": {
                "name": request.face_profile_name,
                "provider": face_profile.provider,
                "asset_id": face_profile.provider_asset_id,
                "owner_id": face_profile.consent.owner_id,
            },
        },
        "artifacts": {
            "source_sha256": sha256_file(source_path),
            "final_sha256": sha256_file(final_path),
            "final_video": str(final_path),
            "copied_output": str(output_path),
            "subtitles_srt": str(
                request.runs_dir
                / job_id
                / f"subtitles.{safe_language_suffix(request.target_language)}.srt"
            ),
            "subtitles_vtt": str(
                request.runs_dir
                / job_id
                / f"subtitles.{safe_language_suffix(request.target_language)}.vtt"
            ),
            "subtitles_json": str(
                request.runs_dir
                / job_id
                / f"subtitles.{safe_language_suffix(request.target_language)}.json"
            ),
            "quality_gate": str(request.runs_dir / job_id / "quality-gate.json"),
            "self_check": str(request.runs_dir / job_id / "self-check.json"),
            "final_audio": str(final_audio_path),
        },
        "subtitles": {
            "mode": actual_subtitle_mode,
            "requested_mode": request.subtitle_mode,
            "language": request.target_language,
            "format_artifacts": ["srt", "vtt"],
        },
        "media": media_info,
        "provider_results": {
            "subtitles": subtitle_result,
            "voice": voice_result,
            "render": render_result,
            "lip_sync": lip_sync_result,
            "background": background_result,
        },
        "quality_gate": quality_gate,
        "fallbacks": fallbacks,
        "elapsed_seconds": elapsed_seconds,
        "disclosure": (
            "This video was synthetically localized from Chinese to "
            f"{language_name(request.target_language)} using consented voice generation and a "
            "consented target-face avatar/lip-sync render."
        ),
    }
