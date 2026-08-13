from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from video_localizer.burn_subtitles import burn_srt_with_overlay
from video_localizer.config import Settings
from video_localizer.job_store import JobStore
from video_localizer.media import (
    fit_audio_to_duration,
    media_duration,
    mix_narration_with_background,
    mux_audio,
    normalize_audio_loudness,
    probe_video,
)
from video_localizer.models import ProviderResult, Transcript, Translation
from video_localizer.pipeline import _retime_subtitles_to_voice
from video_localizer.profiles import load_profiles, require_profile
from video_localizer.provider_factory import build_providers
from video_localizer.quality_gate import evaluate_quality_standard


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


async def repair(
    *,
    project_root: Path,
    job_id: str,
    output_path: Path,
    input_name: str,
    reuse_content_fixed_assets: bool = False,
) -> dict[str, Any]:
    started = time.monotonic()
    settings = Settings(_env_file=project_root / ".env")
    providers = build_providers(settings, "real")
    profiles = load_profiles(project_root / "profiles.yaml")
    voice_profile = require_profile(profiles.voice_profiles, "target_voice", "voice")
    face_profile = require_profile(profiles.face_profiles, "target_face", "face")
    run_dir = project_root / "runs" / job_id
    source_path = run_dir / "source" / "source.mp4"
    transcript_path = run_dir / "transcript.json"
    original_translation_path = run_dir / "translation.json"
    render_path = run_dir / "render.mp4"
    face_state_path = run_dir / "render.wavespeed-task.json"
    background_path = (
        run_dir
        / "background"
        / "separated"
        / settings.background_separation_model
        / "source.background"
        / "no_vocals.wav"
    )
    required = [
        source_path,
        transcript_path,
        original_translation_path,
        render_path,
        face_state_path,
        background_path,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError("Cannot reuse completed run stages; missing: " + ", ".join(missing))

    transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
    existing_translation_path = run_dir / "translation.content-fixed.json"
    existing_voice_path = run_dir / "voice.content-fixed.wav"
    existing_report_path = run_dir / "report.content-fixed.json"
    original = Translation.model_validate_json(
        original_translation_path.read_text(encoding="utf-8")
    )
    timing = original.provider_metadata.get("timing_word_budget")
    timing_target = int(timing.get("target_words") if isinstance(timing, dict) else 0)
    if timing_target <= 0:
        timing_target = max(1, len(original.text.split()))
    standard = voice_profile.metadata.get("quality_standard")
    minimum_ratio = float(
        standard.get("minimum_timing_budget_ratio")
        if isinstance(standard, dict)
        else 0.86
    )
    minimum_words = max(1, math.ceil(timing_target * minimum_ratio))
    maximum_words = max(timing_target, math.ceil(timing_target * 1.08))
    target_words = max(
        minimum_words,
        min(
            maximum_words,
            max(len(original.text.split()), round(timing_target * 0.95)),
        ),
    )
    if reuse_content_fixed_assets:
        if not existing_translation_path.exists() or not existing_voice_path.exists():
            raise RuntimeError("Content-fixed translation or voice is unavailable for reuse.")
        translation = Translation.model_validate_json(
            existing_translation_path.read_text(encoding="utf-8")
        )
    else:
        coverage_method = getattr(
            providers.translator,
            "ensure_continuous_narration_coverage",
            None,
        )
        if not callable(coverage_method):
            raise RuntimeError("The configured translator cannot repair source-content coverage.")
        translation = await coverage_method(
            source_transcript=transcript,
            translation=original,
            minimum_words=minimum_words,
            target_words=target_words,
            maximum_words=maximum_words,
        )
    coverage = translation.provider_metadata.get("continuous_content_coverage")
    if not isinstance(coverage, dict) or coverage.get("passed") is not True:
        raise RuntimeError("Repaired narration did not pass source-content coverage.")
    translation_path = existing_translation_path
    JobStore.write_json(translation_path, translation)

    raw_voice_path = existing_voice_path
    if reuse_content_fixed_assets:
        if not existing_report_path.exists():
            raise RuntimeError("Content-fixed report is unavailable for voice metadata reuse.")
        existing_report = _json(existing_report_path)
        voice_result = ProviderResult.model_validate(existing_report.get("voice"))
        voice_result.path = raw_voice_path
    else:
        voice_result = await providers.voice_generator.synthesize(
            translation,
            voice_profile,
            raw_voice_path,
        )
    natural_pacing = voice_result.metadata.get("natural_pacing")
    target_timeline = float(
        natural_pacing.get("target_timeline_seconds")
        if isinstance(natural_pacing, dict)
        else 0
    )
    input_duration = media_duration(raw_voice_path)
    maximum_adjustment = float(
        natural_pacing.get("maximum_post_tempo_adjustment")
        if isinstance(natural_pacing, dict)
        else 0
    )
    tempo = input_duration / target_timeline if target_timeline > 0 else 0
    voice_path = raw_voice_path
    if target_timeline > 0 and abs(tempo - 1.0) <= maximum_adjustment:
        fitted_voice_path = run_dir / "voice.content-fixed.fitted.wav"
        fit_metadata = fit_audio_to_duration(
            raw_voice_path,
            fitted_voice_path,
            target_timeline,
        )
        voice_path = fitted_voice_path
        voice_result.path = voice_path
        voice_result.metadata["natural_pacing"]["duration_fit"] = fit_metadata
    elif target_timeline > 0 and tempo > 1.0:
        raise RuntimeError(
            "Content-complete cloned narration exceeds the configured natural tempo-fit limit."
        )
    if isinstance(natural_pacing, dict):
        target_loudness = natural_pacing.get("target_loudness_lufs")
        target_peak = natural_pacing.get("target_true_peak_dbfs")
        if target_loudness is not None and target_peak is not None:
            normalized_voice_path = run_dir / "voice.content-fixed.final.wav"
            loudness_metadata = normalize_audio_loudness(
                voice_path,
                normalized_voice_path,
                target_loudness_lufs=float(target_loudness),
                target_true_peak_dbfs=float(target_peak),
            )
            voice_path = normalized_voice_path
            voice_result.path = voice_path
            voice_result.metadata["natural_pacing"]["loudness"] = loudness_metadata
    voice_duration = media_duration(voice_path)
    voice_result.metadata["measured_duration_seconds"] = round(voice_duration, 3)
    if target_timeline <= 0 or not 0.9 <= voice_duration / target_timeline <= 1.02:
        raise RuntimeError(
            "Content-complete cloned narration does not match the source speaking span."
        )

    subtitles_srt = run_dir / "subtitles.content-fixed.en.srt"
    subtitles_vtt = run_dir / "subtitles.content-fixed.en.vtt"
    subtitles_json = run_dir / "subtitles.content-fixed.en.json"
    subtitle_result = ProviderResult(provider="openai-translation-segments")
    _retime_subtitles_to_voice(
        translation=translation,
        voice_result=voice_result,
        subtitle_result=subtitle_result,
        srt_path=subtitles_srt,
        vtt_path=subtitles_vtt,
        json_path=subtitles_json,
    )
    if not subtitles_json.exists():
        raise RuntimeError("Content-complete subtitles were not generated.")

    mixed_audio = run_dir / "voice-with-background.content-fixed.wav"
    mix_metadata = mix_narration_with_background(
        voice_path,
        background_path,
        mixed_audio,
        target_duration=media_duration(source_path),
        background_gain_db=settings.background_music_gain_db,
        target_loudness_lufs=settings.final_mix_loudness_lufs,
        target_true_peak_dbfs=settings.final_mix_true_peak_dbfs,
    )
    background_result = {
        "preserved": True,
        "separation": {
            "provider": "demucs",
            "model": settings.background_separation_model,
            "reused": True,
        },
        "mix": mix_metadata,
    }

    lip_sync_result = ProviderResult(
        provider="wavespeed-sync3-lip-sync",
        path=render_path,
        metadata={
            "status": "skipped_after_provider_failure",
            "fallback_applied": True,
            "failure_policy": "skip",
            "error": (
                "Two selective Sync3 sections timed out with provider code 5004; "
                "the existing successful face render was reused without resubmission."
            ),
            "chunked": False,
        },
    )
    face_state = _json(face_state_path)
    render_result = ProviderResult(
        provider="wavespeed-video-face-swap",
        path=render_path,
        metadata={
            "task_id": face_state.get("task_id"),
            "result_details": face_state.get("result_details"),
            "reused": True,
        },
    )

    subtitled_video = run_dir / "subtitled.content-fixed.mp4"
    final_video = run_dir / "final.content-fixed.mp4"
    mux_audio(render_path, mixed_audio, subtitled_video)
    burn_srt_with_overlay(subtitled_video, subtitles_srt, final_video)
    quality_gate = evaluate_quality_standard(
        voice_profile=voice_profile,
        face_profile=face_profile,
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=voice_result,
        render_result=render_result,
        lip_sync_result=lip_sync_result,
        background_result=background_result,
        subtitles_json=subtitles_json,
        source_media_info=probe_video(source_path),
        final_video=final_video,
        subtitle_mode="burn",
        project_root=project_root,
        allow_lip_sync_failure_fallback=True,
        allow_best_effort_quality_fallback=True,
    )
    quality_path = run_dir / "quality-gate.content-fixed.json"
    JobStore.write_json(quality_path, quality_gate)
    if not quality_gate.get("passed"):
        raise RuntimeError(
            "Content-complete video failed quality gate: "
            + ", ".join(quality_gate.get("failures") or [])
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        rollback = output_path.with_name(
            f"{output_path.stem}.before-content-coverage-fix{output_path.suffix}"
        )
        shutil.copy2(output_path, rollback)
    shutil.copy2(final_video, output_path)
    elapsed_seconds = round(time.monotonic() - started, 3)
    report = {
        "job_id": job_id,
        "repair": "full-source-content-coverage",
        "elapsed_seconds": elapsed_seconds,
        "output": str(output_path),
        "translation": str(translation_path),
        "voice": voice_result.model_dump(mode="json"),
        "subtitles": str(subtitles_json),
        "background": background_result,
        "face_render_reused": True,
        "sync3_resubmitted": False,
        "coverage": coverage,
        "quality_gate": quality_gate,
    }
    report_path = run_dir / "report.content-fixed.json"
    JobStore.write_json(report_path, report)

    state_path = project_root / ".video-localizer-watcher" / "state.json"
    state = _json(state_path)
    files = state.get("files")
    entry = files.get(input_name.casefold()) if isinstance(files, dict) else None
    if not isinstance(entry, dict):
        matches = [
            value
            for value in files.values()
            if isinstance(value, dict) and value.get("name", "").casefold() == input_name.casefold()
        ] if isinstance(files, dict) else []
        entry = matches[0] if len(matches) == 1 else None
    if not isinstance(entry, dict):
        input_path = project_root / "input" / input_name
        input_size = input_path.stat().st_size if input_path.exists() else None
        matches = [
            value
            for value in files.values()
            if isinstance(value, dict)
            and input_size is not None
            and value.get("size") == input_size
        ] if isinstance(files, dict) else []
        entry = matches[0] if len(matches) == 1 else None
    if isinstance(entry, dict):
        entry.update(
            {
                "status": "completed",
                "output": str(output_path),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "message": (
                    f"Run {job_id} repaired for full source-content coverage; "
                    "Cloned voice/subtitles replaced, completed face render and background reused, "
                    "Sync3 not resubmitted, quality gate passed."
                ),
            }
        )
        JobStore.write_json(state_path, state)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-name", required=True)
    parser.add_argument("--reuse-content-fixed-assets", action="store_true")
    args = parser.parse_args()
    report = asyncio.run(
        repair(
            project_root=args.project_root.resolve(),
            job_id=args.job_id,
            output_path=args.output.resolve(),
            input_name=args.input_name,
            reuse_content_fixed_assets=args.reuse_content_fixed_assets,
        )
    )
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write(serialized.encode("utf-8"))
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
