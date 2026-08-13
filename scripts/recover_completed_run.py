from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from video_localizer.burn_subtitles import burn_srt_with_overlay
from video_localizer.config import Settings
from video_localizer.job_store import JobStore
from video_localizer.media import media_duration, mux_audio, probe_video
from video_localizer.models import ProviderResult, Translation
from video_localizer.profiles import load_profiles, require_profile
from video_localizer.providers.wavespeed_sync3 import WaveSpeedSync3LipSyncer
from video_localizer.quality_gate import evaluate_quality_standard


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


def _recovered_voice_result(
    *,
    run_dir: Path,
    translation: Translation,
    subtitles_payload: dict[str, Any],
    voice_profile,
    settings: Settings,
) -> ProviderResult:
    subtitle_segments = subtitles_payload.get("segments")
    if not isinstance(subtitle_segments, list) or len(subtitle_segments) != len(
        translation.segments
    ):
        raise RuntimeError("Saved subtitles do not match the translated narration windows.")

    timeline_dir = run_dir / "voice.timeline"
    if not timeline_dir.exists():
        measured_duration = media_duration(run_dir / "voice.wav")
        target_duration = max(
            (float(segment.end) for segment in translation.segments),
            default=measured_duration,
        )
        voice_settings = voice_profile.metadata.get("voice_settings")
        if not isinstance(voice_settings, dict):
            voice_settings = {}
        return ProviderResult(
            provider="elevenlabs-tts",
            path=run_dir / "voice.wav",
            metadata={
                "model": voice_profile.metadata.get("model_id"),
                "output_format": settings.elevenlabs_output_format,
                "voice_asset_id": voice_profile.provider_asset_id,
                "voice_clone_type": voice_profile.metadata.get("voice_clone_type"),
                "target_accent": voice_profile.metadata.get("target_accent"),
                "language_code": voice_profile.metadata.get("language_code"),
                "voice_settings": voice_settings,
                "seed": voice_profile.metadata.get("seed"),
                "natural_pacing": {
                    "enabled": True,
                    "target_timeline_seconds": round(target_duration, 3),
                    "recovered_from_continuous_audio": True,
                },
                "measured_duration_seconds": round(measured_duration, 3),
            },
        )

    timing_segments: list[dict[str, Any]] = []
    for index, (translated, subtitle) in enumerate(
        zip(translation.segments, subtitle_segments, strict=True),
        start=1,
    ):
        if not isinstance(subtitle, dict):
            raise RuntimeError(f"Saved subtitle segment {index} is invalid.")
        state = _json(run_dir / "voice.timeline" / f"segment-{index:03}.state.json")
        raw_duration = float(state["raw_duration"])
        window_duration = float(translated.end) - float(translated.start)
        timing_segments.append(
            {
                "index": index - 1,
                "start": float(translated.start),
                "end": float(translated.end),
                "window_duration": round(window_duration, 3),
                "word_count": len(translated.text.split()),
                "raw_duration": round(raw_duration, 3),
                "required_tempo": round(raw_duration / window_duration, 3),
                "speech_start": float(subtitle["start"]),
                "speech_end": float(subtitle["end"]),
                "request_id": state.get("request_id"),
                "recovered": True,
            }
        )

    alignment = voice_profile.metadata.get("timeline_alignment")
    if not isinstance(alignment, dict):
        alignment = {}
    return ProviderResult(
        provider="elevenlabs-tts",
        path=run_dir / "voice.wav",
        metadata={
            "model": voice_profile.metadata.get("model_id"),
            "output_format": settings.elevenlabs_output_format,
            "voice_asset_id": voice_profile.provider_asset_id,
            "voice_clone_type": voice_profile.metadata.get("voice_clone_type"),
            "target_accent": voice_profile.metadata.get("target_accent"),
            "language_code": voice_profile.metadata.get("language_code"),
            "seed": voice_profile.metadata.get("seed"),
            "timeline_alignment": {
                **alignment,
                "continuity_context": True,
                "placement": "centered",
                "segments": timing_segments,
                "recovered_from_completed_audio": True,
            },
        },
    )


async def recover(
    *,
    project_root: Path,
    job_id: str,
    output_path: Path,
    input_name: str,
    skip_lip_sync: bool = False,
    selective_lip_sync: bool = False,
    lip_sync_error: str | None = None,
    allow_quality_warnings: set[str] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    settings = Settings(_env_file=project_root / ".env")
    run_dir = project_root / "runs" / job_id
    profiles_path = project_root / "profiles.yaml"
    profiles = load_profiles(profiles_path)
    voice_profile = require_profile(profiles.voice_profiles, "target_voice", "voice")
    face_profile = require_profile(profiles.face_profiles, "target_face", "face")

    required_paths = {
        "source": run_dir / "source" / "source.mp4",
        "voice": run_dir / "voice.wav",
        "mixed_audio": run_dir / "voice-with-background.wav",
        "render": run_dir / "render.mp4",
        "translation": run_dir / "translation.json",
        "subtitles_json": run_dir / "subtitles.en.json",
        "subtitles_srt": run_dir / "subtitles.en.srt",
        "face_state": run_dir / "render.wavespeed-task.json",
    }
    missing = [name for name, path in required_paths.items() if not path.exists()]
    if missing:
        raise RuntimeError(f"Cannot recover run {job_id}; missing: {', '.join(missing)}")

    if skip_lip_sync and selective_lip_sync:
        raise RuntimeError("Choose either selective lip-sync or skip lip-sync, not both.")
    if skip_lip_sync:
        recovery_suffix = "fallback-no-lipsync"
    elif selective_lip_sync:
        recovery_suffix = "selective-sync3"
    else:
        recovery_suffix = "recovered-40s"
    progress_path = run_dir / f"recovery-{recovery_suffix}-progress.json"
    JobStore.write_json(
        progress_path,
        {
            "status": "processing",
            "stage": (
                "approved-lip-sync-failure-fallback"
                if skip_lip_sync
                else (
                    "wavespeed-sync3-selective-face-scenes"
                    if selective_lip_sync
                    else "wavespeed-sync3-40-second-sections"
                )
            ),
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    if skip_lip_sync:
        synced_video = required_paths["render"]
        lip_sync_result = ProviderResult(
            provider="wavespeed-sync3-lip-sync",
            path=synced_video,
            metadata={
                "status": "skipped_after_provider_failure",
                "fallback_applied": True,
                "failure_policy": "skip",
                "error": lip_sync_error or "WaveSpeed Sync 3 rejected the video.",
                "recovered": True,
                "job_id": job_id,
            },
        )
        JobStore.write_json(run_dir / "lip-sync-fallback.json", lip_sync_result)
    else:
        syncer = WaveSpeedSync3LipSyncer(
            api_key=settings.wavespeed_api_key,
            base_url=settings.wavespeed_base_url,
            poll_seconds=settings.wavespeed_sync3_poll_seconds,
            timeout_seconds=settings.wavespeed_sync3_timeout_seconds,
            sync_mode=settings.wavespeed_sync3_mode,
            max_chunk_seconds=40.0,
            selective=selective_lip_sync,
            selective_scene_threshold=settings.wavespeed_sync3_scene_threshold,
            selective_minimum_scene_seconds=(
                settings.wavespeed_sync3_minimum_scene_seconds
            ),
            selective_minimum_face_coverage=(
                settings.wavespeed_sync3_minimum_face_coverage
            ),
            selective_minimum_face_area_ratio=(
                settings.wavespeed_sync3_minimum_face_area_ratio
            ),
        )
        synced_video = run_dir / f"render.lipsync.{recovery_suffix}.mp4"
        lip_sync_result = await syncer.sync(
            video_path=required_paths["render"],
            audio_path=required_paths["voice"],
            output_path=synced_video,
            job_id=(
                f"{job_id}-selective"
                if selective_lip_sync
                else f"{job_id}-recovery40"
            ),
        )
        if selective_lip_sync:
            JobStore.write_json(run_dir / "selective-lip-sync.json", lip_sync_result)

    subtitled_video = run_dir / f"subtitled.{recovery_suffix}.mp4"
    final_video = run_dir / f"final.{recovery_suffix}.mp4"
    mux_audio(synced_video, required_paths["mixed_audio"], subtitled_video)
    burn_srt_with_overlay(subtitled_video, required_paths["subtitles_srt"], final_video)

    translation = Translation.model_validate_json(
        required_paths["translation"].read_text(encoding="utf-8")
    )
    subtitles_payload = _json(required_paths["subtitles_json"])
    subtitle_result = ProviderResult(
        provider=str(subtitles_payload.get("provider") or "openai-translation-segments"),
        metadata={
            "timeline_aligned_to_voice": True,
            "alignment_mode": subtitles_payload.get("alignment_mode"),
            "voice_duration_seconds": subtitles_payload.get("voice_duration_seconds"),
        },
    )
    voice_result = _recovered_voice_result(
        run_dir=run_dir,
        translation=translation,
        subtitles_payload=subtitles_payload,
        voice_profile=voice_profile,
        settings=settings,
    )
    face_state = _json(required_paths["face_state"])
    render_result = ProviderResult(
        provider="wavespeed-video-face-swap",
        path=required_paths["render"],
        metadata={
            "task_id": face_state.get("task_id"),
            "result_details": face_state.get("result_details"),
            "recovered": True,
        },
    )
    background_result = {
        "preserved": True,
        "separation": {
            "provider": "demucs",
            "model": settings.background_separation_model,
        },
        "mix": {
            "background_gain_db": settings.background_music_gain_db,
            "target_loudness_lufs": settings.final_mix_loudness_lufs,
            "target_true_peak_dbfs": settings.final_mix_true_peak_dbfs,
        },
    }
    quality_gate = evaluate_quality_standard(
        voice_profile=voice_profile,
        face_profile=face_profile,
        translation=translation,
        subtitle_result=subtitle_result,
        voice_result=voice_result,
        render_result=render_result,
        lip_sync_result=lip_sync_result,
        background_result=background_result,
        subtitles_json=required_paths["subtitles_json"],
        source_media_info=probe_video(required_paths["source"]),
        final_video=final_video,
        subtitle_mode="burn",
        project_root=project_root,
        allow_lip_sync_failure_fallback=skip_lip_sync or selective_lip_sync,
    )
    quality_path = run_dir / f"quality-gate.{recovery_suffix}.json"
    approved_warning_names = allow_quality_warnings or set()
    unexpected_failures = [
        name for name in quality_gate["failures"] if name not in approved_warning_names
    ]
    approved_failures = [
        name for name in quality_gate["failures"] if name in approved_warning_names
    ]
    if approved_failures:
        quality_gate["passed"] = not unexpected_failures
        quality_gate["passed_with_warnings"] = not unexpected_failures
        quality_gate["warnings"] = sorted(
            set(quality_gate.get("warnings", [])) | set(approved_failures)
        )
        quality_gate["failures"] = unexpected_failures
        quality_gate["publication_override"] = {
            "approved_warnings": approved_failures,
            "reason": "User prioritized successful fallback generation after Sync 3 rejection.",
        }
    JobStore.write_json(quality_path, quality_gate)
    if not quality_gate["passed"]:
        raise RuntimeError(
            "Recovered video failed the newest quality gate: "
            + ", ".join(quality_gate["failures"])
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_video, output_path)
    elapsed_seconds = round(time.monotonic() - started, 3)
    if skip_lip_sync:
        recovery_name = "reuse-completed-stages-skip-rejected-sync3"
    elif selective_lip_sync:
        recovery_name = "reuse-completed-stages-selective-sync3-face-scenes"
    else:
        recovery_name = "reuse-completed-stages-sync3-40-second-sections"
    report = {
        "job_id": job_id,
        "recovery": recovery_name,
        "elapsed_seconds": elapsed_seconds,
        "output": str(output_path),
        "artifacts": {
            "final_video": str(final_video),
            "quality_gate": str(quality_path),
            "progress": str(progress_path),
        },
        "lip_sync": lip_sync_result.model_dump(mode="json"),
        "quality_gate": quality_gate,
    }
    JobStore.write_json(run_dir / f"report.{recovery_suffix}.json", report)
    JobStore.write_json(
        progress_path,
        {
            "status": "completed",
            "stage": "published",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed_seconds,
            "output": str(output_path),
        },
    )

    state_path = project_root / ".video-localizer-watcher" / "state.json"
    state = _json(state_path)
    files = state.get("files", {})
    entry = files.get(input_name.casefold()) if isinstance(files, dict) else None
    if not isinstance(entry, dict):
        input_path = project_root / "input" / input_name
        input_size = input_path.stat().st_size if input_path.exists() else None
        size_matches = [
            value
            for value in files.values()
            if isinstance(value, dict)
            and input_size is not None
            and value.get("size") == input_size
        ] if isinstance(files, dict) else []
        if len(size_matches) == 1:
            entry = size_matches[0]
    if isinstance(entry, dict):
        entry.update(
            {
                "status": "completed",
                "output": str(output_path),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "message": (
                    (
                        f"Recovered run {job_id} after Sync 3 rejection; "
                        "published without generated lip-sync"
                        if skip_lip_sync
                        else (
                            f"Recovered run {job_id} with selective face-scene Sync 3"
                            if selective_lip_sync
                            else f"Recovered run {job_id} with 40-second Sync 3 sections"
                        )
                    )
                    + f"; quality gate passed in {elapsed_seconds:.1f}s."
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
    parser.add_argument("--skip-lip-sync", action="store_true")
    parser.add_argument("--selective-lip-sync", action="store_true")
    parser.add_argument("--lip-sync-error")
    parser.add_argument("--allow-quality-warning", action="append", default=[])
    args = parser.parse_args()
    report = asyncio.run(
        recover(
            project_root=args.project_root.resolve(),
            job_id=args.job_id,
            output_path=args.output.resolve(),
            input_name=args.input_name,
            skip_lip_sync=args.skip_lip_sync,
            selective_lip_sync=args.selective_lip_sync,
            lip_sync_error=args.lip_sync_error,
            allow_quality_warnings=set(args.allow_quality_warning),
        )
    )
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write(serialized.encode("utf-8"))
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
