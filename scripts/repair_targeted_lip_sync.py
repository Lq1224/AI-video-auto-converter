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
from video_localizer.errors import ProviderError
from video_localizer.job_store import JobStore
from video_localizer.media import (
    concat_video_segments,
    media_duration,
    mux_audio,
    prepare_selective_lip_sync_sections,
)
from video_localizer.providers.wavespeed_sync3 import WaveSpeedSync3LipSyncer


async def repair(
    *,
    project_root: Path,
    job_id: str,
    output_path: Path,
    windows: list[tuple[float, float]],
    repair_name: str,
    base_video: Path | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    run_dir = project_root / "runs" / job_id
    settings = Settings(_env_file=project_root / ".env")
    required = {
        "base_video": base_video or run_dir / "render.lipsync.selective-sync3.mp4",
        "voice": run_dir / "voice.wav",
        "mixed_audio": run_dir / "voice-with-background.wav",
        "subtitles": run_dir / "subtitles.en.srt",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        raise RuntimeError(f"Missing targeted repair inputs: {', '.join(missing)}")

    duration = media_duration(required["base_video"])
    ordered_windows = [
        (start, duration if 0 <= duration - end < 0.05 else end)
        for start, end in sorted(windows)
    ]
    previous_end = 0.0
    for start, end in ordered_windows:
        if start < previous_end or start < 0 or end <= start or end > duration:
            raise RuntimeError(f"Invalid or overlapping targeted window: {start}:{end}")
        previous_end = end

    repair_dir = run_dir / repair_name
    repair_dir.mkdir(parents=True, exist_ok=True)
    boundaries = [0.0]
    for start, end in ordered_windows:
        if start > boundaries[-1]:
            boundaries.append(start)
        boundaries.append(end)
    if boundaries[-1] < duration:
        boundaries.append(duration)
    sections = [
        {"start": start, "end": end}
        for start, end in zip(boundaries, boundaries[1:])
    ]
    prepared = prepare_selective_lip_sync_sections(
        required["base_video"],
        required["voice"],
        sections,
        repair_dir / "inputs",
    )

    syncer = WaveSpeedSync3LipSyncer(
        api_key=settings.wavespeed_api_key,
        base_url=settings.wavespeed_base_url,
        poll_seconds=settings.wavespeed_sync3_poll_seconds,
        timeout_seconds=settings.wavespeed_sync3_timeout_seconds,
        sync_mode=settings.wavespeed_sync3_mode,
        max_chunk_seconds=0,
        selective=False,
    )
    assembled: list[Path] = []
    results: list[dict[str, Any]] = []
    for index, (section, paths) in enumerate(zip(sections, prepared, strict=True), start=1):
        video_section, audio_section = paths
        section_start = float(section["start"])
        section_end = float(section["end"])
        targeted = any(
            abs(section_start - start) < 0.001 and abs(section_end - end) < 0.001
            for start, end in ordered_windows
        )
        if not targeted:
            assembled.append(video_section)
            results.append(
                {
                    "index": index,
                    "start": section_start,
                    "end": section_end,
                    "status": "preserved",
                }
            )
            continue

        synced_section = repair_dir / f"window-{index:03}.sync3.mp4"
        print(
            f"Submitting targeted Sync3 window {section_start:.3f}-{section_end:.3f}s",
            flush=True,
        )
        try:
            provider_result = await syncer.sync(
                video_path=video_section,
                audio_path=audio_section,
                output_path=synced_section,
                job_id=f"{job_id}-{repair_name}-{index:03}",
            )
        except ProviderError as exc:
            assembled.append(video_section)
            results.append(
                {
                    "index": index,
                    "start": section_start,
                    "end": section_end,
                    "status": "provider_failed",
                    "error": str(exc),
                }
            )
            print(f"Targeted window failed; preserving original motion: {exc}", flush=True)
        else:
            assembled.append(synced_section)
            results.append(
                {
                    "index": index,
                    "start": section_start,
                    "end": section_end,
                    "status": "synced",
                    "task_id": provider_result.metadata.get("task_id"),
                    "reused_task": provider_result.metadata.get("reused_task"),
                }
            )
            print(f"Targeted window completed: {section_start:.3f}-{section_end:.3f}s", flush=True)

    joined = repair_dir / "render.targeted.mp4"
    subtitled = repair_dir / "subtitled.targeted.mp4"
    final_video = repair_dir / "final.targeted.mp4"
    concat_video_segments(assembled, joined)
    mux_audio(joined, required["mixed_audio"], subtitled)
    burn_srt_with_overlay(subtitled, required["subtitles"], final_video)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    backup = output_path.with_name(f"{output_path.stem}.before-{repair_name}.mp4")
    if output_path.exists() and not backup.exists():
        shutil.copy2(output_path, backup)
    shutil.copy2(final_video, output_path)
    report = {
        "job_id": job_id,
        "repair": repair_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "windows": results,
        "output": str(output_path),
        "backup": str(backup),
        "duration": round(media_duration(final_video), 3),
    }
    JobStore.write_json(repair_dir / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", action="append", required=True)
    parser.add_argument("--repair-name", required=True)
    parser.add_argument("--base-video", type=Path)
    args = parser.parse_args()
    windows = []
    for value in args.window:
        start, end = value.split(":", maxsplit=1)
        windows.append((float(start), float(end)))
    report = asyncio.run(
        repair(
            project_root=args.project_root.resolve(),
            job_id=args.job_id,
            output_path=args.output.resolve(),
            windows=windows,
            repair_name=args.repair_name,
            base_video=args.base_video.resolve() if args.base_video else None,
        )
    )
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write(serialized.encode("utf-8"))
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
