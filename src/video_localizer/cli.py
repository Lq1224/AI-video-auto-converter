from __future__ import annotations

import asyncio
from collections import Counter
from pathlib import Path

import typer
from dotenv import load_dotenv

from video_localizer.config import Settings
from video_localizer.errors import VideoLocalizerError
from video_localizer.languages import normalize_target_language, safe_language_suffix
from video_localizer.models import PipelineRequest
from video_localizer.pipeline import run_pipeline
from video_localizer.provider_factory import build_providers


SUPPORTED_VIDEO_SUFFIXES = frozenset({".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"})


def _discover_input_videos(input_path: Path) -> list[Path]:
    if not input_path.exists():
        raise typer.BadParameter(f"input path does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_VIDEO_SUFFIXES:
            raise typer.BadParameter(f"unsupported video file: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise typer.BadParameter(f"input path is not a file or directory: {input_path}")

    videos = sorted(
        (
            path
            for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )
    if not videos:
        extensions = ", ".join(sorted(SUPPORTED_VIDEO_SUFFIXES))
        raise typer.BadParameter(
            f"input directory contains no supported videos ({extensions}): {input_path}"
        )
    return videos


def localized_output_name(stem: str, target_language: str) -> str:
    if normalize_target_language(target_language) == "en":
        return f"{stem}.localized.mp4"
    return f"{stem}.localized.{safe_language_suffix(target_language)}.mp4"


def _batch_output_paths(
    videos: list[Path],
    output_dir: Path,
    target_language: str = "en",
) -> list[Path]:
    stem_counts = Counter(video.stem.casefold() for video in videos)
    outputs: list[Path] = []
    for video in videos:
        stem = video.stem
        if stem_counts[stem.casefold()] > 1:
            stem = f"{stem}-{video.suffix.lower().lstrip('.')}"
        outputs.append(output_dir / localized_output_name(stem, target_language))
    return outputs


def _request_for_video(
    *,
    input_path: Path,
    output_path: Path,
    target_lang: str,
    voice_profile: str,
    face_profile: str,
    profiles_path: Path,
    runs_dir: Path,
    provider_mode: str,
    subtitle_mode: str,
) -> PipelineRequest:
    return PipelineRequest(
        input_path=input_path,
        output_path=output_path,
        target_language=target_lang,
        voice_profile_name=voice_profile,
        face_profile_name=face_profile,
        profiles_path=profiles_path,
        runs_dir=runs_dir,
        provider_mode=provider_mode,
        subtitle_mode=subtitle_mode,
    )


def _print_success(output_path: Path, runs_dir: Path, report: dict) -> None:
    run_root = runs_dir / report["job_id"]
    language = safe_language_suffix(str(report["target_language"]))
    typer.echo(f"Localized video written to {output_path}")
    typer.echo(f"Run artifacts: {run_root}")
    typer.echo(f"Subtitles: {run_root / f'subtitles.{language}.srt'}")
    typer.echo(f"Self-check: {run_root / 'self-check.json'}")
    typer.echo(f"Report: {run_root / 'report.json'}")


def localize_video(
    input_path: Path = typer.Option(
        ...,
        "--input",
        "-i",
        exists=False,
        help="Chinese source video or a directory of videos.",
    ),
    target_lang: str = typer.Option(
        "en",
        "--target-lang",
        help="Target language code or common name, such as en, es, de, fr, or Spanish.",
    ),
    voice_profile: str = typer.Option(..., "--voice-profile", help="Voice profile name."),
    face_profile: str = typer.Option(..., "--face-profile", help="Face profile name."),
    output_path: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="Final video path, or output directory when --input is a directory.",
    ),
    profiles_path: Path = typer.Option(
        Path("profiles.yaml"),
        "--profiles",
        help="Voice and face profile catalog.",
    ),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir", help="Artifact root directory."),
    provider_mode: str | None = typer.Option(
        None,
        "--provider-mode",
        help="Provider mode: real or mock. Defaults to VIDEO_LOCALIZER_PROVIDER_MODE.",
    ),
    subtitle_mode: str = typer.Option(
        "soft",
        "--subtitle-mode",
        help="Subtitle output mode: burn, soft, or none.",
    ),
    subtitle_provider: str | None = typer.Option(
        None,
        "--subtitle-provider",
        help="Subtitle provider: elevenlabs, openai, or speechmatics. Defaults to SUBTITLE_PROVIDER.",
    ),
    face_render_provider: str | None = typer.Option(
        None,
        "--face-render-provider",
        help="Face renderer: piapi, wavespeed, or heygen. Defaults to FACE_RENDER_PROVIDER.",
    ),
    lip_sync_provider: str | None = typer.Option(
        None,
        "--lip-sync-provider",
        help=(
            "Lip sync provider: none, synclabs, or wavespeed_sync3. "
            "Defaults to LIP_SYNC_PROVIDER."
        ),
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="In directory mode, regenerate outputs that already exist.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Preview input/output mappings without calling providers.",
    ),
) -> None:
    load_dotenv()
    settings = Settings()
    if subtitle_provider is not None:
        settings.subtitle_provider = subtitle_provider
    if face_render_provider is not None:
        settings.face_render_provider = face_render_provider
    if lip_sync_provider is not None:
        settings.lip_sync_provider = lip_sync_provider
    mode = provider_mode or settings.provider_mode
    if mode not in {"real", "mock"}:
        raise typer.BadParameter("provider mode must be 'real' or 'mock'")
    try:
        target_lang = normalize_target_language(target_lang)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if subtitle_mode not in {"burn", "soft", "none"}:
        raise typer.BadParameter("subtitle mode must be 'burn', 'soft', or 'none'")
    if settings.subtitle_provider not in {"elevenlabs", "openai", "speechmatics"}:
        raise typer.BadParameter(
            "subtitle provider must be 'elevenlabs', 'openai', or 'speechmatics'"
        )
    if settings.face_render_provider not in {"piapi", "wavespeed", "heygen"}:
        raise typer.BadParameter("face render provider must be 'piapi', 'wavespeed', or 'heygen'")
    if settings.lip_sync_provider not in {"none", "synclabs", "wavespeed_sync3"}:
        raise typer.BadParameter(
            "lip sync provider must be 'none', 'synclabs', or 'wavespeed_sync3'"
        )

    videos = _discover_input_videos(input_path)
    batch_mode = input_path.is_dir()
    if batch_mode:
        if output_path.exists() and not output_path.is_dir():
            raise typer.BadParameter(
                "--out must be a directory when --input is a directory"
            )
        output_path.mkdir(parents=True, exist_ok=True)
        output_paths = _batch_output_paths(videos, output_path, target_lang)
    else:
        if output_path.exists() and output_path.is_dir():
            raise typer.BadParameter("--out must be a file when --input is a file")
        output_paths = [output_path]

    if dry_run:
        typer.echo(f"Dry run: {len(videos)} video(s); no providers will be called.")
        for video, planned_output in zip(videos, output_paths):
            status = "overwrite" if planned_output.exists() and overwrite else "process"
            if planned_output.exists() and not overwrite:
                status = "skip (output exists)"
            typer.echo(f"  [{status}] {video} -> {planned_output}")
        return

    try:
        providers = build_providers(settings, mode)
    except VideoLocalizerError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not batch_mode:
        request = _request_for_video(
            input_path=videos[0],
            output_path=output_paths[0],
            target_lang=target_lang,
            voice_profile=voice_profile,
            face_profile=face_profile,
            profiles_path=profiles_path,
            runs_dir=runs_dir,
            provider_mode=mode,
            subtitle_mode=subtitle_mode,
        )
        try:
            report = asyncio.run(run_pipeline(request, providers, settings))
        except VideoLocalizerError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        _print_success(output_paths[0], runs_dir, report)
        return

    typer.echo(f"Found {len(videos)} videos in {input_path}. Processing sequentially.")
    succeeded = 0
    skipped = 0
    failures: list[tuple[Path, str]] = []
    for index, (video, batch_output) in enumerate(zip(videos, output_paths), start=1):
        typer.echo(f"[{index}/{len(videos)}] {video.name} -> {batch_output.name}")
        if batch_output.exists() and not overwrite:
            skipped += 1
            typer.echo("  Skipped: output already exists (use --overwrite to regenerate).")
            continue

        request = _request_for_video(
            input_path=video,
            output_path=batch_output,
            target_lang=target_lang,
            voice_profile=voice_profile,
            face_profile=face_profile,
            profiles_path=profiles_path,
            runs_dir=runs_dir,
            provider_mode=mode,
            subtitle_mode=subtitle_mode,
        )
        try:
            report = asyncio.run(run_pipeline(request, providers, settings))
        except Exception as exc:
            failures.append((video, str(exc)))
            typer.echo(f"  Failed: {exc}", err=True)
            continue

        succeeded += 1
        typer.echo(f"  Completed: {batch_output}")
        typer.echo(f"  Run artifacts: {runs_dir / report['job_id']}")

    typer.echo(
        f"Batch summary: {succeeded} completed, {skipped} skipped, {len(failures)} failed."
    )
    if failures:
        typer.echo("Failed videos:", err=True)
        for video, error in failures:
            typer.echo(f"  {video.name}: {error}", err=True)
        raise typer.Exit(code=1)


def main() -> None:
    typer.run(localize_video)


if __name__ == "__main__":
    main()
