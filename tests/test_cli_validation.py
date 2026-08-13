from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def test_cli_rejects_language_not_allowed_by_consent(
    profiles_file: Path,
    fixture_video: Path,
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(fixture_video),
            "--target-lang",
            "es",
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--profiles",
            str(profiles_file),
            "--provider-mode",
            "mock",
            "--out",
            str(tmp_path / "out.mp4"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "does not allow language 'es'" in result.stderr


def test_cli_processes_consented_spanish(
    profiles_file: Path,
    fixture_video: Path,
    tmp_path: Path,
) -> None:
    profiles_file.write_text(
        profiles_file.read_text(encoding="utf-8").replace(
            'allowed_languages: ["en"]',
            'allowed_languages: ["en", "es"]',
        ),
        encoding="utf-8",
    )
    runs_dir = tmp_path / "runs"
    output = tmp_path / "spanish.mp4"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(fixture_video),
            "--target-lang",
            "Spanish",
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--profiles",
            str(profiles_file),
            "--provider-mode",
            "mock",
            "--subtitle-mode",
            "none",
            "--runs-dir",
            str(runs_dir),
            "--out",
            str(output),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output.exists()
    report_path = next(runs_dir.glob("*/report.json"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    translation = json.loads(
        (report_path.parent / "translation.json").read_text(encoding="utf-8")
    )
    assert report["target_language"] == "es"
    assert report["subtitles"]["language"] == "es"
    assert (report_path.parent / "subtitles.es.srt").exists()
    assert translation["text"].startswith("Hola")
    assert "Chinese to Spanish" in report["disclosure"]


def test_cli_rejects_invalid_target_language(
    profiles_file: Path,
    fixture_video: Path,
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(fixture_video),
            "--target-lang",
            "not a language!",
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--profiles",
            str(profiles_file),
            "--out",
            str(tmp_path / "out.mp4"),
            "--dry-run",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "target language must be an ISO language code" in result.stderr


def test_cli_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "video_localizer.cli", "--help"],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--voice-profile" in result.stdout
    assert "--subtitle-mode" in result.stdout
    assert "--subtitle-provider" in result.stdout
    assert "--face-render-provider" in result.stdout
    assert "--lip-sync-provider" in result.stdout
    assert "--overwrite" in result.stdout
    assert "--dry-run" in result.stdout


def test_cli_rejects_invalid_subtitle_mode(
    profiles_file: Path,
    fixture_video: Path,
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(fixture_video),
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--profiles",
            str(profiles_file),
            "--provider-mode",
            "mock",
            "--subtitle-mode",
            "floating",
            "--out",
            str(tmp_path / "out.mp4"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "subtitle mode must be 'burn', 'soft', or 'none'" in result.stderr


def test_cli_rejects_invalid_subtitle_provider(
    profiles_file: Path,
    fixture_video: Path,
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(fixture_video),
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--profiles",
            str(profiles_file),
            "--provider-mode",
            "mock",
            "--subtitle-provider",
            "magic",
            "--out",
            str(tmp_path / "out.mp4"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "subtitle provider must be" in result.stderr
    assert "elevenlabs" in result.stderr
    assert "speechmatics" in result.stderr


def test_cli_rejects_invalid_face_render_provider(
    profiles_file: Path,
    fixture_video: Path,
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(fixture_video),
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--profiles",
            str(profiles_file),
            "--provider-mode",
            "mock",
            "--face-render-provider",
            "magic",
            "--out",
            str(tmp_path / "out.mp4"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "face render provider must be" in result.stderr
    assert "piapi" in result.stderr


def test_cli_rejects_invalid_lip_sync_provider(
    profiles_file: Path,
    fixture_video: Path,
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(fixture_video),
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--profiles",
            str(profiles_file),
            "--provider-mode",
            "mock",
            "--lip-sync-provider",
            "magic",
            "--out",
            str(tmp_path / "out.mp4"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "lip sync provider must be" in result.stderr
    assert "synclabs" in result.stderr


def test_cli_processes_directory_sequentially(
    profiles_file: Path,
    fixture_video: Path,
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    shutil.copy2(fixture_video, input_dir / "first.mp4")
    shutil.copy2(fixture_video, input_dir / "second.mov")
    (input_dir / "notes.txt").write_text("not a video", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(input_dir),
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--profiles",
            str(profiles_file),
            "--provider-mode",
            "mock",
            "--subtitle-mode",
            "none",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--out",
            str(output_dir),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "first.localized.mp4").exists()
    assert (output_dir / "second.localized.mp4").exists()
    assert not (output_dir / "notes.localized.mp4").exists()
    assert "Found 2 videos" in result.stdout
    assert "Batch summary: 2 completed, 0 skipped, 0 failed." in result.stdout


def test_cli_batch_skips_existing_output_without_overwrite(
    profiles_file: Path,
    fixture_video: Path,
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    shutil.copy2(fixture_video, input_dir / "first.mp4")
    existing = output_dir / "first.localized.mp4"
    existing.write_bytes(b"existing output")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(input_dir),
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--profiles",
            str(profiles_file),
            "--provider-mode",
            "mock",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--out",
            str(output_dir),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert existing.read_bytes() == b"existing output"
    assert "Batch summary: 0 completed, 1 skipped, 0 failed." in result.stdout


def test_cli_batch_dry_run_does_not_process_videos(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    runs_dir = tmp_path / "runs"
    input_dir.mkdir()
    (input_dir / "first.mp4").write_bytes(b"preview only")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_localizer.cli",
            "--input",
            str(input_dir),
            "--voice-profile",
            "target_voice",
            "--face-profile",
            "target_face",
            "--runs-dir",
            str(runs_dir),
            "--out",
            str(output_dir),
            "--dry-run",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "no providers will be called" in result.stdout
    assert "first.mp4" in result.stdout
    assert "first.localized.mp4" in result.stdout
    assert not runs_dir.exists()
