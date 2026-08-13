from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

from video_localizer.watcher import FolderWatcher, ProcessResult, WatcherConfig
from video_localizer.self_check import RunSelfCheck
from video_localizer.status_window import build_snapshot, read_snapshot


def make_config(tmp_path: Path, *, stable_checks: int = 2) -> WatcherConfig:
    return WatcherConfig(
        project_root=tmp_path,
        input_dir=tmp_path / "input",
        output_dir=tmp_path / "output",
        runs_dir=tmp_path / "runs",
        profiles_path=tmp_path / "profiles.yaml",
        state_path=tmp_path / ".watcher" / "state.json",
        log_path=tmp_path / ".watcher" / "watcher.log",
        stable_checks=stable_checks,
        poll_seconds=1,
    )


def test_watcher_baselines_existing_files_and_processes_new_stable_file(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.input_dir.mkdir()
    (config.input_dir / "existing.mp4").write_bytes(b"existing")
    calls: list[str] = []

    def processor(source: Path, output: Path) -> ProcessResult:
        calls.append(source.name)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"localized")
        return ProcessResult(True, "completed in test")

    watcher = FolderWatcher(config, processor=processor)
    assert watcher.initialize_baseline() == 1
    watcher.scan_once()
    watcher.scan_once()
    assert calls == []

    (config.input_dir / "new video.mp4").write_bytes(b"new")
    assert watcher.scan_once() == []
    events = watcher.scan_once()

    assert calls == ["new video.mp4"]
    assert events == [f"Completed new video.mp4: {config.output_dir / 'new video.localized.mp4'}"]
    assert (config.output_dir / "new video.localized.mp4").read_bytes() == b"localized"
    state = json.loads(config.state_path.read_text(encoding="utf-8"))
    assert state["files"]["existing.mp4"]["status"] == "baseline"
    assert state["files"]["new video.mp4"]["status"] == "completed"


def test_watcher_does_not_repeat_failed_file_until_it_changes(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    attempts: list[int] = []

    def processor(source: Path, output: Path) -> ProcessResult:
        attempts.append(source.stat().st_size)
        return ProcessResult(False, "provider failed")

    watcher = FolderWatcher(config, processor=processor)
    watcher.initialize_baseline()
    source = config.input_dir / "new.mp4"
    source.write_bytes(b"first")

    watcher.scan_once()
    watcher.scan_once()
    watcher.scan_once()
    watcher.scan_once()
    assert attempts == [5]

    source.write_bytes(b"second version")
    watcher.scan_once()
    watcher.scan_once()
    assert attempts == [5, 14]

    state = json.loads(config.state_path.read_text(encoding="utf-8"))
    assert state["files"]["new.mp4"]["status"] == "failed"
    assert state["files"]["new.mp4"]["message"] == "provider failed"


def test_watcher_skips_new_file_when_output_already_exists(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    calls: list[str] = []

    def processor(source: Path, output: Path) -> ProcessResult:
        calls.append(source.name)
        return ProcessResult(True, "should not run")

    watcher = FolderWatcher(config, processor=processor)
    watcher.initialize_baseline()
    config.input_dir.mkdir(exist_ok=True)
    config.output_dir.mkdir()
    (config.input_dir / "new.mp4").write_bytes(b"new")
    (config.output_dir / "new.localized.mp4").write_bytes(b"existing output")

    watcher.scan_once()
    events = watcher.scan_once()

    assert calls == []
    assert events == ["Skipped new.mp4: output already exists."]
    state = json.loads(config.state_path.read_text(encoding="utf-8"))
    assert state["files"]["new.mp4"]["status"] == "skipped"


def test_watcher_uses_target_language_in_non_english_output(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config = replace(config, target_lang="es")

    def processor(source: Path, output: Path) -> ProcessResult:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"localized")
        return ProcessResult(True, "completed in Spanish")

    watcher = FolderWatcher(config, processor=processor)
    watcher.initialize_baseline()
    source = config.input_dir / "new.mp4"
    source.write_bytes(b"new")

    watcher.scan_once()
    watcher.scan_once()

    expected = config.output_dir / "new.localized.es.mp4"
    assert expected.exists()
    state = json.loads(config.state_path.read_text(encoding="utf-8"))
    assert state["files"]["new.mp4"]["target_language"] == "es"


def test_watcher_does_not_charge_old_files_again_after_language_change(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    calls: list[str] = []

    def processor(source: Path, output: Path) -> ProcessResult:
        calls.append(source.name)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"localized")
        return ProcessResult(True, "completed")

    english_watcher = FolderWatcher(config, processor=processor)
    english_watcher.initialize_baseline()
    source = config.input_dir / "new.mp4"
    source.write_bytes(b"new")
    english_watcher.scan_once()
    english_watcher.scan_once()
    assert calls == ["new.mp4"]

    spanish_watcher = FolderWatcher(
        replace(config, target_lang="es"),
        processor=processor,
    )
    spanish_watcher.scan_once()
    spanish_watcher.scan_once()

    assert calls == ["new.mp4"]


def test_status_snapshot_shows_latest_failure_and_watcher_health() -> None:
    state = {
        "files": {
            "old.mp4": {
                "name": "old.mp4",
                "status": "completed",
                "updated_at": "2026-07-14T01:00:00+00:00",
            },
            "new.mp4": {
                "name": "new.mp4",
                "status": "failed",
                "updated_at": "2026-07-14T02:00:00+00:00",
                "message": "Insufficient credits.",
                "output": "output/new.localized.mp4",
            },
        }
    }

    snapshot = build_snapshot(state, watcher_running=True)

    assert snapshot.watcher_running is True
    assert snapshot.job_status == "failed"
    assert snapshot.video_name == "new.mp4"
    assert snapshot.message == "Insufficient credits."


def test_status_snapshot_prioritizes_processing_video() -> None:
    state = {
        "files": {
            "failed.mp4": {
                "name": "failed.mp4",
                "status": "failed",
                "updated_at": "2026-07-14T03:00:00+00:00",
            },
            "active.mp4": {
                "name": "active.mp4",
                "status": "processing",
                "updated_at": "2026-07-14T02:00:00+00:00",
                "message": "Localization started.",
            },
        }
    }

    snapshot = build_snapshot(state, watcher_running=True)

    assert snapshot.job_status == "processing"
    assert snapshot.video_name == "active.mp4"


def test_status_window_shows_live_self_check_stage(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    source = input_dir / "active.mp4"
    source.write_bytes(b"video")
    state_dir = tmp_path / ".video-localizer-watcher"
    state_dir.mkdir()
    state_dir.joinpath("state.json").write_text(
        json.dumps(
            {
                "files": {
                    "active.mp4": {
                        "name": "active.mp4",
                        "status": "processing",
                        "updated_at": "2026-08-10T00:00:00+00:00",
                        "message": "Localization started.",
                    }
                },
                "watcher": {"pid": os.getpid()},
            }
        ),
        encoding="utf-8",
    )
    check = RunSelfCheck(
        tmp_path / "runs" / "job-1" / "self-check.json",
        job_id="job-1",
        source=source,
    )
    check.pass_stage("preflight", "Source is valid.")
    check.start("cloned_voice", "Generating cloned narration.")

    snapshot = read_snapshot(tmp_path)

    assert snapshot.job_status == "processing"
    assert snapshot.video_name == "active.mp4"
    assert snapshot.message == "Self-checking: cloned voice (1 passed)"
