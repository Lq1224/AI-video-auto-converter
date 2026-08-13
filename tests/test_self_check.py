from __future__ import annotations

import json
from pathlib import Path

from video_localizer.self_check import (
    RunSelfCheck,
    latest_self_check,
    mark_latest_running_self_check_failed,
)


def test_run_self_check_records_live_progress_and_completion(tmp_path: Path) -> None:
    source = tmp_path / "input.mp4"
    source.write_bytes(b"video")
    path = tmp_path / "runs" / "job-1" / "self-check.json"
    check = RunSelfCheck(path, job_id="job-1", source=source)

    check.start("preflight", "Checking source.")
    running = json.loads(path.read_text(encoding="utf-8"))
    assert running["status"] == "running"
    assert running["current_stage"] == "preflight"

    check.pass_stage("preflight", "Source is valid.")
    check.warn_stage("lip_sync", "Original motion retained.")
    check.complete(degraded=True, output=tmp_path / "output.mp4")

    completed = latest_self_check(tmp_path / "runs", source=source)
    assert completed is not None
    assert completed["status"] == "completed_with_warnings"
    assert completed["summary"] == {
        "passed": 1,
        "warnings": 1,
        "failed": 0,
        "total": 2,
    }


def test_watcher_can_mark_an_escaped_stage_failure(tmp_path: Path) -> None:
    source = tmp_path / "input.mp4"
    source.write_bytes(b"video")
    path = tmp_path / "runs" / "job-1" / "self-check.json"
    check = RunSelfCheck(path, job_id="job-1", source=source)
    check.start("cloned_voice", "Generating cloned narration.")

    marked = mark_latest_running_self_check_failed(
        tmp_path / "runs",
        "ElevenLabs request failed",
        source=source,
    )

    assert marked == path
    failed = json.loads(path.read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["current_stage"] == "cloned_voice"
    assert failed["summary"]["failed"] == 1
    assert failed["stages"][0]["message"] == "ElevenLabs request failed"
