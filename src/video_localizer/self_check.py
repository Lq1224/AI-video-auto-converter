from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunSelfCheck:
    """Persist an atomic, human-readable health record throughout one run."""

    def __init__(self, path: Path, *, job_id: str, source: Path) -> None:
        self.path = path
        self.payload: dict[str, Any] = {
            "version": 1,
            "job_id": job_id,
            "source": str(source),
            "status": "running",
            "current_stage": None,
            "started_at": _now(),
            "updated_at": _now(),
            "stages": [],
            "summary": {"passed": 0, "warnings": 0, "failed": 0},
        }
        self._write()

    def start(self, name: str, message: str) -> None:
        stage = self._stage(name)
        stage.update(
            {
                "name": name,
                "status": "running",
                "message": message,
                "started_at": stage.get("started_at") or _now(),
            }
        )
        stage.pop("finished_at", None)
        stage.pop("details", None)
        self.payload["status"] = "running"
        self.payload["current_stage"] = name
        self._write()

    @contextmanager
    def monitor(self, name: str, message: str):
        """Mark an escaped exception as a failed in-process checkpoint."""

        self.start(name, message)
        try:
            yield
        except Exception as exc:
            self.fail_stage(
                name,
                f"{type(exc).__name__}: {exc}",
                {"exception_type": type(exc).__name__},
            )
            raise

    def pass_stage(
        self,
        name: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self._finish_stage(name, "passed", message, details)

    def warn_stage(
        self,
        name: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self._finish_stage(name, "warning", message, details)

    def fail_stage(
        self,
        name: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self._finish_stage(name, "failed", message, details)
        self.payload["status"] = "failed"
        self.payload["current_stage"] = name
        self._write()

    def complete(self, *, degraded: bool, output: Path) -> None:
        self.payload.update(
            {
                "status": "completed_with_warnings" if degraded else "completed",
                "current_stage": None,
                "finished_at": _now(),
                "output": str(output),
            }
        )
        self._write()

    def _finish_stage(
        self,
        name: str,
        status: str,
        message: str,
        details: dict[str, Any] | None,
    ) -> None:
        stage = self._stage(name)
        stage.update(
            {
                "name": name,
                "status": status,
                "message": message,
                "started_at": stage.get("started_at") or _now(),
                "finished_at": _now(),
            }
        )
        if details is not None:
            stage["details"] = details
        self.payload["current_stage"] = None
        self._write()

    def _stage(self, name: str) -> dict[str, Any]:
        stages = self.payload["stages"]
        for stage in stages:
            if stage.get("name") == name:
                return stage
        stage: dict[str, Any] = {"name": name}
        stages.append(stage)
        return stage

    def _write(self) -> None:
        stages = self.payload["stages"]
        self.payload["updated_at"] = _now()
        self.payload["summary"] = {
            "passed": sum(stage.get("status") == "passed" for stage in stages),
            "warnings": sum(stage.get("status") == "warning" for stage in stages),
            "failed": sum(stage.get("status") == "failed" for stage in stages),
            "total": len(stages),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)


def latest_self_check(
    runs_dir: Path,
    *,
    source: Path | None = None,
) -> dict[str, Any] | None:
    candidates = sorted(
        runs_dir.glob("*/self-check.json"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            if source is not None:
                try:
                    recorded_source = Path(str(payload.get("source") or "")).resolve()
                except OSError:
                    continue
                if recorded_source != source.resolve():
                    continue
            payload["self_check_path"] = str(path)
            return payload
    return None


def mark_latest_running_self_check_failed(
    runs_dir: Path,
    error: str,
    *,
    source: Path | None = None,
) -> Path | None:
    payload = latest_self_check(runs_dir, source=source)
    if not payload or payload.get("status") != "running":
        return None
    path = Path(str(payload.pop("self_check_path")))
    current_stage = payload.get("current_stage")
    stages = payload.get("stages")
    if isinstance(stages, list) and current_stage:
        for stage in stages:
            if isinstance(stage, dict) and stage.get("name") == current_stage:
                stage.update(
                    {
                        "status": "failed",
                        "message": error,
                        "finished_at": _now(),
                    }
                )
                break
    payload.update(
        {
            "status": "failed",
            "finished_at": _now(),
            "updated_at": _now(),
        }
    )
    if isinstance(stages, list):
        payload["summary"] = {
            "passed": sum(stage.get("status") == "passed" for stage in stages),
            "warnings": sum(stage.get("status") == "warning" for stage in stages),
            "failed": sum(stage.get("status") == "failed" for stage in stages),
            "total": len(stages),
        }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path
