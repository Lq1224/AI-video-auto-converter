from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable

import typer
from dotenv import load_dotenv

from video_localizer.cli import SUPPORTED_VIDEO_SUFFIXES, localized_output_name
from video_localizer.config import Settings
from video_localizer.languages import normalize_target_language
from video_localizer.self_check import mark_latest_running_self_check_failed


TERMINAL_STATUSES = {"baseline", "completed", "failed", "interrupted", "skipped"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _signature(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _same_signature(entry: dict, signature: dict[str, int]) -> bool:
    return entry.get("size") == signature["size"] and entry.get("mtime_ns") == signature["mtime_ns"]


@dataclass(frozen=True)
class WatcherConfig:
    project_root: Path
    input_dir: Path
    output_dir: Path
    runs_dir: Path
    profiles_path: Path
    state_path: Path
    log_path: Path
    target_lang: str = "en"
    voice_profile: str = "target_voice"
    face_profile: str = "target_face"
    provider_mode: str = "real"
    subtitle_mode: str = "burn"
    poll_seconds: float = 5.0
    stable_checks: int = 3


@dataclass(frozen=True)
class ProcessResult:
    success: bool
    details: str


Processor = Callable[[Path, Path], ProcessResult]


class FolderWatcher:
    def __init__(self, config: WatcherConfig, processor: Processor | None = None):
        self.config = config
        self.processor = processor or self._run_localizer
        self.state = self._load_state()
        self.observed: dict[str, tuple[dict[str, int], int]] = {}
        self.logger = _configure_logging(config.log_path)

    def _load_state(self) -> dict:
        if not self.config.state_path.exists():
            return {"version": 1, "initialized": False, "files": {}}
        try:
            state = json.loads(self.config.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read watcher state: {self.config.state_path}: {exc}") from exc
        if not isinstance(state.get("files"), dict):
            raise RuntimeError(f"Invalid watcher state: {self.config.state_path}")
        return state

    def _save_state(self) -> None:
        self.config.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.config.state_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.config.state_path)

    def _set_watcher_status(
        self,
        status: str,
        message: str,
        *,
        current_file: str | None = None,
    ) -> None:
        runtime = self.state.setdefault("watcher", {})
        runtime.update(
            {
                "status": status,
                "pid": os.getpid(),
                "started_at": runtime.get("started_at", _now()),
                "heartbeat_at": _now(),
                "message": message,
            }
        )
        if current_file is None:
            runtime.pop("current_file", None)
        else:
            runtime["current_file"] = current_file
        self._save_state()

    def _video_files(self) -> list[Path]:
        self.config.input_dir.mkdir(parents=True, exist_ok=True)
        return sorted(
            (
                path
                for path in self.config.input_dir.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_SUFFIXES
            ),
            key=lambda path: path.name.casefold(),
        )

    def initialize_baseline(self) -> int:
        if self.state.get("initialized"):
            self.logger.info("Watcher state is already initialized; keeping existing history.")
            return 0

        videos = self._video_files()
        for video in videos:
            signature = _signature(video)
            output_path = self._planned_output(video)
            self.state["files"][video.name.casefold()] = {
                "name": video.name,
                **signature,
                "status": "baseline",
                "target_language": self.config.target_lang,
                "output": str(output_path),
                "updated_at": _now(),
                "message": "Present when automatic watching was enabled; not processed.",
            }
        self.state["initialized"] = True
        self.state["initialized_at"] = _now()
        self._save_state()
        self.logger.info("Initialized watcher baseline with %d existing video(s).", len(videos))
        return len(videos)

    def prepare_for_run(self) -> None:
        if not self.state.get("initialized"):
            self.initialize_baseline()
        changed = False
        for entry in self.state["files"].values():
            if entry.get("status") == "processing":
                entry["status"] = "interrupted"
                entry["updated_at"] = _now()
                entry["message"] = (
                    "Watcher stopped during processing. Automatic retry is disabled to avoid "
                    "duplicate provider charges; modify or rename the source to retry."
                )
                changed = True
        if changed:
            self._save_state()

    def _planned_output(self, video: Path) -> Path:
        key = video.name.casefold()
        existing = self.state["files"].get(key)
        if existing and existing.get("output") and (
            existing.get("target_language", "en") == self.config.target_lang
        ):
            return Path(existing["output"])

        candidate = self.config.output_dir / localized_output_name(
            video.stem,
            self.config.target_lang,
        )
        used_outputs = {
            str(Path(entry["output"]).resolve()).casefold()
            for entry_key, entry in self.state["files"].items()
            if entry_key != key and entry.get("output")
        }
        if str(candidate.resolve()).casefold() not in used_outputs:
            return candidate

        suffix = video.suffix.lower().lstrip(".")
        candidate = self.config.output_dir / localized_output_name(
            f"{video.stem}-{suffix}",
            self.config.target_lang,
        )
        counter = 2
        while str(candidate.resolve()).casefold() in used_outputs:
            candidate = self.config.output_dir / localized_output_name(
                f"{video.stem}-{suffix}-{counter}",
                self.config.target_lang,
            )
            counter += 1
        return candidate

    def scan_once(self) -> list[str]:
        events: list[str] = []
        for video in self._video_files():
            key = video.name.casefold()
            try:
                signature = _signature(video)
            except OSError as exc:
                self.logger.warning("Could not inspect %s: %s", video, exc)
                continue

            entry = self.state["files"].get(key)
            if (
                entry
                and _same_signature(entry, signature)
                and entry.get("status") in TERMINAL_STATUSES
            ):
                self.observed.pop(key, None)
                continue

            previous_signature, count = self.observed.get(key, ({}, 0))
            if previous_signature == signature:
                count += 1
            else:
                count = 1
            self.observed[key] = (signature, count)
            if count < self.config.stable_checks:
                continue

            output_path = self._planned_output(video)
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            if output_path.exists():
                self.state["files"][key] = {
                    "name": video.name,
                    **signature,
                    "status": "skipped",
                    "target_language": self.config.target_lang,
                    "output": str(output_path),
                    "updated_at": _now(),
                    "message": "Output already exists; source was not reprocessed.",
                }
                self._save_state()
                self.observed.pop(key, None)
                message = f"Skipped {video.name}: output already exists."
                self.logger.info(message)
                events.append(message)
                continue

            self.state["files"][key] = {
                "name": video.name,
                **signature,
                "status": "processing",
                "target_language": self.config.target_lang,
                "output": str(output_path),
                "updated_at": _now(),
                "message": "Localization started.",
            }
            self.state["watcher"] = {
                **self.state.get("watcher", {}),
                "status": "processing",
                "pid": os.getpid(),
                "heartbeat_at": _now(),
                "message": f"Processing {video.name}",
                "current_file": video.name,
            }
            self._save_state()
            self.logger.info("Processing %s -> %s", video, output_path)
            try:
                result = self.processor(video, output_path)
            except Exception as exc:
                result = ProcessResult(False, f"{type(exc).__name__}: {exc}")
            status = "completed" if result.success and output_path.exists() else "failed"
            self.state["files"][key].update(
                {
                    "status": status,
                    "updated_at": _now(),
                    "message": result.details[-8000:],
                }
            )
            self.state["watcher"] = {
                **self.state.get("watcher", {}),
                "status": "waiting",
                "pid": os.getpid(),
                "heartbeat_at": _now(),
                "message": "Waiting for a new video.",
            }
            self.state["watcher"].pop("current_file", None)
            self._save_state()
            self.observed.pop(key, None)
            message = f"{status.capitalize()} {video.name}: {output_path}"
            if status == "completed":
                self.logger.info(message)
            else:
                self.logger.error("%s\n%s", message, result.details)
            events.append(message)
        return events

    def _run_localizer(self, video: Path, output_path: Path) -> ProcessResult:
        python_executable = Path(sys.executable)
        if python_executable.name.casefold() == "pythonw.exe":
            python_executable = python_executable.with_name("python.exe")
        command = [
            str(python_executable),
            "-m",
            "video_localizer.cli",
            "--input",
            str(video),
            "--target-lang",
            self.config.target_lang,
            "--voice-profile",
            self.config.voice_profile,
            "--face-profile",
            self.config.face_profile,
            "--profiles",
            str(self.config.profiles_path),
            "--runs-dir",
            str(self.config.runs_dir),
            "--provider-mode",
            self.config.provider_mode,
            "--subtitle-mode",
            self.config.subtitle_mode,
            "--out",
            str(output_path),
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            command,
            cwd=self.config.project_root,
            env=child_env,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
            creationflags=creationflags,
        )
        details = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
        if result.returncode != 0:
            mark_latest_running_self_check_failed(
                self.config.runs_dir,
                details[-2000:] or f"localize-video exited with {result.returncode}",
                source=video,
            )
            return ProcessResult(False, details or f"localize-video exited with {result.returncode}")
        if not output_path.exists():
            return ProcessResult(False, f"localize-video succeeded but output is missing: {output_path}")
        return ProcessResult(True, details or "Localization completed.")

    def run_forever(self) -> None:
        self.prepare_for_run()
        self._set_watcher_status("waiting", "Waiting for a new video.")
        self.logger.info(
            "Watching %s; outputs go to %s; poll=%ss stable_checks=%s",
            self.config.input_dir,
            self.config.output_dir,
            self.config.poll_seconds,
            self.config.stable_checks,
        )
        while True:
            try:
                self._set_watcher_status("waiting", "Waiting for a new video.")
                self.scan_once()
            except Exception as exc:
                self.logger.exception("Unexpected watcher scan error")
                self._set_watcher_status("error", f"Watcher error: {type(exc).__name__}: {exc}")
            time.sleep(self.config.poll_seconds)


def _configure_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"video_localizer.watcher.{log_path}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = RotatingFileHandler(
            log_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger


def watch_video_folder(
    project_root: Path = typer.Option(Path.cwd(), "--project-root"),
    input_dir: Path = typer.Option(Path("input"), "--input-dir"),
    output_dir: Path = typer.Option(Path("output"), "--output-dir"),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir"),
    profiles_path: Path = typer.Option(Path("profiles.yaml"), "--profiles"),
    voice_profile: str = typer.Option("target_voice", "--voice-profile"),
    face_profile: str = typer.Option("target_face", "--face-profile"),
    target_lang: str | None = typer.Option(
        None,
        "--target-lang",
        help="Target language code or name. Defaults to TARGET_LANGUAGE in .env, then en.",
    ),
    provider_mode: str = typer.Option("real", "--provider-mode"),
    subtitle_mode: str = typer.Option("burn", "--subtitle-mode"),
    poll_seconds: float = typer.Option(5.0, "--poll-seconds", min=1.0),
    stable_checks: int = typer.Option(3, "--stable-checks", min=2),
    initialize_only: bool = typer.Option(False, "--initialize-only"),
) -> None:
    root = project_root.resolve()
    load_dotenv(root / ".env")
    settings = Settings()
    try:
        selected_target_language = normalize_target_language(
            target_lang or settings.target_language
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    def rooted(path: Path) -> Path:
        return path.resolve() if path.is_absolute() else (root / path).resolve()

    runtime_dir = root / ".video-localizer-watcher"
    config = WatcherConfig(
        project_root=root,
        input_dir=rooted(input_dir),
        output_dir=rooted(output_dir),
        runs_dir=rooted(runs_dir),
        profiles_path=rooted(profiles_path),
        state_path=runtime_dir / "state.json",
        log_path=runtime_dir / "watcher.log",
        target_lang=selected_target_language,
        voice_profile=voice_profile,
        face_profile=face_profile,
        provider_mode=provider_mode,
        subtitle_mode=subtitle_mode,
        poll_seconds=poll_seconds,
        stable_checks=stable_checks,
    )
    watcher = FolderWatcher(config)
    if initialize_only:
        count = watcher.initialize_baseline()
        typer.echo(f"Watcher baseline initialized with {count} existing video(s).")
        return
    watcher.run_forever()


def main() -> None:
    typer.run(watch_video_folder)


if __name__ == "__main__":
    main()
