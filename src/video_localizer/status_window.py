from __future__ import annotations

import ctypes
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import typer

from video_localizer.self_check import latest_self_check


STATUS_COLORS = {
    "waiting": ("#1f6feb", "white"),
    "processing": ("#d97706", "white"),
    "completed": ("#16803a", "white"),
    "failed": ("#c62828", "white"),
    "skipped": ("#6b7280", "white"),
    "interrupted": ("#c62828", "white"),
    "stopped": ("#c62828", "white"),
}


@dataclass(frozen=True)
class StatusSnapshot:
    watcher_running: bool
    job_status: str
    video_name: str
    message: str
    output_path: str
    updated_at: str


def _process_is_alive(pid: object) -> bool:
    try:
        process_id = int(pid)
    except (TypeError, ValueError):
        return False
    if process_id <= 0:
        return False
    if os.name == "nt":
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(  # type: ignore[attr-defined]
            process_query_limited_information,
            False,
            process_id,
        )
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
        return True
    try:
        os.kill(process_id, 0)
    except (OSError, PermissionError):
        return False
    return True


def build_snapshot(state: dict, *, watcher_running: bool) -> StatusSnapshot:
    files = [entry for entry in state.get("files", {}).values() if isinstance(entry, dict)]
    processing = [entry for entry in files if entry.get("status") == "processing"]
    actionable = [entry for entry in files if entry.get("status") != "baseline"]
    candidates = processing or actionable
    latest = max(candidates, key=lambda entry: str(entry.get("updated_at", "")), default={})

    if processing:
        status = "processing"
    elif latest:
        status = str(latest.get("status", "waiting"))
    else:
        status = "waiting"

    message = str(latest.get("message", "Waiting for a new video."))
    if not watcher_running and not processing:
        runtime_message = state.get("watcher", {}).get("message")
        if runtime_message and not latest:
            message = str(runtime_message)

    return StatusSnapshot(
        watcher_running=watcher_running,
        job_status=status,
        video_name=str(latest.get("name", "No new video yet")),
        message=message,
        output_path=str(latest.get("output", "")),
        updated_at=str(latest.get("updated_at", "")),
    )


def read_snapshot(project_root: Path) -> StatusSnapshot:
    state_path = project_root / ".video-localizer-watcher" / "state.json"
    if not state_path.exists():
        return StatusSnapshot(False, "waiting", "No new video yet", "Watcher is not installed.", "", "")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return StatusSnapshot(False, "failed", "Status unavailable", f"Could not read status: {exc}", "", "")
    runtime = state.get("watcher", {})
    snapshot = build_snapshot(state, watcher_running=_process_is_alive(runtime.get("pid")))
    if snapshot.job_status != "processing" or not snapshot.video_name:
        return snapshot

    progress = latest_self_check(
        project_root / "runs",
        source=project_root / "input" / snapshot.video_name,
    )
    if not progress or progress.get("status") != "running":
        return snapshot
    current_stage = str(progress.get("current_stage") or "starting").replace("_", " ")
    summary = progress.get("summary") if isinstance(progress.get("summary"), dict) else {}
    passed = int(summary.get("passed") or 0)
    warnings = int(summary.get("warnings") or 0)
    message = f"Self-checking: {current_stage} ({passed} passed"
    if warnings:
        message += f", {warnings} warning{'s' if warnings != 1 else ''}"
    message += ")"
    return StatusSnapshot(
        watcher_running=snapshot.watcher_running,
        job_status=snapshot.job_status,
        video_name=snapshot.video_name,
        message=message,
        output_path=snapshot.output_path,
        updated_at=str(progress.get("updated_at") or snapshot.updated_at),
    )


def _local_time(timestamp: str) -> str:
    if not timestamp:
        return "—"
    try:
        return datetime.fromisoformat(timestamp).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return timestamp


class StatusWindow:
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.root = tk.Tk()
        self.root.title("AI Video Localizer Status")
        self.root.geometry("760x470")
        self.root.minsize(620, 420)
        self.root.configure(bg="#f4f6f8")

        style = ttk.Style(self.root)
        style.configure("TButton", font=("Segoe UI", 10), padding=8)
        style.configure("TCheckbutton", background="#f4f6f8", font=("Segoe UI", 9))

        frame = tk.Frame(self.root, bg="#f4f6f8", padx=24, pady=20)
        frame.pack(fill="both", expand=True)

        tk.Label(
            frame,
            text="AI Video Localizer",
            font=("Segoe UI Semibold", 20),
            bg="#f4f6f8",
            fg="#17202a",
        ).pack(anchor="w")
        tk.Label(
            frame,
            text="The background watcher continues running when this window is closed.",
            font=("Segoe UI", 10),
            bg="#f4f6f8",
            fg="#5f6b76",
        ).pack(anchor="w", pady=(2, 18))

        badges = tk.Frame(frame, bg="#f4f6f8")
        badges.pack(fill="x")
        self.watcher_badge = tk.Label(
            badges,
            font=("Segoe UI Semibold", 11),
            padx=14,
            pady=8,
        )
        self.watcher_badge.pack(side="left")
        self.job_badge = tk.Label(
            badges,
            font=("Segoe UI Semibold", 11),
            padx=14,
            pady=8,
        )
        self.job_badge.pack(side="left", padx=(10, 0))

        card = tk.Frame(frame, bg="white", padx=18, pady=16, highlightthickness=1, highlightbackground="#d9dee3")
        card.pack(fill="both", expand=True, pady=(18, 14))

        self.video_value = self._field(card, "Video")
        self.message_value = self._field(card, "Status message", wraplength=670)
        self.output_value = self._field(card, "Output")
        self.updated_value = self._field(card, "Last update")

        buttons = tk.Frame(frame, bg="#f4f6f8")
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Open input folder", command=lambda: self._open(self.project_root / "input")).pack(side="left")
        ttk.Button(buttons, text="Open output folder", command=lambda: self._open(self.project_root / "output")).pack(side="left", padx=8)
        ttk.Button(
            buttons,
            text="Open log",
            command=lambda: self._open(self.project_root / ".video-localizer-watcher" / "watcher.log"),
        ).pack(side="left")

        self.topmost = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            buttons,
            text="Keep on top",
            variable=self.topmost,
            command=lambda: self.root.attributes("-topmost", self.topmost.get()),
        ).pack(side="right")

        self._refresh()

    def _field(self, parent: tk.Widget, heading: str, *, wraplength: int = 0) -> tk.Label:
        tk.Label(
            parent,
            text=heading,
            font=("Segoe UI Semibold", 9),
            bg="white",
            fg="#5f6b76",
        ).pack(anchor="w")
        value = tk.Label(
            parent,
            text="—",
            font=("Segoe UI", 10),
            bg="white",
            fg="#17202a",
            justify="left",
            anchor="w",
            wraplength=wraplength,
        )
        value.pack(anchor="w", fill="x", pady=(2, 12))
        return value

    def _open(self, path: Path) -> None:
        try:
            if path.suffix == "":
                path.mkdir(parents=True, exist_ok=True)
            os.startfile(path)  # type: ignore[attr-defined]
        except OSError as exc:
            messagebox.showerror("Could not open", f"{path}\n\n{exc}")

    def _refresh(self) -> None:
        snapshot = read_snapshot(self.project_root)
        if snapshot.watcher_running:
            self.watcher_badge.configure(text="WATCHER RUNNING", bg="#16803a", fg="white")
        else:
            self.watcher_badge.configure(text="WATCHER NOT RUNNING", bg="#c62828", fg="white")

        job_color, job_text_color = STATUS_COLORS.get(
            snapshot.job_status,
            STATUS_COLORS["waiting"],
        )
        self.job_badge.configure(
            text=snapshot.job_status.upper(),
            bg=job_color,
            fg=job_text_color,
        )
        self.video_value.configure(text=snapshot.video_name)
        self.message_value.configure(text=snapshot.message or "—")
        self.output_value.configure(text=snapshot.output_path or "—")
        self.updated_value.configure(text=_local_time(snapshot.updated_at))
        self.root.after(2000, self._refresh)

    def run(self) -> None:
        self.root.mainloop()


def show_status(
    project_root: Path = typer.Option(Path.cwd(), "--project-root"),
) -> None:
    StatusWindow(project_root.resolve()).run()


def main() -> None:
    typer.run(show_status)


if __name__ == "__main__":
    main()
