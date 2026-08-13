from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from video_localizer.models import JobPaths
from video_localizer.languages import safe_language_suffix


class JobStore:
    def __init__(self, runs_dir: Path):
        self.runs_dir = runs_dir

    def create(self, input_path: Path, target_language: str = "en") -> JobPaths:
        job_id = uuid.uuid4().hex[:12]
        root = self.runs_dir / job_id
        source_dir = root / "source"
        audio_dir = root / "audio"
        source_dir.mkdir(parents=True, exist_ok=False)
        audio_dir.mkdir(parents=True, exist_ok=True)

        source_video = source_dir / f"source{input_path.suffix.lower()}"
        shutil.copy2(input_path, source_video)

        language = safe_language_suffix(target_language)
        return JobPaths(
            job_id=job_id,
            root=root,
            source_dir=source_dir,
            audio_dir=audio_dir,
            source_video=source_video,
            extracted_audio=audio_dir / "source.wav",
            transcript_json=root / "transcript.json",
            translation_json=root / "translation.json",
            subtitles_json=root / f"subtitles.{language}.json",
            subtitles_srt=root / f"subtitles.{language}.srt",
            subtitles_vtt=root / f"subtitles.{language}.vtt",
            subtitled_video=root / "subtitled.mp4",
            voice_audio=root / "voice.wav",
            render_video=root / "render.mp4",
            final_video=root / "final.mp4",
            report_json=root / "report.json",
        )

    @staticmethod
    def write_json(path: Path, payload: BaseModel | dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, BaseModel):
            data = payload.model_dump(mode="json")
        else:
            data = payload
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
