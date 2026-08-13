from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def profiles_file(tmp_path: Path) -> Path:
    path = tmp_path / "profiles.yaml"
    path.write_text(
        """
voice_profiles:
  target_voice:
    provider: elevenlabs
    provider_asset_id: voice-123
    sample_path: assets/voices/target.wav
    consent:
      owner_id: person-001
      owner_name: Test Owner
      consent_timestamp: "2026-07-08T00:00:00Z"
      allowed_languages: ["en"]
      allowed_usage: ["localization", "voice_clone"]
      source_sample_path: assets/voices/target.wav
      provider_asset_id: voice-123
      expires_at: null
face_profiles:
  target_face:
    provider: heygen
    provider_asset_id: avatar-123
    sample_path: assets/faces/target.mp4
    consent:
      owner_id: person-001
      owner_name: Test Owner
      consent_timestamp: "2026-07-08T00:00:00Z"
      allowed_languages: ["en"]
      allowed_usage: ["localization", "face_render", "lip_sync"]
      source_sample_path: assets/faces/target.mp4
      provider_asset_id: avatar-123
      expires_at: null
""",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def fixture_video(tmp_path: Path) -> Path:
    video = tmp_path / "source.mp4"
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=320x180:rate=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(video),
    ]
    subprocess.run(command, check=True, capture_output=True)
    return video
