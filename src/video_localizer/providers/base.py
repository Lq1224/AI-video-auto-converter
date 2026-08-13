from __future__ import annotations

from pathlib import Path
from typing import Protocol

from video_localizer.models import Profile, ProviderResult, Transcript, Translation


class Transcriber(Protocol):
    @property
    def name(self) -> str: ...

    async def transcribe(self, audio_path: Path) -> Transcript: ...


class Translator(Protocol):
    @property
    def name(self) -> str: ...

    async def translate(self, transcript: Transcript, target_language: str) -> Translation: ...


class VoiceGenerator(Protocol):
    @property
    def name(self) -> str: ...

    async def synthesize(
        self,
        translation: Translation,
        voice_profile: Profile,
        output_path: Path,
    ) -> ProviderResult: ...


class FaceRenderer(Protocol):
    @property
    def name(self) -> str: ...

    async def render(
        self,
        *,
        source_video: Path,
        voice_audio: Path,
        translation: Translation,
        face_profile: Profile,
        output_path: Path,
        job_id: str,
    ) -> ProviderResult: ...


class LipSyncer(Protocol):
    @property
    def name(self) -> str: ...

    async def sync(
        self,
        *,
        video_path: Path,
        audio_path: Path,
        output_path: Path,
        job_id: str,
    ) -> ProviderResult: ...


class SubtitleGenerator(Protocol):
    @property
    def name(self) -> str: ...

    async def generate(
        self,
        *,
        audio_path: Path,
        target_language: str,
        srt_path: Path,
        vtt_path: Path,
        json_path: Path,
        job_id: str,
        dubbed_audio_path: Path | None = None,
    ) -> ProviderResult: ...
