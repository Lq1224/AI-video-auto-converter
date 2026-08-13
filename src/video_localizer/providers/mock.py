from __future__ import annotations

import shutil
import wave
from pathlib import Path

from video_localizer.models import Profile, ProviderResult, Segment, Transcript, Translation
from video_localizer.languages import base_language
from video_localizer.providers.base import FaceRenderer, Transcriber, Translator, VoiceGenerator


class MockTranscriber(Transcriber):
    name = "mock-transcriber"

    async def transcribe(self, audio_path: Path) -> Transcript:
        return Transcript(
            language="zh",
            text="你好，欢迎观看这个测试视频。",
            segments=[Segment(start=0.0, end=2.5, text="你好，欢迎观看这个测试视频。")],
            provider_metadata={"audio_path": str(audio_path)},
        )


class MockTranslator(Translator):
    name = "mock-translator"

    async def translate(self, transcript: Transcript, target_language: str) -> Translation:
        translated_text = {
            "de": "Hallo, willkommen zu diesem Testvideo.",
            "es": "Hola, te damos la bienvenida a este video de prueba.",
            "fr": "Bonjour, bienvenue dans cette vidéo de test.",
        }.get(base_language(target_language), "Hello, welcome to this test video.")
        return Translation(
            source_language=transcript.language,
            target_language=target_language,
            text=translated_text,
            segments=[
                Segment(start=segment.start, end=segment.end, text=translated_text)
                for segment in transcript.segments
            ],
            provider_metadata={"source_text": transcript.text},
        )


class MockVoiceGenerator(VoiceGenerator):
    name = "mock-voice-generator"

    async def synthesize(
        self,
        translation: Translation,
        voice_profile: Profile,
        output_path: Path,
    ) -> ProviderResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(44100)
            audio.writeframes(b"\x00\x00" * 44100)
        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "voice_profile_provider": voice_profile.provider,
                "voice_asset_id": voice_profile.provider_asset_id,
                "text_length": len(translation.text),
            },
        )


class MockFaceRenderer(FaceRenderer):
    name = "mock-face-renderer"

    async def render(
        self,
        *,
        source_video: Path,
        voice_audio: Path,
        translation: Translation,
        face_profile: Profile,
        output_path: Path,
        job_id: str,
    ) -> ProviderResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_video, output_path)
        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "face_profile_provider": face_profile.provider,
                "face_asset_id": face_profile.provider_asset_id,
                "voice_audio": str(voice_audio),
                "job_id": job_id,
                "target_language": translation.target_language,
            },
        )
