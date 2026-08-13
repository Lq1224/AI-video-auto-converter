from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from video_localizer.errors import ConfigurationError, ProviderError
from video_localizer.job_store import JobStore
from video_localizer.models import ProviderResult, Segment
from video_localizer.providers.base import SubtitleGenerator
from video_localizer.subtitles import write_srt, write_vtt


class SpeechmaticsSubtitleGenerator(SubtitleGenerator):
    name = "speechmatics-translated-subtitles"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        source_language: str,
        model: str,
        poll_seconds: float,
        timeout_seconds: float,
    ):
        if not api_key:
            raise ConfigurationError(
                "SPEECHMATICS_API_KEY is required when SUBTITLE_PROVIDER=speechmatics."
            )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.source_language = source_language
        self.model = model
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds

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
    ) -> ProviderResult:
        async with httpx.AsyncClient(timeout=180) as client:
            speechmatics_job_id = await self._submit_job(
                client,
                audio_path=audio_path,
                target_language=target_language,
                idempotency_key=job_id,
            )
            await self._poll_job(client, speechmatics_job_id)
            transcript = await self._get_transcript(client, speechmatics_job_id)

        JobStore.write_json(json_path, transcript)
        segments = _translated_segments(transcript, target_language)
        if not segments:
            raise ProviderError(
                "Speechmatics returned no translated subtitle segments. "
                "Check source language, target language, and translation support."
            )

        write_srt(srt_path, segments)
        write_vtt(vtt_path, segments)
        return ProviderResult(
            provider=self.name,
            metadata={
                "speechmatics_job_id": speechmatics_job_id,
                "source_language": self.source_language,
                "target_language": target_language,
                "model": self.model,
                "segments": len(segments),
                "srt_path": str(srt_path),
                "vtt_path": str(vtt_path),
                "json_path": str(json_path),
            },
        )

    async def _submit_job(
        self,
        client: httpx.AsyncClient,
        *,
        audio_path: Path,
        target_language: str,
        idempotency_key: str,
    ) -> str:
        config = {
            "type": "transcription",
            "transcription_config": {
                "language": self.source_language,
                "model": self.model,
            },
            "translation_config": {
                "target_languages": [target_language],
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Idempotency-Key": f"subtitles-{idempotency_key}",
        }
        with audio_path.open("rb") as file:
            files = {"data_file": (audio_path.name, file, "audio/wav")}
            data = {"config": json.dumps(config)}
            response = await client.post(
                f"{self.base_url}/jobs/",
                headers=headers,
                data=data,
                files=files,
            )
        _raise_for_provider(response, "Speechmatics job submission")
        payload = response.json()
        job_id = payload.get("id") or payload.get("job", {}).get("id")
        if not job_id:
            raise ProviderError(f"Speechmatics did not return a job id: {payload}")
        return str(job_id)

    async def _poll_job(self, client: httpx.AsyncClient, speechmatics_job_id: str) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        deadline = time.monotonic() + self.timeout_seconds
        last_payload: dict[str, Any] = {}

        while time.monotonic() < deadline:
            response = await client.get(
                f"{self.base_url}/jobs/{speechmatics_job_id}",
                headers=headers,
            )
            _raise_for_provider(response, "Speechmatics job polling")
            payload = response.json()
            last_payload = payload
            status = (
                payload.get("job", {}).get("status")
                or payload.get("status")
                or payload.get("job", {}).get("job_status")
            )
            if status in {"done", "completed"}:
                return
            if status in {"rejected", "failed"}:
                raise ProviderError(f"Speechmatics subtitle job failed: {payload}")
            await asyncio.sleep(self.poll_seconds)

        raise ProviderError(
            f"Speechmatics subtitle job timed out for job_id={speechmatics_job_id}: {last_payload}"
        )

    async def _get_transcript(
        self,
        client: httpx.AsyncClient,
        speechmatics_job_id: str,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        response = await client.get(
            f"{self.base_url}/jobs/{speechmatics_job_id}/transcript",
            headers=headers,
            params={"format": "json-v2"},
        )
        _raise_for_provider(response, "Speechmatics transcript fetch")
        return response.json()


def _translated_segments(payload: dict[str, Any], target_language: str) -> list[Segment]:
    translations = payload.get("translations") or {}
    items = translations.get(target_language) or translations.get(target_language.lower()) or []
    segments: list[Segment] = []

    for item in items:
        text = str(item.get("content") or item.get("text") or "").strip()
        if not text:
            continue
        try:
            start = float(item.get("start_time", item.get("start", 0)))
            end = float(item.get("end_time", item.get("end", start + 1)))
        except (TypeError, ValueError):
            continue
        segments.append(Segment(start=start, end=end, text=text))

    return _merge_punctuation(segments)


def _merge_punctuation(segments: list[Segment]) -> list[Segment]:
    merged: list[Segment] = []
    for segment in segments:
        if segment.text in {".", ",", "?", "!", ":", ";"} and merged:
            previous = merged[-1]
            merged[-1] = Segment(
                start=previous.start,
                end=segment.end,
                text=f"{previous.text}{segment.text}",
                speaker=previous.speaker,
            )
        else:
            merged.append(segment)
    return merged


def _raise_for_provider(response: httpx.Response, label: str) -> None:
    if response.is_success:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    raise ProviderError(f"{label} failed with HTTP {response.status_code}: {detail}")
