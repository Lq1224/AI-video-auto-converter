from __future__ import annotations

import asyncio
import time
from pathlib import Path
from uuid import uuid4

import httpx

from video_localizer.errors import ConfigurationError, ProviderError
from video_localizer.media import probe_video
from video_localizer.models import Profile, ProviderResult, Translation
from video_localizer.providers.base import FaceRenderer


class HeyGenFaceRenderer(FaceRenderer):
    name = "heygen-avatar-video"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        poll_seconds: float,
        timeout_seconds: float,
        resolution: str,
        aspect_ratio: str,
    ):
        if not api_key:
            raise ConfigurationError("HEYGEN_API_KEY is required for real provider mode.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self.resolution = resolution
        self.aspect_ratio = aspect_ratio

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
        async with httpx.AsyncClient(timeout=180) as client:
            await self._validate_avatar_look(client, face_profile.provider_asset_id)
            audio_asset_id = await self._upload_asset(client, voice_audio)
            video_id = await self._create_video(
                client,
                audio_asset_id=audio_asset_id,
                translation=translation,
                face_profile=face_profile,
                source_video=source_video,
                job_id=job_id,
            )
            video_url, details = await self._poll_video(client, video_id)
            await self._download_video(client, video_url, output_path)

        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "video_id": video_id,
                "audio_asset_id": audio_asset_id,
                "video_url": video_url,
                "source_video": str(source_video),
                "details": details,
            },
        )

    async def _validate_avatar_look(self, client: httpx.AsyncClient, avatar_id: str) -> None:
        headers = {"x-api-key": self.api_key}
        response = await client.get(f"{self.base_url}/v3/avatars/looks", headers=headers)
        _raise_for_provider(response, "HeyGen avatar look validation")
        data = response.json().get("data") or []
        looks = data if isinstance(data, list) else []
        if any(
            (look.get("id") or look.get("avatar_id") or look.get("look_id")) == avatar_id
            for look in looks
        ):
            return
        raise ProviderError(
            "HeyGen avatar not found in /v3/avatars/looks. "
            "Use a look-level ID, not an avatar group ID, in profiles.yaml."
        )

    async def _upload_asset(self, client: httpx.AsyncClient, audio_path: Path) -> str:
        headers = {"x-api-key": self.api_key, "Idempotency-Key": f"audio-{uuid4()}"}
        with audio_path.open("rb") as file:
            files = {"file": (audio_path.name, file, "audio/wav")}
            response = await client.post(f"{self.base_url}/v3/assets", headers=headers, files=files)
        _raise_for_provider(response, "HeyGen asset upload")
        asset_id = response.json().get("data", {}).get("asset_id")
        if not asset_id:
            raise ProviderError("HeyGen asset upload did not return data.asset_id.")
        return asset_id

    async def _create_video(
        self,
        client: httpx.AsyncClient,
        *,
        audio_asset_id: str,
        translation: Translation,
        face_profile: Profile,
        source_video: Path,
        job_id: str,
    ) -> str:
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "Idempotency-Key": f"video-{job_id}",
        }
        payload = {
            "type": "avatar",
            "avatar_id": face_profile.provider_asset_id,
            "title": f"localized-{job_id}-{translation.target_language}",
            "resolution": self.resolution,
            "aspect_ratio": self._resolve_aspect_ratio(source_video),
            "output_format": "mp4",
            "audio_asset_id": audio_asset_id,
        }
        response = await client.post(f"{self.base_url}/v3/videos", headers=headers, json=payload)
        _raise_for_provider(response, "HeyGen video creation")
        video_id = response.json().get("data", {}).get("video_id")
        if not video_id:
            raise ProviderError("HeyGen video creation did not return data.video_id.")
        return video_id

    def _resolve_aspect_ratio(self, source_video: Path) -> str:
        if self.aspect_ratio != "auto":
            return self.aspect_ratio

        payload = probe_video(source_video)
        video_stream = next(
            (stream for stream in payload.get("streams", []) if stream.get("codec_type") == "video"),
            {},
        )
        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
        if height > width:
            return "9:16"
        if width > height:
            return "16:9"
        return "1:1"

    async def _poll_video(self, client: httpx.AsyncClient, video_id: str) -> tuple[str, dict]:
        headers = {"x-api-key": self.api_key}
        deadline = time.monotonic() + self.timeout_seconds
        last_payload: dict = {}

        while time.monotonic() < deadline:
            response = await client.get(f"{self.base_url}/v3/videos/{video_id}", headers=headers)
            _raise_for_provider(response, "HeyGen video polling")
            payload = response.json().get("data", {})
            last_payload = payload
            video_url = payload.get("video_url") or payload.get("captioned_video_url")
            if video_url:
                return video_url, payload
            failure = payload.get("failure_message") or payload.get("failure_code")
            if failure:
                raise ProviderError(f"HeyGen render failed: {failure}")
            await asyncio.sleep(self.poll_seconds)

        raise ProviderError(f"HeyGen render timed out for video_id={video_id}: {last_payload}")

    async def _download_video(
        self,
        client: httpx.AsyncClient,
        video_url: str,
        output_path: Path,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        response = await client.get(video_url)
        _raise_for_provider(response, "HeyGen video download")
        output_path.write_bytes(response.content)


def _raise_for_provider(response: httpx.Response, label: str) -> None:
    if response.is_success:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    raise ProviderError(f"{label} failed with HTTP {response.status_code}: {detail}")
