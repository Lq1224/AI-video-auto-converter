from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx

from video_localizer.errors import ConfigurationError, ProviderError
from video_localizer.models import ProviderResult
from video_localizer.providers.base import LipSyncer


class SyncLabsLipSyncer(LipSyncer):
    name = "sync-labs-lip-sync"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        poll_seconds: float,
        timeout_seconds: float,
        direct_upload_limit_mb: int,
    ):
        if not api_key:
            raise ConfigurationError(
                "SYNC_LABS_API_KEY is required when LIP_SYNC_PROVIDER=synclabs."
            )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self.direct_upload_limit_bytes = direct_upload_limit_mb * 1024 * 1024

    def _auth_headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
        }

    async def sync(
        self,
        *,
        video_path: Path,
        audio_path: Path,
        output_path: Path,
        job_id: str,
    ) -> ProviderResult:
        self._validate_upload_size(video_path)
        self._validate_upload_size(audio_path)
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30, read=300, write=300, pool=30)) as client:
            task_id, create_payload = await self._create_generation(
                client,
                video_path=video_path,
                audio_path=audio_path,
            )
            result_url, result_payload = await self._poll_generation(client, task_id)
            await self._download_video(client, result_url, output_path)

        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "task_id": task_id,
                "model": self.model,
                "input_video": str(video_path),
                "input_audio": str(audio_path),
                "result_url": result_url,
                "create_details": create_payload,
                "result_details": result_payload,
                "job_id": job_id,
            },
        )

    def _validate_upload_size(self, path: Path) -> None:
        if not path.exists():
            raise ConfigurationError(f"Sync Labs input file not found: {path}")
        if path.stat().st_size > self.direct_upload_limit_bytes:
            raise ConfigurationError(
                f"Sync Labs direct upload input is too large: {path} "
                f"({path.stat().st_size / 1024 / 1024:.1f} MB). "
                "Use a shorter/compressed input or add URL-based Sync Labs input support."
            )

    async def _create_generation(
        self,
        client: httpx.AsyncClient,
        *,
        video_path: Path,
        audio_path: Path,
    ) -> tuple[str, dict]:
        headers = self._auth_headers()
        with video_path.open("rb") as video_file, audio_path.open("rb") as audio_file:
            files = {
                "video": (video_path.name, video_file, "video/mp4"),
                "audio": (audio_path.name, audio_file, "audio/wav"),
            }
            data = {"model": self.model}
            response = await self._request_with_retries(
                client,
                "POST",
                f"{self.base_url}/v2/generate",
                label="Sync Labs lip-sync task creation",
                headers=headers,
                data=data,
                files=files,
            )
        _raise_for_provider(response, "Sync Labs lip-sync task creation")
        payload = response.json()
        data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        task_id = data.get("id") or data.get("generationId") or data.get("generation_id")
        if not task_id:
            raise ProviderError(f"Sync Labs task creation did not return an id: {payload}")
        return str(task_id), data

    async def _poll_generation(self, client: httpx.AsyncClient, task_id: str) -> tuple[str, dict]:
        headers = self._auth_headers()
        deadline = time.monotonic() + self.timeout_seconds
        last_payload: dict = {}

        while time.monotonic() < deadline:
            try:
                response = await client.get(
                    f"{self.base_url}/v2/generate/{task_id}",
                    headers=headers,
                )
            except httpx.HTTPError as exc:
                last_payload = {"transient_error": str(exc)}
                await asyncio.sleep(self.poll_seconds)
                continue
            if _is_transient_response(response):
                last_payload = {
                    "transient_status_code": response.status_code,
                    "transient_body": response.text[:500],
                }
                await asyncio.sleep(self.poll_seconds)
                continue
            _raise_for_provider(response, "Sync Labs lip-sync task polling")
            payload = response.json()
            data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
            last_payload = data
            status = str(data.get("status") or "").lower()
            result_url = data.get("outputUrl") or data.get("output_url") or data.get("url")
            if status in {"completed", "complete", "succeeded", "success"} and result_url:
                return str(result_url), data
            if status in {"failed", "error", "errored", "rejected"}:
                raise ProviderError(f"Sync Labs lip-sync task failed: {data}")
            await asyncio.sleep(self.poll_seconds)

        raise ProviderError(f"Sync Labs lip-sync task timed out for task_id={task_id}: {last_payload}")

    async def _download_video(
        self,
        client: httpx.AsyncClient,
        video_url: str,
        output_path: Path,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        response = await self._request_with_retries(
            client,
            "GET",
            video_url,
            label="Sync Labs lip-sync video download",
            follow_redirects=True,
        )
        _raise_for_provider(response, "Sync Labs lip-sync video download")
        output_path.write_bytes(response.content)

    async def _request_with_retries(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        label: str,
        attempts: int = 4,
        **kwargs: Any,
    ) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                response = await client.request(method, url, **kwargs)
                if response.status_code in {408, 409, 429, 500, 502, 503, 504} and attempt < attempts:
                    await asyncio.sleep(attempt * 3)
                    continue
                return response
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt == attempts:
                    break
                await asyncio.sleep(attempt * 3)
        raise ProviderError(f"{label} failed after {attempts} connection attempts: {last_error}")


def _raise_for_provider(response: httpx.Response, label: str) -> None:
    if response.is_success:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    raise ProviderError(f"{label} failed with HTTP {response.status_code}: {detail}")


def _is_transient_response(response: httpx.Response) -> bool:
    if response.status_code in {502, 503, 504}:
        return True
    content_type = response.headers.get("content-type", "").lower()
    return response.status_code >= 500 and "text/html" in content_type
