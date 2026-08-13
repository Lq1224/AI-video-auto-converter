from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from video_localizer.errors import ConfigurationError, ProviderError
from video_localizer.media import normalize_video_like, prepare_video_for_wavespeed
from video_localizer.models import Profile, ProviderResult, Translation
from video_localizer.providers.base import FaceRenderer


class WaveSpeedFaceSwapRenderer(FaceRenderer):
    name = "wavespeed-video-face-swap"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        poll_seconds: float,
        timeout_seconds: float,
        target_index: int,
        target_gender: str,
        video_url: str | None = None,
        face_image_url: str | None = None,
        prepare_upload_over_mb: int = 100,
    ):
        if not api_key:
            raise ConfigurationError(
                "WAVESPEED_API_KEY is required when FACE_RENDER_PROVIDER=wavespeed."
            )
        if target_gender not in {"all", "male", "female"}:
            raise ConfigurationError("WAVESPEED_TARGET_GENDER must be 'all', 'male', or 'female'.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self.target_index = target_index
        self.target_gender = target_gender
        self.video_url = _clean_optional_url(video_url)
        self.face_image_url = _clean_optional_url(face_image_url)
        self.prepare_upload_over_bytes = prepare_upload_over_mb * 1024 * 1024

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
        if not face_profile.sample_path:
            raise ConfigurationError(
                "WaveSpeed face swap requires face profile sample_path to point to a target face image."
            )
        face_image = Path(face_profile.sample_path)
        if not face_image.exists():
            raise ConfigurationError(f"WaveSpeed target face image not found: {face_image}")

        raw_output_path = output_path.with_name(f"{output_path.stem}.wavespeed-raw.mp4")
        task_state_path = output_path.with_name(f"{output_path.stem}.wavespeed-task.json")
        upload_video = source_video
        upload_prepare_metadata: dict[str, Any] | None = None
        if not self.video_url and source_video.stat().st_size > self.prepare_upload_over_bytes:
            upload_video = output_path.with_name(f"{output_path.stem}.wavespeed-upload.mp4")
            upload_prepare_metadata = prepare_video_for_wavespeed(source_video, upload_video)
        timeout = httpx.Timeout(connect=30, read=300, write=900, pool=30)
        async with httpx.AsyncClient(timeout=timeout) as client:
            saved_task = _load_task_state(task_state_path, job_id=job_id)
            reused_task = saved_task is not None
            if saved_task:
                task_id = str(saved_task["task_id"])
                video_url = str(saved_task.get("video_url") or self.video_url or "")
                face_image_url = str(
                    saved_task.get("face_image_url") or self.face_image_url or ""
                )
                create_payload = dict(saved_task.get("create_details") or {})
            else:
                video_url = self.video_url or await self._upload_file(client, upload_video)
                face_image_url = self.face_image_url or await self._upload_file(client, face_image)
                task_id, create_payload = await self._create_task(
                    client,
                    video_url=video_url,
                    face_image_url=face_image_url,
                )
                _save_task_state(
                    task_state_path,
                    {
                        "version": 1,
                        "job_id": job_id,
                        "task_id": task_id,
                        "status": "created",
                        "video_url": video_url,
                        "face_image_url": face_image_url,
                        "create_details": create_payload,
                    },
                )
            result_url, result_payload = await self._poll_task(client, task_id)
            _save_task_state(
                task_state_path,
                {
                    "version": 1,
                    "job_id": job_id,
                    "task_id": task_id,
                    "status": str(result_payload.get("status") or "completed"),
                    "video_url": video_url,
                    "face_image_url": face_image_url,
                    "create_details": create_payload,
                    "result_details": result_payload,
                },
            )
            await self._download_video(client, result_url, raw_output_path)

        normalize_video_like(source_video, raw_output_path, output_path)
        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "task_id": task_id,
                "task_state_path": str(task_state_path),
                "reused_task": reused_task,
                "target_face_image": str(face_image),
                "used_external_video_url": bool(self.video_url),
                "used_external_face_image_url": bool(self.face_image_url),
                "upload_video": str(upload_video),
                "upload_prepare": upload_prepare_metadata,
                "target_index": self.target_index,
                "target_gender": self.target_gender,
                "video_url": video_url,
                "result_url": result_url,
                "create_details": create_payload,
                "result_details": result_payload,
                "voice_audio": str(voice_audio),
                "target_language": translation.target_language,
                "job_id": job_id,
            },
        )

    async def _upload_file(self, client: httpx.AsyncClient, path: Path) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        response = await self._upload_file_with_retries(client, path, headers=headers)
        _raise_for_provider(response, "WaveSpeed media upload")
        data = response.json().get("data", {})
        url = data.get("download_url") or data.get("url")
        if not url:
            raise ProviderError(f"WaveSpeed upload did not return data.download_url: {response.text}")
        return str(url)

    async def _upload_file_with_retries(
        self,
        client: httpx.AsyncClient,
        path: Path,
        *,
        headers: dict[str, str],
        attempts: int = 4,
    ) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                with path.open("rb") as file:
                    response = await client.post(
                        f"{self.base_url}/api/v3/media/upload/binary",
                        headers=headers,
                        files={"file": (path.name, file)},
                    )
                if response.status_code in {408, 409, 429, 500, 502, 503, 504}:
                    await asyncio.sleep(min(self.poll_seconds * attempt, 15))
                    continue
                return response
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt == attempts:
                    break
                await asyncio.sleep(min(self.poll_seconds * attempt, 15))
        raise ProviderError(f"WaveSpeed media upload failed after {attempts} attempts: {last_error}")

    async def _create_task(
        self,
        client: httpx.AsyncClient,
        *,
        video_url: str,
        face_image_url: str,
    ) -> tuple[str, dict]:
        payload = {
            "video": video_url,
            "face_image": face_image_url,
            "target_index": self.target_index,
            "target_gender": self.target_gender,
        }
        response = await self._request_with_retries(
            client,
            "POST",
            f"{self.base_url}/api/v3/wavespeed-ai/video-face-swap",
            label="WaveSpeed face-swap task creation",
            headers=self._json_headers(),
            json=payload,
        )
        _raise_for_provider(response, "WaveSpeed face-swap task creation")
        data = response.json().get("data", {})
        task_id = data.get("id") or data.get("task_id")
        if not task_id:
            raise ProviderError(f"WaveSpeed task creation did not return data.id: {response.text}")
        return str(task_id), data

    async def _poll_task(self, client: httpx.AsyncClient, task_id: str) -> tuple[str, dict]:
        deadline = time.monotonic() + self.timeout_seconds
        last_payload: dict = {}

        while time.monotonic() < deadline:
            response = await self._request_with_retries(
                client,
                "GET",
                f"{self.base_url}/api/v3/predictions/{task_id}/result",
                label="WaveSpeed face-swap task polling",
                attempts=5,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            if _is_transient_response(response):
                last_payload = {
                    "transient_status_code": response.status_code,
                    "transient_body": response.text[:500],
                }
                await asyncio.sleep(self.poll_seconds)
                continue
            _raise_for_provider(response, "WaveSpeed face-swap task polling")
            payload = response.json().get("data", {})
            last_payload = payload
            status = str(payload.get("status") or "").lower().strip()
            result_url = _extract_result_url(payload)
            if status == "completed" and result_url:
                return result_url, payload
            if status == "failed":
                raise ProviderError(f"WaveSpeed face-swap task failed: {payload}")
            await asyncio.sleep(self.poll_seconds)

        raise ProviderError(
            f"WaveSpeed face-swap task timed out for task_id={task_id}: {last_payload}"
        )

    async def _download_video(
        self,
        client: httpx.AsyncClient,
        video_url: str,
        output_path: Path,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path = output_path.with_suffix(f"{output_path.suffix}.part")
        last_error: Exception | None = None
        for attempt in range(1, 5):
            existing_bytes = partial_path.stat().st_size if partial_path.exists() else 0
            headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes else {}
            try:
                async with client.stream(
                    "GET",
                    video_url,
                    headers=headers,
                ) as response:
                    _raise_for_provider(response, "WaveSpeed face-swap video download")
                    append = existing_bytes > 0 and response.status_code == 206
                    mode = "ab" if append else "wb"
                    with partial_path.open(mode) as file:
                        async for chunk in response.aiter_bytes(1024 * 1024):
                            file.write(chunk)
                partial_path.replace(output_path)
                return
            except (httpx.HTTPError, OSError) as exc:
                last_error = exc
                if attempt == 4:
                    break
                await asyncio.sleep(min(self.poll_seconds * attempt, 15))
        raise ProviderError(
            "WaveSpeed face-swap video download failed after 4 resumable attempts: "
            f"{last_error}"
        )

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
                return await client.request(method, url, **kwargs)
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt == attempts:
                    break
                await asyncio.sleep(min(self.poll_seconds * attempt, 15))
        raise ProviderError(f"{label} failed after {attempts} connection attempts: {last_error}")

    def _json_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }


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


def _extract_result_url(payload: dict) -> str | None:
    outputs = payload.get("outputs")
    if isinstance(outputs, list) and outputs:
        return str(outputs[0])
    output = payload.get("output")
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        value = output.get("video") or output.get("url")
        if value:
            return str(value)
    return None


def _clean_optional_url(value: str | None) -> str | None:
    if value is None:
        return None
    clean = value.strip()
    return clean or None


def _load_task_state(path: Path, *, job_id: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProviderError(f"Could not read saved WaveSpeed task state {path}: {exc}") from exc
    if not isinstance(payload, dict) or not payload.get("task_id"):
        raise ProviderError(f"Saved WaveSpeed task state is missing task_id: {path}")
    saved_job_id = str(payload.get("job_id") or "")
    if saved_job_id and saved_job_id != job_id:
        raise ProviderError(
            f"Saved WaveSpeed task belongs to job {saved_job_id}, not current job {job_id}: {path}"
        )
    return payload


def _save_task_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)
