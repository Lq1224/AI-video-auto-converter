from __future__ import annotations

import asyncio
import base64
import time
from pathlib import Path
from typing import Any

import httpx

from video_localizer.errors import ConfigurationError, ProviderError
from video_localizer.media import (
    concat_videos,
    normalize_video_like,
    prepare_video_segment_for_piapi,
    probe_video,
)
from video_localizer.models import Profile, ProviderResult, Translation
from video_localizer.providers.base import FaceRenderer


class PiAPIFaceSwapRenderer(FaceRenderer):
    name = "piapi-video-face-swap"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        upload_base_url: str,
        poll_seconds: float,
        timeout_seconds: float,
        swap_faces_index: str,
        target_faces_index: str,
        swap_image_url: str | None = None,
        target_video_url: str | None = None,
        chunk_frames: int = 600,
        chunk_fps: int = 25,
    ):
        if not api_key:
            raise ConfigurationError("PIAPI_API_KEY is required when FACE_RENDER_PROVIDER=piapi.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.upload_base_url = upload_base_url.rstrip("/")
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self.swap_faces_index = swap_faces_index
        self.target_faces_index = target_faces_index
        self.swap_image_url = _clean_optional_url(swap_image_url)
        self.target_video_url = _clean_optional_url(target_video_url)
        if chunk_frames <= 0:
            raise ConfigurationError("PIAPI_CHUNK_FRAMES must be greater than 0.")
        if chunk_fps <= 0:
            raise ConfigurationError("PIAPI_CHUNK_FPS must be greater than 0.")
        self.chunk_frames = chunk_frames
        self.chunk_fps = chunk_fps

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
                "PiAPI face swap requires face profile sample_path to point to a target face image."
            )
        face_image = Path(face_profile.sample_path)
        if not face_image.exists():
            raise ConfigurationError(f"PiAPI target face image not found: {face_image}")

        chunk_duration = self.chunk_frames / self.chunk_fps
        chunk_specs = _chunk_specs(source_video, chunk_duration)
        chunk_dir = output_path.with_name("piapi_chunks")
        chunk_dir.mkdir(parents=True, exist_ok=True)

        async with httpx.AsyncClient(timeout=180) as client:
            face_url = self.swap_image_url or await self._upload_file(client, face_image)
            used_external_target_video_url = bool(self.target_video_url and len(chunk_specs) == 1)
            chunk_results: list[dict] = []
            rendered_chunks: list[Path] = []
            for index, (start_seconds, duration_seconds) in enumerate(chunk_specs, start=1):
                print(f"PiAPI chunk {index}/{len(chunk_specs)}: preparing", flush=True)
                prepared_video = chunk_dir / f"input-{index:03}.mp4"
                rendered_chunk = chunk_dir / f"render-{index:03}.mp4"
                if used_external_target_video_url:
                    video_url = self.target_video_url
                else:
                    prepare_video_segment_for_piapi(
                        source_video,
                        prepared_video,
                        start_seconds=start_seconds,
                        duration_seconds=duration_seconds,
                        fps=self.chunk_fps,
                        max_frames=self.chunk_frames,
                    )
                    print(f"PiAPI chunk {index}/{len(chunk_specs)}: uploading", flush=True)
                    video_url = await self._upload_file(client, prepared_video)

                print(f"PiAPI chunk {index}/{len(chunk_specs)}: creating task", flush=True)
                task_id = await self._create_task(
                    client,
                    swap_image_url=face_url,
                    target_video_url=video_url,
                )
                print(f"PiAPI chunk {index}/{len(chunk_specs)}: polling task {task_id}", flush=True)
                result_url, task_payload = await self._poll_task(client, task_id)
                print(f"PiAPI chunk {index}/{len(chunk_specs)}: downloading result", flush=True)
                await self._download_video(client, result_url, rendered_chunk)
                print(f"PiAPI chunk {index}/{len(chunk_specs)}: complete", flush=True)
                rendered_chunks.append(rendered_chunk)
                chunk_results.append(
                    {
                        "index": index,
                        "task_id": task_id,
                        "start_seconds": start_seconds,
                        "duration_seconds": duration_seconds,
                        "prepared_video": str(prepared_video),
                        "rendered_chunk": str(rendered_chunk),
                        "video_url": result_url,
                        "details": task_payload,
                    }
                )

        stitched_path = output_path.with_name(f"{output_path.stem}.piapi-stitched.mp4")
        if len(rendered_chunks) == 1:
            rendered_chunks[0].replace(stitched_path)
        else:
            concat_videos(rendered_chunks, stitched_path)
        normalize_video_like(source_video, stitched_path, output_path)

        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "task_id": chunk_results[0]["task_id"] if chunk_results else None,
                "task_ids": [item["task_id"] for item in chunk_results],
                "target_face_image": str(face_image),
                "used_external_swap_image_url": bool(self.swap_image_url),
                "used_external_target_video_url": used_external_target_video_url,
                "chunk_count": len(chunk_results),
                "chunk_frames": self.chunk_frames,
                "chunk_fps": self.chunk_fps,
                "swap_faces_index": self.swap_faces_index,
                "target_faces_index": self.target_faces_index,
                "chunks": chunk_results,
                "voice_audio": str(voice_audio),
                "target_language": translation.target_language,
                "job_id": job_id,
            },
        )

    async def _upload_file(self, client: httpx.AsyncClient, path: Path) -> str:
        headers = {"x-api-key": self.api_key, "Content-Type": "application/json"}
        payload = {
            "file_name": path.name,
            "file_data": base64.b64encode(path.read_bytes()).decode("ascii"),
        }
        response = await self._request_with_retries(
            client,
            "POST",
            f"{self.upload_base_url}/api/ephemeral_resource",
            label="PiAPI file upload",
            headers=headers,
            json=payload,
        )
        if response.status_code == 403:
            raise ProviderError(
                "PiAPI file upload is not allowed on your current plan. "
                "Upload the prepared MP4 and target face image to public HTTPS URLs, then set "
                "PIAPI_TARGET_VIDEO_URL and PIAPI_SWAP_IMAGE_URL in .env."
            )
        _raise_for_provider(response, "PiAPI file upload")
        url = response.json().get("data", {}).get("url")
        if not url:
            raise ProviderError(f"PiAPI file upload did not return data.url: {response.text}")
        return str(url)

    async def _create_task(
        self,
        client: httpx.AsyncClient,
        *,
        swap_image_url: str,
        target_video_url: str,
    ) -> str:
        headers = {"x-api-key": self.api_key, "Content-Type": "application/json"}
        payload = {
            "model": "Qubico/video-toolkit",
            "task_type": "face-swap",
            "input": {
                "swap_image": swap_image_url,
                "target_video": target_video_url,
                "swap_faces_index": self.swap_faces_index,
                "target_faces_index": self.target_faces_index,
            },
        }
        response = await self._request_with_retries(
            client,
            "POST",
            f"{self.base_url}/api/v1/task",
            label="PiAPI face-swap task creation",
            headers=headers,
            json=payload,
        )
        _raise_for_provider(response, "PiAPI face-swap task creation")
        task_id = response.json().get("data", {}).get("task_id")
        if not task_id:
            raise ProviderError(f"PiAPI task creation did not return data.task_id: {response.text}")
        return str(task_id)

    async def _poll_task(self, client: httpx.AsyncClient, task_id: str) -> tuple[str, dict]:
        headers = {"x-api-key": self.api_key}
        deadline = time.monotonic() + self.timeout_seconds
        last_payload: dict = {}

        while time.monotonic() < deadline:
            try:
                response = await client.get(
                    f"{self.base_url}/api/v1/task/{task_id}",
                    headers=headers,
                )
            except httpx.HTTPError as exc:
                last_payload = {"transient_error": str(exc)}
                await asyncio.sleep(self.poll_seconds)
                continue
            if _is_transient_poll_response(response):
                last_payload = {
                    "transient_status_code": response.status_code,
                    "transient_body": response.text[:500],
                }
                await asyncio.sleep(self.poll_seconds)
                continue
            _raise_for_provider(response, "PiAPI face-swap task polling")
            payload = response.json().get("data", {})
            last_payload = payload
            status = str(payload.get("status") or "").lower()
            output = payload.get("output") or {}
            result_url = output.get("video_url") or output.get("url")
            if status == "completed" and result_url:
                return str(result_url), payload
            if status == "failed":
                raise ProviderError(f"PiAPI face-swap task failed: {payload}")
            await asyncio.sleep(self.poll_seconds)

        raise ProviderError(f"PiAPI face-swap task timed out for task_id={task_id}: {last_payload}")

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
            label="PiAPI face-swap video download",
        )
        _raise_for_provider(response, "PiAPI face-swap video download")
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
                return await client.request(method, url, **kwargs)
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt == attempts:
                    break
                await asyncio.sleep(min(self.poll_seconds * attempt, 15))
        raise ProviderError(f"{label} failed after {attempts} connection attempts: {last_error}")


def _raise_for_provider(response: httpx.Response, label: str) -> None:
    if response.is_success:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    raise ProviderError(f"{label} failed with HTTP {response.status_code}: {detail}")


def _is_transient_poll_response(response: httpx.Response) -> bool:
    if response.status_code in {502, 503, 504}:
        return True
    content_type = response.headers.get("content-type", "").lower()
    return response.status_code >= 500 and "text/html" in content_type


def _clean_optional_url(value: str | None) -> str | None:
    if value is None:
        return None
    clean = value.strip()
    return clean or None


def _chunk_specs(source_video: Path, chunk_duration: float) -> list[tuple[float, float]]:
    payload = probe_video(source_video)
    duration = float(payload.get("format", {}).get("duration") or 0)
    if duration <= 0:
        raise ProviderError(f"Could not determine source video duration for {source_video}")

    chunks: list[tuple[float, float]] = []
    start = 0.0
    while start < duration:
        segment_duration = min(chunk_duration, duration - start)
        if segment_duration > 0.001:
            chunks.append((round(start, 3), round(segment_duration, 3)))
        start += chunk_duration
    return chunks
