from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from video_localizer.errors import ConfigurationError, ProviderError
from video_localizer.face_scenes import detect_face_scenes
from video_localizer.media import (
    concat_video_segments,
    media_duration,
    normalize_video_like,
    prepare_lip_sync_chunks,
    prepare_selective_lip_sync_sections,
    smooth_visual_seams,
)
from video_localizer.models import ProviderResult
from video_localizer.providers.base import LipSyncer
from video_localizer.providers.wavespeed import (
    _extract_result_url,
    _is_transient_response,
    _raise_for_provider,
)


class WaveSpeedSync3LipSyncer(LipSyncer):
    """WaveSpeed Sync 3 with resumable uploads and task polling."""

    name = "wavespeed-sync3-lip-sync"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        poll_seconds: float,
        timeout_seconds: float,
        sync_mode: str,
        max_chunk_seconds: float = 40.0,
        selective: bool = False,
        selective_scene_threshold: float = 0.18,
        selective_minimum_scene_seconds: float = 2.5,
        selective_minimum_face_coverage: float = 0.7,
        selective_minimum_face_area_ratio: float = 0.08,
        selective_max_consecutive_provider_failures: int = 2,
    ):
        if not api_key:
            raise ConfigurationError(
                "WAVESPEED_API_KEY is required when LIP_SYNC_PROVIDER=wavespeed_sync3."
            )
        if sync_mode != "cut_off":
            raise ConfigurationError("WAVESPEED_SYNC3_MODE currently supports only 'cut_off'.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self.sync_mode = sync_mode
        self.max_chunk_seconds = max_chunk_seconds
        self.selective = selective
        self.selective_scene_threshold = selective_scene_threshold
        self.selective_minimum_scene_seconds = selective_minimum_scene_seconds
        self.selective_minimum_face_coverage = selective_minimum_face_coverage
        self.selective_minimum_face_area_ratio = selective_minimum_face_area_ratio
        self.selective_max_consecutive_provider_failures = max(
            1, int(selective_max_consecutive_provider_failures)
        )

    async def sync(
        self,
        *,
        video_path: Path,
        audio_path: Path,
        output_path: Path,
        job_id: str,
    ) -> ProviderResult:
        for path in (video_path, audio_path):
            if not path.exists():
                raise ConfigurationError(f"WaveSpeed Sync 3 input file not found: {path}")
        if self.selective:
            return await self._sync_selective(
                video_path=video_path,
                audio_path=audio_path,
                output_path=output_path,
                job_id=job_id,
            )
        if (
            self.max_chunk_seconds > 0
            and media_duration(video_path) > self.max_chunk_seconds
        ):
            return await self._sync_chunked(
                video_path=video_path,
                audio_path=audio_path,
                output_path=output_path,
                job_id=job_id,
            )
        return await self._sync_single(
            video_path=video_path,
            audio_path=audio_path,
            output_path=output_path,
            job_id=job_id,
        )

    async def _sync_selective(
        self,
        *,
        video_path: Path,
        audio_path: Path,
        output_path: Path,
        job_id: str,
    ) -> ProviderResult:
        scene_dir = output_path.with_name(f"{output_path.stem}.selective-sync3-scenes")
        scenes = detect_face_scenes(
            video_path,
            scene_threshold=self.selective_scene_threshold,
            minimum_scene_seconds=self.selective_minimum_scene_seconds,
            minimum_single_face_coverage=self.selective_minimum_face_coverage,
            minimum_face_area_ratio=self.selective_minimum_face_area_ratio,
        )
        scene_payloads = [scene.as_dict() for scene in scenes]
        prepared = prepare_selective_lip_sync_sections(
            video_path,
            audio_path,
            scene_payloads,
            scene_dir / "inputs",
        )
        assembled_sections: list[Path] = []
        completed_results: list[ProviderResult] = []
        scene_results: list[dict[str, Any]] = []
        provider_failures: list[dict[str, Any]] = []
        consecutive_provider_failures = 0
        circuit_breaker_skipped: list[dict[str, Any]] = []
        for scene, (video_scene, audio_scene) in zip(scenes, prepared, strict=True):
            result_details = scene.as_dict()
            if not scene.syncable:
                assembled_sections.append(video_scene)
                result_details["status"] = "skipped_face_detection"
                scene_results.append(result_details)
                continue

            if (
                consecutive_provider_failures
                >= self.selective_max_consecutive_provider_failures
            ):
                assembled_sections.append(video_scene)
                skipped = {
                    "index": scene.index,
                    "start": scene.start,
                    "end": scene.end,
                    "reason": "provider_circuit_breaker",
                }
                circuit_breaker_skipped.append(skipped)
                result_details.update(
                    {
                        "status": "skipped_provider_circuit_breaker",
                        "error": (
                            "Skipped after consecutive Sync 3 provider failures "
                            "to prevent the provider from blocking video completion."
                        ),
                    }
                )
                scene_results.append(result_details)
                continue

            synced_scene = scene_dir / f"scene-{scene.index:03}.sync3.mp4"
            try:
                result = await self._sync_single(
                    video_path=video_scene,
                    audio_path=audio_scene,
                    output_path=synced_scene,
                    job_id=f"{job_id}-selective-{scene.index:03}",
                )
            except ProviderError as exc:
                consecutive_provider_failures += 1
                assembled_sections.append(video_scene)
                failure = {
                    "index": scene.index,
                    "start": scene.start,
                    "end": scene.end,
                    "error": str(exc),
                }
                provider_failures.append(failure)
                result_details.update(
                    {
                        "status": "skipped_provider_failure",
                        "error": str(exc),
                    }
                )
            else:
                consecutive_provider_failures = 0
                completed_results.append(result)
                assembled_sections.append(synced_scene)
                result_details.update(
                    {
                        "status": "synced",
                        "task_id": result.metadata.get("task_id"),
                    }
                )
            scene_results.append(result_details)

        concatenated = scene_dir / "selective-concatenated.mp4"
        concat_video_segments(assembled_sections, concatenated)
        normalize_video_like(video_path, concatenated, output_path)

        synced_seconds = round(
            sum(
                scene.duration
                for scene, details in zip(scenes, scene_results, strict=True)
                if details["status"] == "synced"
            ),
            3,
        )
        skipped_seconds = round(max(0.0, media_duration(video_path) - synced_seconds), 3)
        all_provider_attempts_failed = bool(provider_failures) and not completed_results
        no_scenes_qualified = not any(scene.syncable for scene in scenes)
        fallback_error = ""
        if all_provider_attempts_failed:
            fallback_error = "Every qualified selective Sync 3 scene failed."
        elif no_scenes_qualified:
            fallback_error = "No scene contained a stable eligible face."
        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "selective": True,
                "chunked": False,
                "sync_mode": self.sync_mode,
                "scene_detection": {
                    "scene_threshold": self.selective_scene_threshold,
                    "minimum_scene_seconds": self.selective_minimum_scene_seconds,
                    "minimum_face_coverage": self.selective_minimum_face_coverage,
                    "minimum_face_area_ratio": self.selective_minimum_face_area_ratio,
                },
                "scenes": scene_results,
                "synced_seconds": synced_seconds,
                "skipped_seconds": skipped_seconds,
                "task_ids": [result.metadata.get("task_id") for result in completed_results],
                "chunks": [result.model_dump(mode="json") for result in completed_results],
                "provider_failed_scenes": provider_failures,
                "provider_circuit_breaker": {
                    "maximum_consecutive_failures": (
                        self.selective_max_consecutive_provider_failures
                    ),
                    "skipped_scenes": circuit_breaker_skipped,
                    "tripped": bool(circuit_breaker_skipped),
                },
                "fallback_applied": all_provider_attempts_failed or no_scenes_qualified,
                "failure_policy": "skip",
                "error": fallback_error,
                "input_video": str(video_path),
                "input_audio": str(audio_path),
                "job_id": job_id,
            },
        )

    async def _sync_chunked(
        self,
        *,
        video_path: Path,
        audio_path: Path,
        output_path: Path,
        job_id: str,
    ) -> ProviderResult:
        chunk_dir = output_path.with_name(f"{output_path.stem}.wavespeed-sync3-chunks")
        chunks, chunk_plan = prepare_lip_sync_chunks(
            video_path,
            audio_path,
            chunk_dir / "inputs",
            max_chunk_seconds=self.max_chunk_seconds,
        )
        results: list[ProviderResult] = []
        synced_segments: list[Path] = []
        for index, (video_chunk, audio_chunk) in enumerate(chunks, start=1):
            synced_chunk = chunk_dir / f"chunk-{index:03}.sync3.mp4"
            result = await self._sync_single(
                video_path=video_chunk,
                audio_path=audio_chunk,
                output_path=synced_chunk,
                job_id=f"{job_id}-sync3-{index:03}",
            )
            results.append(result)
            synced_segments.append(synced_chunk)

        concatenated = output_path.with_name(
            f"{output_path.stem}.wavespeed-sync3-concatenated.mp4"
        )
        concat_video_segments(synced_segments, concatenated)
        smoothed = output_path.with_name(
            f"{output_path.stem}.wavespeed-sync3-smoothed.mp4"
        )
        seam_smoothing = smooth_visual_seams(
            concatenated,
            smoothed,
            [float(value) for value in chunk_plan["boundaries"][1:-1]],
            transition_seconds=0.1,
        )
        normalize_video_like(video_path, smoothed, output_path)
        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "chunked": True,
                "max_chunk_seconds": self.max_chunk_seconds,
                "chunk_plan": chunk_plan,
                "seam_smoothing": seam_smoothing,
                "task_ids": [result.metadata.get("task_id") for result in results],
                "chunks": [result.model_dump(mode="json") for result in results],
                "input_video": str(video_path),
                "input_audio": str(audio_path),
                "job_id": job_id,
            },
        )

    async def _sync_single(
        self,
        *,
        video_path: Path,
        audio_path: Path,
        output_path: Path,
        job_id: str,
    ) -> ProviderResult:
        raw_output_path = output_path.with_name(f"{output_path.stem}.wavespeed-sync3-raw.mp4")
        state_path = output_path.with_name(f"{output_path.stem}.wavespeed-sync3-task.json")
        state = _load_sync_state(state_path, job_id=job_id)
        reused_task = bool(state.get("task_id"))
        timeout = httpx.Timeout(connect=30, read=300, write=900, pool=30)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            video_url = str(state.get("video_url") or "")
            audio_url = str(state.get("audio_url") or "")
            if not video_url:
                video_url = await self._upload_file(client, video_path)
            if not audio_url:
                audio_url = await self._upload_file(client, audio_path)
            if not state.get("task_id"):
                _save_sync_state(
                    state_path,
                    {
                        "version": 1,
                        "job_id": job_id,
                        "status": "uploads_completed",
                        "video_url": video_url,
                        "audio_url": audio_url,
                        "sync_mode": self.sync_mode,
                    },
                )
                task_id, create_payload = await self._create_task(
                    client,
                    video_url=video_url,
                    audio_url=audio_url,
                )
                state = {
                    "version": 1,
                    "job_id": job_id,
                    "task_id": task_id,
                    "status": "created",
                    "video_url": video_url,
                    "audio_url": audio_url,
                    "sync_mode": self.sync_mode,
                    "create_details": create_payload,
                }
                _save_sync_state(state_path, state)
            else:
                task_id = str(state["task_id"])
                create_payload = dict(state.get("create_details") or {})

            result_url, result_payload = await self._poll_task(
                client,
                task_id,
                state_path=state_path,
                state=state,
            )
            state.update(
                {
                    "status": str(result_payload.get("status") or "completed"),
                    "result_url": result_url,
                    "result_details": result_payload,
                }
            )
            _save_sync_state(state_path, state)
            await self._download_video(client, result_url, raw_output_path)

        normalize_video_like(video_path, raw_output_path, output_path)
        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "task_id": task_id,
                "task_state_path": str(state_path),
                "reused_task": reused_task,
                "sync_mode": self.sync_mode,
                "input_video": str(video_path),
                "input_audio": str(audio_path),
                "video_url": video_url,
                "audio_url": audio_url,
                "result_url": result_url,
                "create_details": create_payload,
                "result_details": result_payload,
                "job_id": job_id,
            },
        )

    async def _upload_file(self, client: httpx.AsyncClient, path: Path) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        response = await self._request_with_retries(
            client,
            "POST",
            f"{self.base_url}/api/v3/media/upload/binary",
            label="WaveSpeed Sync 3 media upload",
            attempts=4,
            headers=headers,
            files_factory=lambda: {"file": (path.name, path.open("rb"))},
        )
        _raise_for_provider(response, "WaveSpeed Sync 3 media upload")
        data = response.json().get("data", {})
        url = data.get("download_url") or data.get("url")
        if not url:
            raise ProviderError(
                f"WaveSpeed Sync 3 upload did not return data.download_url: {response.text}"
            )
        return str(url)

    async def _create_task(
        self,
        client: httpx.AsyncClient,
        *,
        video_url: str,
        audio_url: str,
    ) -> tuple[str, dict]:
        response = await self._request_with_retries(
            client,
            "POST",
            f"{self.base_url}/api/v3/sync/lipsync-3",
            label="WaveSpeed Sync 3 task creation",
            headers=self._json_headers(),
            json={
                "video": video_url,
                "audio": audio_url,
                "sync_mode": self.sync_mode,
            },
        )
        _raise_for_provider(response, "WaveSpeed Sync 3 task creation")
        data = response.json().get("data", {})
        task_id = data.get("id") or data.get("task_id")
        if not task_id:
            raise ProviderError(
                f"WaveSpeed Sync 3 task creation did not return data.id: {response.text}"
            )
        return str(task_id), data

    async def _poll_task(
        self,
        client: httpx.AsyncClient,
        task_id: str,
        *,
        state_path: Path | None = None,
        state: dict[str, Any] | None = None,
    ) -> tuple[str, dict]:
        deadline = time.monotonic() + self.timeout_seconds
        last_payload: dict[str, Any] = {}
        while time.monotonic() < deadline:
            response = await self._request_with_retries(
                client,
                "GET",
                f"{self.base_url}/api/v3/predictions/{task_id}/result",
                label="WaveSpeed Sync 3 task polling",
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
            _raise_for_provider(response, "WaveSpeed Sync 3 task polling")
            payload = response.json().get("data", {})
            last_payload = payload
            status = str(payload.get("status") or "").lower().strip()
            result_url = _extract_result_url(payload)
            if state_path is not None and state is not None:
                state.update(
                    {
                        "status": status or "processing",
                        "result_details": payload,
                    }
                )
                if result_url:
                    state["result_url"] = result_url
                _save_sync_state(state_path, state)
            if status == "completed" and result_url:
                return result_url, payload
            if status in {"failed", "cancelled", "timeout"}:
                raise ProviderError(f"WaveSpeed Sync 3 task ended with status {status}: {payload}")
            await asyncio.sleep(self.poll_seconds)
        raise ProviderError(
            f"WaveSpeed Sync 3 task timed out for task_id={task_id}: {last_payload}"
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
                    _raise_for_provider(response, "WaveSpeed Sync 3 video download")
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
            "WaveSpeed Sync 3 video download failed after 4 resumable attempts: "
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
        files_factory=None,
        **kwargs: Any,
    ) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            files = files_factory() if files_factory else None
            try:
                if files is not None:
                    response = await client.request(method, url, files=files, **kwargs)
                else:
                    response = await client.request(method, url, **kwargs)
                if (
                    response.status_code in {408, 409, 429, 500, 502, 503, 504}
                    and attempt < attempts
                ):
                    await asyncio.sleep(min(self.poll_seconds * attempt, 15))
                    continue
                return response
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt == attempts:
                    break
                await asyncio.sleep(min(self.poll_seconds * attempt, 15))
            finally:
                if files:
                    for value in files.values():
                        file_object = value[-1]
                        if hasattr(file_object, "close"):
                            file_object.close()
        raise ProviderError(f"{label} failed after {attempts} connection attempts: {last_error}")

    def _json_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }


def _load_sync_state(path: Path, *, job_id: str) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProviderError(f"Could not read saved WaveSpeed Sync 3 state {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ProviderError(f"Saved WaveSpeed Sync 3 state is invalid: {path}")
    saved_job_id = str(payload.get("job_id") or "")
    if saved_job_id and saved_job_id != job_id:
        raise ProviderError(
            f"Saved WaveSpeed Sync 3 task belongs to job {saved_job_id}, "
            f"not current job {job_id}: {path}"
        )
    return payload


def _save_sync_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)
