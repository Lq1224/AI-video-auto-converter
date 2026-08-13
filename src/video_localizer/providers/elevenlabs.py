from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

import httpx

from video_localizer.errors import ConfigurationError, NarrationTimingError, ProviderError
from video_localizer.job_store import JobStore
from video_localizer.languages import base_language, normalize_target_language
from video_localizer.media import (
    assemble_timed_audio,
    convert_audio_to_wav,
    fit_audio_to_duration,
    media_duration,
)
from video_localizer.models import Profile, ProviderResult, Translation
from video_localizer.providers.base import SubtitleGenerator, VoiceGenerator
from video_localizer.text_metrics import speech_unit_count


class ElevenLabsVoiceGenerator(VoiceGenerator):
    name = "elevenlabs-tts"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        output_format: str,
    ):
        if not api_key:
            raise ConfigurationError("ELEVENLABS_API_KEY is required for real provider mode.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.output_format = output_format

    async def synthesize(
        self,
        translation: Translation,
        voice_profile: Profile,
        output_path: Path,
    ) -> ProviderResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        headers = {"xi-api-key": self.api_key, "Content-Type": "application/json"}
        model = str(voice_profile.metadata.get("model_id") or self.model)
        guide_voice_asset_id = str(
            voice_profile.metadata.get("guide_voice_asset_id") or voice_profile.provider_asset_id
        )
        voice_settings = {
            "stability": 0.5,
            "similarity_boost": 0.75,
            "style": 0.0,
            "use_speaker_boost": True,
            "speed": 1.0,
        }
        profile_voice_settings = voice_profile.metadata.get("voice_settings")
        if isinstance(profile_voice_settings, dict):
            voice_settings.update(profile_voice_settings)
        natural_pacing = _natural_pacing_settings(
            translation,
            voice_profile.metadata.get("natural_pacing"),
        )
        if natural_pacing:
            voice_settings["speed"] = natural_pacing["selected_speed"]
        timeline_alignment = _timeline_alignment_settings(
            voice_profile.metadata.get("timeline_alignment")
        )
        if timeline_alignment and translation.segments:
            return await self._synthesize_timeline(
                translation=translation,
                voice_profile=voice_profile,
                output_path=output_path,
                headers=headers,
                model=model,
                guide_voice_asset_id=guide_voice_asset_id,
                voice_settings=voice_settings,
                seed=voice_profile.metadata.get("seed"),
                language_code=voice_profile.metadata.get("language_code"),
                natural_pacing=natural_pacing,
                timeline_alignment=timeline_alignment,
            )

        temp_audio = output_path.with_suffix(".provider.mp3")
        payload = {
            "text": translation.text,
            "model_id": model,
            "voice_settings": voice_settings,
        }
        seed = voice_profile.metadata.get("seed")
        if seed is not None:
            payload["seed"] = int(seed)
        # The target text selects the spoken language. Explicitly send the run's
        # normalized language instead of reusing an English-only profile default.
        language_code = base_language(translation.target_language)
        if language_code:
            payload["language_code"] = str(language_code)
        url = (
            f"{self.base_url}/v1/text-to-speech/{guide_voice_asset_id}"
            f"?output_format={self.output_format}"
        )
        async with httpx.AsyncClient(timeout=180) as client:
            response = await client.post(url, headers=headers, json=payload)
            if not response.is_success:
                _raise_for_provider(response, "ElevenLabs text-to-speech")

            temp_audio.write_bytes(response.content)
            voice_changer_metadata = await self._apply_voice_changer(
                client=client,
                input_path=temp_audio,
                voice_profile=voice_profile,
            )

        if output_path.suffix.lower() == ".wav":
            convert_audio_to_wav(temp_audio, output_path)
            temp_audio.unlink(missing_ok=True)
        else:
            temp_audio.replace(output_path)

        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "model": model,
                "output_format": self.output_format,
                "voice_asset_id": voice_profile.provider_asset_id,
                "guide_voice_asset_id": guide_voice_asset_id,
                "voice_clone_type": voice_profile.metadata.get("voice_clone_type"),
                "target_accent": voice_profile.metadata.get("target_accent"),
                "language_code": language_code,
                "voice_settings": voice_settings,
                "seed": seed,
                "natural_pacing": natural_pacing,
                "voice_changer": voice_changer_metadata,
            },
        )

    async def _synthesize_timeline(
        self,
        *,
        translation: Translation,
        voice_profile: Profile,
        output_path: Path,
        headers: dict[str, str],
        model: str,
        guide_voice_asset_id: str,
        voice_settings: dict,
        seed: object,
        language_code: object,
        natural_pacing: dict | None,
        timeline_alignment: dict,
    ) -> ProviderResult:
        if output_path.suffix.lower() != ".wav":
            raise ConfigurationError("Timeline-aligned ElevenLabs speech requires a .wav output.")

        segment_dir = output_path.with_name(f"{output_path.stem}.timeline")
        segment_dir.mkdir(parents=True, exist_ok=True)
        url = (
            f"{self.base_url}/v1/text-to-speech/{guide_voice_asset_id}"
            f"?output_format={self.output_format}"
        )
        clips: list[tuple[Path, float]] = []
        segment_metadata: list[dict] = []
        prior_request_ids: list[str] = []
        reference_wps = float(
            (natural_pacing or {}).get("reference_words_per_second") or 2.5
        )
        minimum_speed = float((natural_pacing or {}).get("minimum_speed") or 0.88)
        maximum_speed = float((natural_pacing or {}).get("maximum_speed") or 1.08)
        maximum_segment_tempo = float(timeline_alignment["maximum_segment_tempo"])
        minimum_segment_speed = max(
            minimum_speed,
            float(timeline_alignment["minimum_segment_speed"]),
        )

        async with httpx.AsyncClient(timeout=180) as client:
            for index, segment in enumerate(translation.segments):
                text = segment.text.strip()
                duration = max(0.0, float(segment.end) - float(segment.start))
                if not text or duration <= 0:
                    continue

                word_count = speech_unit_count(text)
                target_wps = word_count / duration
                segment_speed = min(
                    maximum_speed,
                    max(minimum_segment_speed, target_wps / reference_wps),
                )
                initial_segment_speed = segment_speed
                segment_voice_settings = dict(voice_settings)
                segment_voice_settings["speed"] = round(segment_speed, 3)
                payload: dict[str, object] = {
                    "text": text,
                    "model_id": model,
                    "voice_settings": segment_voice_settings,
                }
                if seed is not None:
                    payload["seed"] = int(seed)
                if language_code:
                    payload["language_code"] = str(language_code)
                if index > 0:
                    payload["previous_text"] = translation.segments[index - 1].text
                if index + 1 < len(translation.segments):
                    payload["next_text"] = translation.segments[index + 1].text
                if prior_request_ids:
                    payload["previous_request_ids"] = prior_request_ids[-3:]

                provider_audio = segment_dir / f"segment-{index + 1:03}.provider.mp3"
                raw_wav = segment_dir / f"segment-{index + 1:03}.raw.wav"
                state_path = segment_dir / f"segment-{index + 1:03}.state.json"
                cache_key = _timeline_segment_cache_key(
                    payload,
                    guide_voice_asset_id=guide_voice_asset_id,
                    output_format=self.output_format,
                    voice_changer=voice_profile.metadata.get("voice_changer"),
                )
                state = _load_timeline_segment_state(state_path)
                cache_hit = state.get("cache_key") == cache_key and raw_wav.exists()
                if cache_hit:
                    request_id = str(state.get("request_id") or "") or None
                    voice_changer_metadata = state.get("voice_changer")
                    raw_duration = media_duration(raw_wav)
                else:
                    response = await client.post(url, headers=headers, json=payload)
                    if not response.is_success:
                        _raise_for_provider(
                            response,
                            f"ElevenLabs timeline speech segment {index + 1}",
                        )
                    request_id = response.headers.get("request-id")
                    provider_audio.write_bytes(response.content)
                    voice_changer_metadata = await self._apply_voice_changer(
                        client=client,
                        input_path=provider_audio,
                        voice_profile=voice_profile,
                    )
                    convert_audio_to_wav(provider_audio, raw_wav)
                    provider_audio.unlink(missing_ok=True)
                    raw_duration = media_duration(raw_wav)
                    JobStore.write_json(
                        state_path,
                        {
                            "version": 1,
                            "cache_key": cache_key,
                            "request_id": request_id,
                            "raw_wav": str(raw_wav),
                            "raw_duration": round(raw_duration, 3),
                            "voice_changer": voice_changer_metadata,
                        },
                    )
                required_tempo = raw_duration / duration
                adaptive_speed_retries: list[dict[str, float | int]] = []
                for adaptive_attempt in range(1, 3):
                    if (
                        required_tempo <= maximum_segment_tempo
                        or segment_speed >= maximum_speed - 0.0005
                    ):
                        break
                    previous_speed = segment_speed
                    segment_speed = min(
                        maximum_speed,
                        max(
                            previous_speed + 0.02,
                            previous_speed
                            * required_tempo
                            / maximum_segment_tempo
                            * 1.01,
                        ),
                    )
                    segment_speed = round(segment_speed, 3)
                    segment_voice_settings = dict(voice_settings)
                    segment_voice_settings["speed"] = segment_speed
                    payload["voice_settings"] = segment_voice_settings
                    cache_key = _timeline_segment_cache_key(
                        payload,
                        guide_voice_asset_id=guide_voice_asset_id,
                        output_format=self.output_format,
                        voice_changer=voice_profile.metadata.get("voice_changer"),
                    )
                    response = await client.post(url, headers=headers, json=payload)
                    if not response.is_success:
                        _raise_for_provider(
                            response,
                            (
                                f"ElevenLabs timeline speech segment {index + 1} "
                                f"adaptive speed retry {adaptive_attempt}"
                            ),
                        )
                    request_id = response.headers.get("request-id")
                    provider_audio.write_bytes(response.content)
                    voice_changer_metadata = await self._apply_voice_changer(
                        client=client,
                        input_path=provider_audio,
                        voice_profile=voice_profile,
                    )
                    convert_audio_to_wav(provider_audio, raw_wav)
                    provider_audio.unlink(missing_ok=True)
                    raw_duration = media_duration(raw_wav)
                    required_tempo = raw_duration / duration
                    cache_hit = False
                    adaptive_speed_retries.append(
                        {
                            "attempt": adaptive_attempt,
                            "previous_speed": round(previous_speed, 3),
                            "selected_speed": segment_speed,
                            "raw_duration": round(raw_duration, 3),
                            "required_tempo": round(required_tempo, 3),
                        }
                    )
                    JobStore.write_json(
                        state_path,
                        {
                            "version": 1,
                            "cache_key": cache_key,
                            "request_id": request_id,
                            "raw_wav": str(raw_wav),
                            "raw_duration": round(raw_duration, 3),
                            "voice_changer": voice_changer_metadata,
                            "adaptive_speed_retries": adaptive_speed_retries,
                        },
                    )
                if request_id:
                    prior_request_ids.append(request_id)
                clip_path = raw_wav
                fit_metadata = None
                if required_tempo > 1.0:
                    if required_tempo > maximum_segment_tempo:
                        raise NarrationTimingError(
                            segment_index=index,
                            word_count=word_count,
                            duration=duration,
                            required_tempo=required_tempo,
                            maximum_tempo=maximum_segment_tempo,
                        )
                    fitted_wav = segment_dir / f"segment-{index + 1:03}.fit.wav"
                    fit_metadata = fit_audio_to_duration(raw_wav, fitted_wav, duration)
                    clip_path = fitted_wav
                clip_duration = duration if fit_metadata is not None else raw_duration
                speech_start = float(segment.start) + max(
                    0.0,
                    (duration - clip_duration) / 2.0,
                )
                speech_end = min(float(segment.end), speech_start + clip_duration)
                clips.append((clip_path, speech_start))
                segment_metadata.append(
                    {
                        "index": index,
                        "start": round(float(segment.start), 3),
                        "end": round(float(segment.end), 3),
                        "window_duration": round(duration, 3),
                        "word_count": word_count,
                        "target_words_per_second": round(target_wps, 3),
                        "initial_speed": round(initial_segment_speed, 3),
                        "selected_speed": round(segment_speed, 3),
                        "adaptive_speed_retries": adaptive_speed_retries,
                        "raw_duration": round(raw_duration, 3),
                        "required_tempo": round(required_tempo, 3),
                        "speech_start": round(speech_start, 3),
                        "speech_end": round(speech_end, 3),
                        "duration_fit": fit_metadata,
                        "request_id": request_id,
                        "cache_hit": cache_hit,
                        "voice_changer": voice_changer_metadata,
                    }
                )

        target_duration = max(float(segment.end) for segment in translation.segments)
        assembly_metadata = assemble_timed_audio(
            clips,
            output_path,
            target_duration=target_duration,
        )
        return ProviderResult(
            provider=self.name,
            path=output_path,
            metadata={
                "model": model,
                "output_format": self.output_format,
                "voice_asset_id": voice_profile.provider_asset_id,
                "guide_voice_asset_id": guide_voice_asset_id,
                "voice_clone_type": voice_profile.metadata.get("voice_clone_type"),
                "target_accent": voice_profile.metadata.get("target_accent"),
                "language_code": language_code,
                "voice_settings": voice_settings,
                "seed": seed,
                "natural_pacing": natural_pacing,
                "timeline_alignment": {
                    **timeline_alignment,
                    "continuity_context": True,
                    "placement": "centered",
                    "segments": segment_metadata,
                    "assembly": assembly_metadata,
                },
                "voice_changer": None,
            },
        )

    async def _apply_voice_changer(
        self,
        *,
        client: httpx.AsyncClient,
        input_path: Path,
        voice_profile: Profile,
    ) -> dict | None:
        config = voice_profile.metadata.get("voice_changer")
        if not isinstance(config, dict) or not config.get("enabled", True):
            return None

        model_id = str(config.get("model_id") or "eleven_multilingual_sts_v2")
        settings = config.get("voice_settings")
        voice_settings = settings if isinstance(settings, dict) else {}
        data = {
            "model_id": model_id,
            "voice_settings": json.dumps(voice_settings),
            "remove_background_noise": str(
                bool(config.get("remove_background_noise", False))
            ).lower(),
            "file_format": "other",
        }
        if config.get("seed") is not None:
            data["seed"] = str(config["seed"])

        with input_path.open("rb") as audio:
            response = await client.post(
                (
                    f"{self.base_url}/v1/speech-to-speech/"
                    f"{voice_profile.provider_asset_id}?output_format={self.output_format}"
                ),
                headers={"xi-api-key": self.api_key},
                files={"audio": (input_path.name, audio, "audio/mpeg")},
                data=data,
            )
        if not response.is_success:
            _raise_for_provider(response, "ElevenLabs voice changer")
        input_path.write_bytes(response.content)
        return {
            "model": model_id,
            "target_voice_asset_id": voice_profile.provider_asset_id,
            "voice_settings": voice_settings,
            "remove_background_noise": data["remove_background_noise"] == "true",
            "seed": config.get("seed"),
        }


class ElevenLabsSubtitleGenerator(SubtitleGenerator):
    name = "elevenlabs-dubbing-subtitles"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        source_language: str,
        poll_seconds: float,
        timeout_seconds: float,
        drop_background_audio: bool,
        target_accent: str | None = None,
    ):
        if not api_key:
            raise ConfigurationError(
                "ELEVENLABS_API_KEY is required when SUBTITLE_PROVIDER=elevenlabs."
            )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.source_language = source_language
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self.drop_background_audio = drop_background_audio
        self.target_accent = target_accent.strip() if target_accent else None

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
            dubbing_id = await self._create_dubbing_job(
                client,
                audio_path=audio_path,
                target_language=target_language,
                job_id=job_id,
            )
            status_payload = await self._poll_dubbing_job(client, dubbing_id)
            srt_text = await self._get_transcript(client, dubbing_id, target_language, "srt")
            vtt_text = await self._get_transcript(client, dubbing_id, target_language, "webvtt")
            if dubbed_audio_path is not None:
                await self._get_dubbed_audio(client, dubbing_id, target_language, dubbed_audio_path)

        srt_path.parent.mkdir(parents=True, exist_ok=True)
        srt_path.write_text(_ensure_trailing_newline(srt_text), encoding="utf-8")
        vtt_path.write_text(_ensure_trailing_newline(vtt_text), encoding="utf-8")
        JobStore.write_json(
            json_path,
            {
                "provider": self.name,
                "dubbing_id": dubbing_id,
                "source_language": self.source_language,
                "target_language": target_language,
                "drop_background_audio": self.drop_background_audio,
                "target_accent": self.target_accent,
                "status": status_payload,
                "srt_path": str(srt_path),
                "vtt_path": str(vtt_path),
                "dubbed_audio_path": str(dubbed_audio_path) if dubbed_audio_path else None,
            },
        )

        metadata = {
            "dubbing_id": dubbing_id,
            "source_language": self.source_language,
            "target_language": target_language,
            "drop_background_audio": self.drop_background_audio,
            "target_accent": self.target_accent,
            "srt_path": str(srt_path),
            "vtt_path": str(vtt_path),
            "json_path": str(json_path),
        }
        if dubbed_audio_path is not None:
            metadata["dubbed_audio_path"] = str(dubbed_audio_path)
        return ProviderResult(
            provider=self.name,
            path=dubbed_audio_path,
            metadata=metadata,
        )

    async def _create_dubbing_job(
        self,
        client: httpx.AsyncClient,
        *,
        audio_path: Path,
        target_language: str,
        job_id: str,
    ) -> str:
        headers = {"xi-api-key": self.api_key, "Idempotency-Key": f"dubbing-subtitles-{job_id}"}
        data = {
            "name": f"video-localizer-subtitles-{job_id}",
            "source_lang": self.source_language,
            "target_lang": target_language,
            "num_speakers": "1",
            "watermark": "false",
            "drop_background_audio": str(self.drop_background_audio).lower(),
            "disable_voice_cloning": "false",
        }
        if self.target_accent and normalize_target_language(target_language) in {"en", "en-us"}:
            data["target_accent"] = self.target_accent
        with audio_path.open("rb") as file:
            files = {"file": (audio_path.name, file, "audio/wav")}
            response = await client.post(
                f"{self.base_url}/v1/dubbing",
                headers=headers,
                data=data,
                files=files,
            )
        _raise_for_provider(response, "ElevenLabs dubbing job creation")
        payload = response.json()
        dubbing_id = payload.get("dubbing_id") or payload.get("id")
        if not dubbing_id:
            raise ProviderError(f"ElevenLabs dubbing did not return a dubbing_id: {payload}")
        return str(dubbing_id)

    async def _poll_dubbing_job(
        self,
        client: httpx.AsyncClient,
        dubbing_id: str,
    ) -> dict:
        headers = {"xi-api-key": self.api_key}
        deadline = time.monotonic() + self.timeout_seconds
        last_payload: dict = {}

        while time.monotonic() < deadline:
            response = await client.get(f"{self.base_url}/v1/dubbing/{dubbing_id}", headers=headers)
            _raise_for_provider(response, "ElevenLabs dubbing job polling")
            payload = response.json()
            last_payload = payload
            status = str(payload.get("status") or payload.get("state") or "").lower()
            if status in {"dubbed", "done", "completed", "complete", "succeeded", "success"}:
                return payload
            if status in {"failed", "error", "errored"}:
                raise ProviderError(f"ElevenLabs dubbing job failed: {payload}")
            await asyncio.sleep(self.poll_seconds)

        raise ProviderError(
            f"ElevenLabs dubbing timed out for dubbing_id={dubbing_id}: {last_payload}"
        )

    async def _get_transcript(
        self,
        client: httpx.AsyncClient,
        dubbing_id: str,
        target_language: str,
        file_format: str,
    ) -> str:
        headers = {"xi-api-key": self.api_key}
        response = await client.get(
            f"{self.base_url}/v1/dubbing/{dubbing_id}/transcripts/{target_language}/format/{file_format}",
            headers=headers,
        )
        _raise_for_provider(response, f"ElevenLabs {file_format} transcript download")
        return _extract_transcript_text(response, file_format)

    async def _get_dubbed_audio(
        self,
        client: httpx.AsyncClient,
        dubbing_id: str,
        target_language: str,
        output_path: Path,
    ) -> None:
        headers = {"xi-api-key": self.api_key}
        response = await client.get(
            f"{self.base_url}/v1/dubbing/{dubbing_id}/audio/{target_language}",
            headers=headers,
        )
        _raise_for_provider(response, "ElevenLabs dubbed audio download")
        provider_audio = output_path.with_suffix(".dubbing.mp3")
        provider_audio.write_bytes(response.content)
        convert_audio_to_wav(provider_audio, output_path)
        provider_audio.unlink(missing_ok=True)


def _ensure_trailing_newline(text: str) -> str:
    return text if text.endswith("\n") else f"{text}\n"


def _natural_pacing_settings(
    translation: Translation,
    value: object,
) -> dict | None:
    if not isinstance(value, dict) or not value.get("enabled", True):
        return None
    reference_wps = float(value.get("reference_words_per_second") or 0)
    minimum_speed = float(value.get("minimum_speed") or 0.88)
    maximum_speed = float(value.get("maximum_speed") or 1.08)
    maximum_post_tempo_adjustment = float(
        value.get("maximum_post_tempo_adjustment") or 0.06
    )
    target_loudness_lufs = float(value.get("target_loudness_lufs") or -16.8)
    target_true_peak_dbfs = float(value.get("target_true_peak_dbfs") or -1.5)
    if reference_wps <= 0:
        raise ConfigurationError(
            "natural_pacing.reference_words_per_second must be greater than zero."
        )
    if not 0.7 <= minimum_speed <= maximum_speed <= 1.2:
        raise ConfigurationError(
            "natural_pacing speeds must satisfy 0.7 <= minimum_speed "
            "<= maximum_speed <= 1.2."
        )
    if not 0 <= maximum_post_tempo_adjustment <= 0.1:
        raise ConfigurationError(
            "natural_pacing.maximum_post_tempo_adjustment must be between 0 and 0.1."
        )
    if not -40 <= target_loudness_lufs <= -10:
        raise ConfigurationError(
            "natural_pacing.target_loudness_lufs must be between -40 and -10."
        )
    if not -9 <= target_true_peak_dbfs <= -0.1:
        raise ConfigurationError(
            "natural_pacing.target_true_peak_dbfs must be between -9 and -0.1."
        )
    timeline_end = max(
        (float(segment.end) for segment in translation.segments),
        default=0.0,
    )
    word_count = speech_unit_count(translation.text)
    if timeline_end <= 0 or word_count == 0:
        return None
    target_wps = word_count / timeline_end
    selected_speed = min(
        maximum_speed,
        max(minimum_speed, target_wps / reference_wps),
    )
    return {
        "enabled": True,
        "reference_words_per_second": round(reference_wps, 3),
        "target_words_per_second": round(target_wps, 3),
        "target_timeline_seconds": round(timeline_end, 3),
        "word_count": word_count,
        "minimum_speed": round(minimum_speed, 3),
        "maximum_speed": round(maximum_speed, 3),
        "maximum_post_tempo_adjustment": round(maximum_post_tempo_adjustment, 3),
        "target_loudness_lufs": round(target_loudness_lufs, 1),
        "target_true_peak_dbfs": round(target_true_peak_dbfs, 1),
        "selected_speed": round(selected_speed, 3),
    }


def _timeline_alignment_settings(value: object) -> dict | None:
    if not isinstance(value, dict) or not value.get("enabled", True):
        return None
    maximum_segment_tempo = float(value.get("maximum_segment_tempo") or 1.12)
    minimum_segment_speed = float(value.get("minimum_segment_speed") or 1.0)
    if not 1.0 <= maximum_segment_tempo <= 1.2:
        raise ConfigurationError(
            "timeline_alignment.maximum_segment_tempo must be between 1.0 and 1.2."
        )
    if not 0.8 <= minimum_segment_speed <= 1.2:
        raise ConfigurationError(
            "timeline_alignment.minimum_segment_speed must be between 0.8 and 1.2."
        )
    return {
        "enabled": True,
        "maximum_segment_tempo": round(maximum_segment_tempo, 3),
        "minimum_segment_speed": round(minimum_segment_speed, 3),
        "placement": "center",
        "continuity_context": True,
    }


def _timeline_segment_cache_key(
    payload: dict[str, object],
    *,
    guide_voice_asset_id: str,
    output_format: str,
    voice_changer: object,
) -> str:
    stable_payload = {
        key: value for key, value in payload.items() if key != "previous_request_ids"
    }
    encoded = json.dumps(
        {
            "payload": stable_payload,
            "guide_voice_asset_id": guide_voice_asset_id,
            "output_format": output_format,
            "voice_changer": voice_changer,
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_timeline_segment_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _extract_transcript_text(response: httpx.Response, file_format: str) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text

    if file_format == "srt" and isinstance(payload, dict) and isinstance(payload.get("srt"), str):
        return payload["srt"]
    if (
        file_format == "webvtt"
        and isinstance(payload, dict)
        and isinstance(payload.get("webvtt"), str)
    ):
        return payload["webvtt"]
    if isinstance(payload, dict) and isinstance(payload.get("transcript"), str):
        return payload["transcript"]
    raise ProviderError(
        f"ElevenLabs {file_format} transcript response did not include subtitle text."
    )


def _raise_for_provider(response: httpx.Response, label: str) -> None:
    if response.is_success:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    raise ProviderError(f"{label} failed with HTTP {response.status_code}: {detail}")
