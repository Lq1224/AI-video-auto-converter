from __future__ import annotations

from dataclasses import dataclass

from video_localizer.config import Settings
from video_localizer.errors import ConfigurationError
from video_localizer.providers.base import (
    FaceRenderer,
    LipSyncer,
    SubtitleGenerator,
    Transcriber,
    Translator,
    VoiceGenerator,
)
from video_localizer.providers.elevenlabs import (
    ElevenLabsSubtitleGenerator,
    ElevenLabsVoiceGenerator,
)
from video_localizer.providers.heygen import HeyGenFaceRenderer
from video_localizer.providers.mock import (
    MockFaceRenderer,
    MockTranscriber,
    MockTranslator,
    MockVoiceGenerator,
)
from video_localizer.providers.openai import OpenAITranscriber, OpenAITranslator
from video_localizer.providers.piapi import PiAPIFaceSwapRenderer
from video_localizer.providers.speechmatics import SpeechmaticsSubtitleGenerator
from video_localizer.providers.sync_labs import SyncLabsLipSyncer
from video_localizer.providers.wavespeed import WaveSpeedFaceSwapRenderer
from video_localizer.providers.wavespeed_sync3 import WaveSpeedSync3LipSyncer


@dataclass(frozen=True)
class ProviderBundle:
    transcriber: Transcriber
    translator: Translator
    voice_generator: VoiceGenerator
    face_renderer: FaceRenderer
    subtitle_generator: SubtitleGenerator | None = None
    lip_syncer: LipSyncer | None = None


def build_providers(settings: Settings, provider_mode: str) -> ProviderBundle:
    if provider_mode == "mock":
        return ProviderBundle(
            transcriber=MockTranscriber(),
            translator=MockTranslator(),
            voice_generator=MockVoiceGenerator(),
            face_renderer=MockFaceRenderer(),
            subtitle_generator=None,
            lip_syncer=None,
        )

    if settings.subtitle_provider not in {"elevenlabs", "openai", "speechmatics"}:
        raise ConfigurationError(
            "SUBTITLE_PROVIDER must be 'elevenlabs', 'openai', or 'speechmatics'."
        )

    subtitle_generator: SubtitleGenerator | None = None
    if settings.subtitle_provider == "elevenlabs":
        subtitle_generator = ElevenLabsSubtitleGenerator(
            api_key=settings.elevenlabs_api_key,
            base_url=settings.elevenlabs_base_url,
            source_language=settings.elevenlabs_dubbing_source_language,
            poll_seconds=settings.elevenlabs_dubbing_poll_seconds,
            timeout_seconds=settings.elevenlabs_dubbing_timeout_seconds,
            drop_background_audio=settings.elevenlabs_drop_background_audio,
            target_accent=settings.elevenlabs_dubbing_target_accent,
        )
    elif settings.subtitle_provider == "speechmatics":
        subtitle_generator = SpeechmaticsSubtitleGenerator(
            api_key=settings.speechmatics_api_key,
            base_url=settings.speechmatics_base_url,
            source_language=settings.speechmatics_source_language,
            model=settings.speechmatics_model,
            poll_seconds=settings.speechmatics_poll_seconds,
            timeout_seconds=settings.speechmatics_timeout_seconds,
        )

    if settings.face_render_provider not in {"heygen", "piapi", "wavespeed"}:
        raise ConfigurationError("FACE_RENDER_PROVIDER must be 'heygen', 'piapi', or 'wavespeed'.")

    if settings.face_render_provider == "piapi":
        face_renderer: FaceRenderer = PiAPIFaceSwapRenderer(
            api_key=settings.piapi_api_key,
            base_url=settings.piapi_base_url,
            upload_base_url=settings.piapi_upload_base_url,
            poll_seconds=settings.piapi_poll_seconds,
            timeout_seconds=settings.piapi_timeout_seconds,
            swap_faces_index=settings.piapi_swap_faces_index,
            target_faces_index=settings.piapi_target_faces_index,
            swap_image_url=settings.piapi_swap_image_url,
            target_video_url=settings.piapi_target_video_url,
            chunk_frames=settings.piapi_chunk_frames,
            chunk_fps=settings.piapi_chunk_fps,
        )
    elif settings.face_render_provider == "wavespeed":
        face_renderer = WaveSpeedFaceSwapRenderer(
            api_key=settings.wavespeed_api_key,
            base_url=settings.wavespeed_base_url,
            poll_seconds=settings.wavespeed_poll_seconds,
            timeout_seconds=settings.wavespeed_timeout_seconds,
            target_index=settings.wavespeed_target_index,
            target_gender=settings.wavespeed_target_gender,
            video_url=settings.wavespeed_video_url,
            face_image_url=settings.wavespeed_face_image_url,
            prepare_upload_over_mb=settings.wavespeed_prepare_upload_over_mb,
        )
    else:
        face_renderer = HeyGenFaceRenderer(
            api_key=settings.heygen_api_key,
            base_url=settings.heygen_base_url,
            poll_seconds=settings.heygen_poll_seconds,
            timeout_seconds=settings.heygen_timeout_seconds,
            resolution=settings.heygen_resolution,
            aspect_ratio=settings.heygen_aspect_ratio,
        )

    if settings.lip_sync_provider not in {"none", "synclabs", "wavespeed_sync3"}:
        raise ConfigurationError(
            "LIP_SYNC_PROVIDER must be 'none', 'synclabs', or 'wavespeed_sync3'."
        )
    if settings.lip_sync_failure_policy not in {"fail", "skip"}:
        raise ConfigurationError(
            "LIP_SYNC_FAILURE_POLICY must be 'fail' or 'skip'."
        )
    if settings.generation_failure_policy not in {"fail", "best_effort"}:
        raise ConfigurationError(
            "GENERATION_FAILURE_POLICY must be 'fail' or 'best_effort'."
        )

    lip_syncer: LipSyncer | None = None
    if settings.lip_sync_provider == "synclabs":
        lip_syncer = SyncLabsLipSyncer(
            api_key=settings.sync_labs_api_key,
            base_url=settings.sync_labs_base_url,
            model=settings.sync_labs_model,
            poll_seconds=settings.sync_labs_poll_seconds,
            timeout_seconds=settings.sync_labs_timeout_seconds,
            direct_upload_limit_mb=settings.sync_labs_direct_upload_limit_mb,
        )
    elif settings.lip_sync_provider == "wavespeed_sync3":
        lip_syncer = WaveSpeedSync3LipSyncer(
            api_key=settings.wavespeed_api_key,
            base_url=settings.wavespeed_base_url,
            poll_seconds=settings.wavespeed_sync3_poll_seconds,
            timeout_seconds=settings.wavespeed_sync3_timeout_seconds,
            sync_mode=settings.wavespeed_sync3_mode,
            max_chunk_seconds=settings.wavespeed_sync3_max_chunk_seconds,
            selective=settings.wavespeed_sync3_selective,
            selective_scene_threshold=settings.wavespeed_sync3_scene_threshold,
            selective_minimum_scene_seconds=(
                settings.wavespeed_sync3_minimum_scene_seconds
            ),
            selective_minimum_face_coverage=(
                settings.wavespeed_sync3_minimum_face_coverage
            ),
            selective_minimum_face_area_ratio=(
                settings.wavespeed_sync3_minimum_face_area_ratio
            ),
        )

    return ProviderBundle(
        transcriber=OpenAITranscriber(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_transcribe_model,
            response_format=settings.openai_transcribe_response_format,
        ),
        translator=OpenAITranslator(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_translation_model,
        ),
        voice_generator=ElevenLabsVoiceGenerator(
            api_key=settings.elevenlabs_api_key,
            base_url=settings.elevenlabs_base_url,
            model=settings.elevenlabs_tts_model,
            output_format=settings.elevenlabs_output_format,
        ),
        face_renderer=face_renderer,
        subtitle_generator=subtitle_generator,
        lip_syncer=lip_syncer,
    )
