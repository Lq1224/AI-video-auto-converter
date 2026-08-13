from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    provider_mode: str = Field(default="real", validation_alias="VIDEO_LOCALIZER_PROVIDER_MODE")
    target_language: str = Field(default="en", validation_alias="TARGET_LANGUAGE")
    subtitle_provider: str = Field(default="elevenlabs", validation_alias="SUBTITLE_PROVIDER")
    face_render_provider: str = Field(default="piapi", validation_alias="FACE_RENDER_PROVIDER")
    lip_sync_provider: str = Field(default="none", validation_alias="LIP_SYNC_PROVIDER")
    lip_sync_failure_policy: str = Field(
        default="fail", validation_alias="LIP_SYNC_FAILURE_POLICY"
    )
    generation_failure_policy: str = Field(
        default="fail", validation_alias="GENERATION_FAILURE_POLICY"
    )

    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", validation_alias="OPENAI_BASE_URL"
    )
    openai_transcribe_model: str = Field(
        default="gpt-4o-mini-transcribe", validation_alias="OPENAI_TRANSCRIBE_MODEL"
    )
    openai_transcribe_response_format: str = Field(
        default="json", validation_alias="OPENAI_TRANSCRIBE_RESPONSE_FORMAT"
    )
    skip_unclear_speech: bool = Field(
        default=False, validation_alias="SKIP_UNCLEAR_SPEECH"
    )
    unclear_speech_avg_logprob_threshold: float = Field(
        default=-1.0, validation_alias="UNCLEAR_SPEECH_AVG_LOGPROB_THRESHOLD"
    )
    unclear_speech_max_compression_ratio: float = Field(
        default=2.4, validation_alias="UNCLEAR_SPEECH_MAX_COMPRESSION_RATIO"
    )
    unclear_speech_min_no_speech_probability: float = Field(
        default=0.6, validation_alias="UNCLEAR_SPEECH_MIN_NO_SPEECH_PROBABILITY"
    )
    unclear_speech_padding_seconds: float = Field(
        default=0.1, ge=0, validation_alias="UNCLEAR_SPEECH_PADDING_SECONDS"
    )
    unclear_speech_merge_gap_seconds: float = Field(
        default=0.25, ge=0, validation_alias="UNCLEAR_SPEECH_MERGE_GAP_SECONDS"
    )
    openai_translation_model: str = Field(
        default="gpt-4.1-mini", validation_alias="OPENAI_TRANSLATION_MODEL"
    )

    elevenlabs_api_key: str | None = Field(default=None, validation_alias="ELEVENLABS_API_KEY")
    elevenlabs_base_url: str = Field(
        default="https://api.elevenlabs.io", validation_alias="ELEVENLABS_BASE_URL"
    )
    elevenlabs_tts_model: str = Field(
        default="eleven_multilingual_v2", validation_alias="ELEVENLABS_TTS_MODEL"
    )
    elevenlabs_output_format: str = Field(
        default="mp3_44100_192", validation_alias="ELEVENLABS_OUTPUT_FORMAT"
    )
    elevenlabs_dubbing_source_language: str = Field(
        default="zh", validation_alias="ELEVENLABS_DUBBING_SOURCE_LANGUAGE"
    )
    elevenlabs_dubbing_target_accent: str | None = Field(
        default=None, validation_alias="ELEVENLABS_DUBBING_TARGET_ACCENT"
    )
    elevenlabs_dubbing_poll_seconds: float = Field(
        default=5, validation_alias="ELEVENLABS_DUBBING_POLL_SECONDS"
    )
    elevenlabs_dubbing_timeout_seconds: float = Field(
        default=1800, validation_alias="ELEVENLABS_DUBBING_TIMEOUT_SECONDS"
    )
    elevenlabs_drop_background_audio: bool = Field(
        default=True, validation_alias="ELEVENLABS_DROP_BACKGROUND_AUDIO"
    )
    elevenlabs_use_dubbing_audio: bool = Field(
        default=False, validation_alias="ELEVENLABS_USE_DUBBING_AUDIO"
    )
    fit_generated_voice_to_source_duration: bool = Field(
        default=False, validation_alias="FIT_GENERATED_VOICE_TO_SOURCE_DURATION"
    )
    stretch_video_to_voice_duration: bool = Field(
        default=True, validation_alias="STRETCH_VIDEO_TO_VOICE_DURATION"
    )
    lip_sync_max_seconds: float = Field(default=0, validation_alias="LIP_SYNC_MAX_SECONDS")

    heygen_api_key: str | None = Field(default=None, validation_alias="HEYGEN_API_KEY")
    heygen_base_url: str = Field(default="https://api.heygen.com", validation_alias="HEYGEN_BASE_URL")
    heygen_poll_seconds: float = Field(default=5, validation_alias="HEYGEN_POLL_SECONDS")
    heygen_timeout_seconds: float = Field(default=1800, validation_alias="HEYGEN_TIMEOUT_SECONDS")
    heygen_resolution: str = Field(default="720p", validation_alias="HEYGEN_RESOLUTION")
    heygen_aspect_ratio: str = Field(default="auto", validation_alias="HEYGEN_ASPECT_RATIO")

    piapi_api_key: str | None = Field(default=None, validation_alias="PIAPI_API_KEY")
    piapi_base_url: str = Field(default="https://api.piapi.ai", validation_alias="PIAPI_BASE_URL")
    piapi_upload_base_url: str = Field(
        default="https://upload.theapi.app", validation_alias="PIAPI_UPLOAD_BASE_URL"
    )
    piapi_poll_seconds: float = Field(default=5, validation_alias="PIAPI_POLL_SECONDS")
    piapi_timeout_seconds: float = Field(default=1800, validation_alias="PIAPI_TIMEOUT_SECONDS")
    piapi_swap_faces_index: str = Field(default="0", validation_alias="PIAPI_SWAP_FACES_INDEX")
    piapi_target_faces_index: str = Field(default="0", validation_alias="PIAPI_TARGET_FACES_INDEX")
    piapi_swap_image_url: str | None = Field(default=None, validation_alias="PIAPI_SWAP_IMAGE_URL")
    piapi_target_video_url: str | None = Field(default=None, validation_alias="PIAPI_TARGET_VIDEO_URL")
    piapi_chunk_frames: int = Field(default=600, validation_alias="PIAPI_CHUNK_FRAMES")
    piapi_chunk_fps: int = Field(default=25, validation_alias="PIAPI_CHUNK_FPS")

    wavespeed_api_key: str | None = Field(default=None, validation_alias="WAVESPEED_API_KEY")
    wavespeed_base_url: str = Field(
        default="https://api.wavespeed.ai", validation_alias="WAVESPEED_BASE_URL"
    )
    wavespeed_poll_seconds: float = Field(default=5, validation_alias="WAVESPEED_POLL_SECONDS")
    wavespeed_timeout_seconds: float = Field(
        default=1800, validation_alias="WAVESPEED_TIMEOUT_SECONDS"
    )
    wavespeed_target_index: int = Field(default=0, validation_alias="WAVESPEED_TARGET_INDEX")
    wavespeed_target_gender: str = Field(default="all", validation_alias="WAVESPEED_TARGET_GENDER")
    wavespeed_video_url: str | None = Field(default=None, validation_alias="WAVESPEED_VIDEO_URL")
    wavespeed_face_image_url: str | None = Field(
        default=None, validation_alias="WAVESPEED_FACE_IMAGE_URL"
    )
    wavespeed_prepare_upload_over_mb: int = Field(
        default=100, validation_alias="WAVESPEED_PREPARE_UPLOAD_OVER_MB"
    )
    wavespeed_sync3_poll_seconds: float = Field(
        default=10, validation_alias="WAVESPEED_SYNC3_POLL_SECONDS"
    )
    wavespeed_sync3_timeout_seconds: float = Field(
        default=3600, validation_alias="WAVESPEED_SYNC3_TIMEOUT_SECONDS"
    )
    wavespeed_sync3_mode: str = Field(
        default="cut_off", validation_alias="WAVESPEED_SYNC3_MODE"
    )
    wavespeed_sync3_max_chunk_seconds: float = Field(
        default=40.0, validation_alias="WAVESPEED_SYNC3_MAX_CHUNK_SECONDS"
    )
    wavespeed_sync3_selective: bool = Field(
        default=True, validation_alias="WAVESPEED_SYNC3_SELECTIVE"
    )
    wavespeed_sync3_scene_threshold: float = Field(
        default=0.18, validation_alias="WAVESPEED_SYNC3_SCENE_THRESHOLD"
    )
    wavespeed_sync3_minimum_scene_seconds: float = Field(
        default=2.5, validation_alias="WAVESPEED_SYNC3_MINIMUM_SCENE_SECONDS"
    )
    wavespeed_sync3_minimum_face_coverage: float = Field(
        default=0.7, validation_alias="WAVESPEED_SYNC3_MINIMUM_FACE_COVERAGE"
    )
    wavespeed_sync3_minimum_face_area_ratio: float = Field(
        default=0.08, validation_alias="WAVESPEED_SYNC3_MINIMUM_FACE_AREA_RATIO"
    )

    preserve_background_audio: bool = Field(
        default=True, validation_alias="PRESERVE_BACKGROUND_AUDIO"
    )
    background_separation_model: str = Field(
        default="htdemucs", validation_alias="BACKGROUND_SEPARATION_MODEL"
    )
    background_music_gain_db: float = Field(
        default=-3.5, validation_alias="BACKGROUND_MUSIC_GAIN_DB"
    )
    final_mix_loudness_lufs: float = Field(
        default=-19.0, validation_alias="FINAL_MIX_LOUDNESS_LUFS"
    )
    final_mix_true_peak_dbfs: float = Field(
        default=-1.5, validation_alias="FINAL_MIX_TRUE_PEAK_DBFS"
    )

    sync_labs_api_key: str | None = Field(default=None, validation_alias="SYNC_LABS_API_KEY")
    sync_labs_base_url: str = Field(
        default="https://api.sync.so", validation_alias="SYNC_LABS_BASE_URL"
    )
    sync_labs_model: str = Field(default="lipsync-2", validation_alias="SYNC_LABS_MODEL")
    sync_labs_poll_seconds: float = Field(default=5, validation_alias="SYNC_LABS_POLL_SECONDS")
    sync_labs_timeout_seconds: float = Field(
        default=1800, validation_alias="SYNC_LABS_TIMEOUT_SECONDS"
    )
    sync_labs_direct_upload_limit_mb: int = Field(
        default=20, validation_alias="SYNC_LABS_DIRECT_UPLOAD_LIMIT_MB"
    )

    speechmatics_api_key: str | None = Field(default=None, validation_alias="SPEECHMATICS_API_KEY")
    speechmatics_base_url: str = Field(
        default="https://eu1.asr.api.speechmatics.com/v2",
        validation_alias="SPEECHMATICS_BASE_URL",
    )
    speechmatics_source_language: str = Field(
        default="cmn", validation_alias="SPEECHMATICS_SOURCE_LANGUAGE"
    )
    speechmatics_model: str = Field(default="enhanced", validation_alias="SPEECHMATICS_MODEL")
    speechmatics_poll_seconds: float = Field(
        default=5, validation_alias="SPEECHMATICS_POLL_SECONDS"
    )
    speechmatics_timeout_seconds: float = Field(
        default=1800, validation_alias="SPEECHMATICS_TIMEOUT_SECONDS"
    )
