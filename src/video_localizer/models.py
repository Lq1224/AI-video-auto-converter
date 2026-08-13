from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from video_localizer.errors import ConsentError
from video_localizer.languages import normalize_target_language


class ConsentMetadata(BaseModel):
    owner_id: str
    owner_name: str
    consent_timestamp: datetime
    allowed_languages: list[str] = Field(min_length=1)
    allowed_usage: list[str] = Field(min_length=1)
    source_sample_path: str | None = None
    provider_asset_id: str
    expires_at: datetime | None = None

    @field_validator("allowed_languages", "allowed_usage")
    @classmethod
    def normalize_lists(cls, values: list[str]) -> list[str]:
        return [value.strip().lower() for value in values if value.strip()]

    def assert_allows(self, *, language: str, usages: set[str], profile_name: str) -> None:
        now = datetime.now(timezone.utc)
        expires_at = self._aware(self.expires_at)
        if expires_at is not None and expires_at <= now:
            raise ConsentError(f"Consent for profile '{profile_name}' expired at {expires_at}.")

        language_key = language.lower()
        if language_key not in self.allowed_languages and "*" not in self.allowed_languages:
            raise ConsentError(
                f"Consent for profile '{profile_name}' does not allow language '{language}'."
            )

        missing = sorted(usage for usage in usages if usage.lower() not in self.allowed_usage)
        if missing:
            raise ConsentError(
                f"Consent for profile '{profile_name}' does not allow usage(s): {', '.join(missing)}."
            )

    @staticmethod
    def _aware(value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    provider_asset_id: str
    sample_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    consent: ConsentMetadata

    @model_validator(mode="after")
    def matching_consent_asset(self) -> "Profile":
        if self.consent.provider_asset_id != self.provider_asset_id:
            raise ValueError("consent.provider_asset_id must match provider_asset_id")
        return self


class ProfileCatalog(BaseModel):
    voice_profiles: dict[str, Profile] = Field(default_factory=dict)
    face_profiles: dict[str, Profile] = Field(default_factory=dict)


class Segment(BaseModel):
    start: float
    end: float
    text: str
    speaker: str | None = None
    avg_logprob: float | None = None
    compression_ratio: float | None = None
    no_speech_prob: float | None = None


class Transcript(BaseModel):
    language: str
    text: str
    segments: list[Segment] = Field(default_factory=list)
    provider_metadata: dict[str, Any] = Field(default_factory=dict)


class Translation(BaseModel):
    source_language: str
    target_language: str
    text: str
    segments: list[Segment] = Field(default_factory=list)
    provider_metadata: dict[str, Any] = Field(default_factory=dict)


class ProviderResult(BaseModel):
    provider: str
    path: Path | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProviderMode(str):
    REAL = "real"
    MOCK = "mock"


class JobPaths(BaseModel):
    job_id: str
    root: Path
    source_dir: Path
    audio_dir: Path
    source_video: Path
    extracted_audio: Path
    transcript_json: Path
    translation_json: Path
    subtitles_json: Path
    subtitles_srt: Path
    subtitles_vtt: Path
    subtitled_video: Path
    voice_audio: Path
    render_video: Path
    final_video: Path
    report_json: Path


class PipelineRequest(BaseModel):
    input_path: Path
    output_path: Path
    target_language: str
    voice_profile_name: str
    face_profile_name: str
    profiles_path: Path
    runs_dir: Path
    provider_mode: Literal["real", "mock"] = "real"
    subtitle_mode: Literal["burn", "soft", "none"] = "soft"

    @field_validator("target_language")
    @classmethod
    def normalize_target_language_code(cls, value: str) -> str:
        return normalize_target_language(value)
