from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from video_localizer.config import Settings
from video_localizer.errors import NarrationTimingError, ProviderError
from video_localizer.models import PipelineRequest, Segment, Transcript, Translation
from video_localizer.pipeline import _normalize_known_asr_shorthand, run_pipeline
from video_localizer.provider_factory import build_providers


class _RejectedLipSyncer:
    name = "wavespeed-sync3-lip-sync"

    async def sync(self, **_kwargs):
        raise ProviderError("WaveSpeed Sync 3 failed with code 1406")


def test_normalizes_known_mandarin_asr_shorthand_before_translation() -> None:
    transcript = Transcript(
        language="zh",
        text="每个月挣2.5个人民币，而且上班休假能做到5.5分",
        segments=[
            Segment(start=0, end=2, text="每个月挣2.5个人民币"),
            Segment(start=2, end=4, text="而且上班休假能做到5.5分"),
        ],
    )

    normalized = _normalize_known_asr_shorthand(transcript)

    assert normalized.text == "每个月挣2.5万人民币，而且上班和休假能做到5比5"
    assert [segment.text for segment in normalized.segments] == [
        "每个月挣2.5万人民币",
        "而且上班和休假能做到5比5",
    ]
    assert normalized.provider_metadata["asr_shorthand_normalization"]["applied"] is True


class _RejectedFaceRenderer:
    name = "wavespeed-video-face-swap"

    async def render(self, **_kwargs):
        raise ProviderError("WaveSpeed face swap rejected the video")


class _RepairingTranslator:
    name = "repairing-translator"

    def __init__(self, delegate):
        self.delegate = delegate
        self.repair_calls = 0

    async def translate(self, transcript, target_language):
        return await self.delegate.translate(transcript, target_language)

    async def repair_timing_segment(
        self,
        translation,
        *,
        segment_index,
        maximum_words,
        repair_attempt,
        required_tempo,
        maximum_tempo,
    ):
        self.repair_calls += 1
        segments = list(translation.segments)
        current = segments[segment_index]
        segments[segment_index] = Segment(
            start=current.start,
            end=current.end,
            text="Short natural version.",
            speaker=current.speaker,
        )
        return Translation(
            source_language=translation.source_language,
            target_language=translation.target_language,
            text=" ".join(segment.text for segment in segments),
            segments=segments,
            provider_metadata={
                **translation.provider_metadata,
                "test_repair": {
                    "maximum_words": maximum_words,
                    "repair_attempt": repair_attempt,
                    "required_tempo": required_tempo,
                    "maximum_tempo": maximum_tempo,
                },
            },
        )


class _OverflowThenVoiceGenerator:
    name = "mock-voice-generator"

    def __init__(self, delegate):
        self.delegate = delegate
        self.calls = 0

    async def synthesize(self, translation, voice_profile, output_path):
        self.calls += 1
        if self.calls == 1:
            raise NarrationTimingError(
                segment_index=0,
                word_count=7,
                duration=2.5,
                required_tempo=1.34,
                maximum_tempo=1.12,
            )
        return await self.delegate.synthesize(translation, voice_profile, output_path)


async def test_mock_pipeline_writes_artifacts(
    tmp_path: Path,
    profiles_file: Path,
    fixture_video: Path,
) -> None:
    request = PipelineRequest(
        input_path=fixture_video,
        output_path=tmp_path / "localized.mp4",
        target_language="en",
        voice_profile_name="target_voice",
        face_profile_name="target_face",
        profiles_path=profiles_file,
        runs_dir=tmp_path / "runs",
        provider_mode="mock",
    )
    settings = Settings()
    providers = build_providers(settings, "mock")

    report = await run_pipeline(request, providers, settings)

    run_root = tmp_path / "runs" / report["job_id"]
    assert (run_root / "source" / "source.mp4").exists()
    assert (run_root / "audio" / "source.wav").exists()
    assert (run_root / "transcript.json").exists()
    assert (run_root / "translation.json").exists()
    assert (run_root / "subtitles.en.json").exists()
    assert (run_root / "subtitles.en.srt").exists()
    assert (run_root / "subtitles.en.vtt").exists()
    assert (run_root / "voice.wav").exists()
    assert (run_root / "render.mp4").exists()
    assert (run_root / "subtitled.mp4").exists()
    assert (run_root / "final.mp4").exists()
    assert (run_root / "report.json").exists()
    assert request.output_path.exists()
    assert report["providers"]["face_renderer"] == "mock-face-renderer"
    assert report["subtitles"]["mode"] == "soft"
    assert report["quality_gate"]["enabled"] is False
    assert report["quality_gate"]["passed"] is True
    assert (run_root / "quality-gate.json").exists()
    assert (run_root / "self-check.json").exists()
    self_check = json.loads((run_root / "self-check.json").read_text(encoding="utf-8"))
    assert self_check["status"] == "completed"
    assert self_check["current_stage"] is None
    assert self_check["summary"]["failed"] == 0
    assert {
        "preflight",
        "transcription",
        "translation",
        "cloned_voice",
        "face_render",
        "lip_sync",
        "quality_gate",
        "publish",
    }.issubset({stage["name"] for stage in self_check["stages"]})
    assert report["artifacts"]["self_check"] == str(run_root / "self-check.json")
    assert "synthetically localized" in report["disclosure"]


async def test_mock_pipeline_can_burn_subtitles(
    tmp_path: Path,
    profiles_file: Path,
    fixture_video: Path,
) -> None:
    request = PipelineRequest(
        input_path=fixture_video,
        output_path=tmp_path / "localized-burned.mp4",
        target_language="en",
        voice_profile_name="target_voice",
        face_profile_name="target_face",
        profiles_path=profiles_file,
        runs_dir=tmp_path / "runs",
        provider_mode="mock",
        subtitle_mode="burn",
    )
    settings = Settings()
    providers = build_providers(settings, "mock")

    report = await run_pipeline(request, providers, settings)

    run_root = tmp_path / "runs" / report["job_id"]
    assert (run_root / "final.mp4").exists()
    assert request.output_path.exists()
    assert report["subtitles"]["mode"] == "burn"


async def test_pipeline_publishes_fallback_when_lip_sync_is_rejected(
    tmp_path: Path,
    profiles_file: Path,
    fixture_video: Path,
) -> None:
    request = PipelineRequest(
        input_path=fixture_video,
        output_path=tmp_path / "localized-fallback.mp4",
        target_language="en",
        voice_profile_name="target_voice",
        face_profile_name="target_face",
        profiles_path=profiles_file,
        runs_dir=tmp_path / "runs",
        provider_mode="mock",
        subtitle_mode="burn",
    )
    settings = Settings(LIP_SYNC_FAILURE_POLICY="skip")
    providers = replace(
        build_providers(settings, "mock"),
        lip_syncer=_RejectedLipSyncer(),
    )

    report = await run_pipeline(request, providers, settings)

    run_root = tmp_path / "runs" / report["job_id"]
    assert request.output_path.exists()
    assert (run_root / "lip-sync-fallback.json").exists()
    lip_sync = report["provider_results"]["lip_sync"]
    assert lip_sync["metadata"]["fallback_applied"] is True
    assert lip_sync["metadata"]["failure_policy"] == "skip"


async def test_best_effort_pipeline_keeps_original_video_when_face_render_fails(
    tmp_path: Path,
    profiles_file: Path,
    fixture_video: Path,
) -> None:
    request = PipelineRequest(
        input_path=fixture_video,
        output_path=tmp_path / "localized-face-fallback.mp4",
        target_language="en",
        voice_profile_name="target_voice",
        face_profile_name="target_face",
        profiles_path=profiles_file,
        runs_dir=tmp_path / "runs",
        provider_mode="mock",
        subtitle_mode="burn",
    )
    settings = Settings(GENERATION_FAILURE_POLICY="best_effort")
    providers = replace(
        build_providers(settings, "mock"),
        face_renderer=_RejectedFaceRenderer(),
    )

    report = await run_pipeline(request, providers, settings)

    run_root = tmp_path / "runs" / report["job_id"]
    assert request.output_path.exists()
    assert (run_root / "face-render-fallback.json").exists()
    assert report["fallbacks"][0]["stage"] == "face_render"
    assert report["provider_results"]["render"]["metadata"]["fallback_applied"] is True
    self_check = json.loads((run_root / "self-check.json").read_text(encoding="utf-8"))
    face_stage = next(stage for stage in self_check["stages"] if stage["name"] == "face_render")
    assert self_check["status"] == "completed_with_warnings"
    assert face_stage["status"] == "warning"


async def test_best_effort_pipeline_skips_subtitle_embedding_failure(
    tmp_path: Path,
    profiles_file: Path,
    fixture_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = PipelineRequest(
        input_path=fixture_video,
        output_path=tmp_path / "localized-subtitle-fallback.mp4",
        target_language="en",
        voice_profile_name="target_voice",
        face_profile_name="target_face",
        profiles_path=profiles_file,
        runs_dir=tmp_path / "runs",
        provider_mode="mock",
        subtitle_mode="burn",
    )
    settings = Settings(GENERATION_FAILURE_POLICY="best_effort")

    def reject_subtitle_burn(*_args, **_kwargs):
        raise RuntimeError("subtitle renderer failed")

    monkeypatch.setattr(
        "video_localizer.pipeline.burn_srt_with_overlay",
        reject_subtitle_burn,
    )
    report = await run_pipeline(request, build_providers(settings, "mock"), settings)

    run_root = tmp_path / "runs" / report["job_id"]
    assert request.output_path.exists()
    assert (run_root / "subtitle-render-fallback.json").exists()
    assert report["subtitles"]["requested_mode"] == "burn"
    assert report["subtitles"]["mode"] == "none"
    assert report["fallbacks"][0]["stage"] == "subtitle_render"


async def test_best_effort_pipeline_keeps_cloned_voice_when_background_separation_fails(
    tmp_path: Path,
    profiles_file: Path,
    fixture_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = PipelineRequest(
        input_path=fixture_video,
        output_path=tmp_path / "localized-background-fallback.mp4",
        target_language="en",
        voice_profile_name="target_voice",
        face_profile_name="target_face",
        profiles_path=profiles_file,
        runs_dir=tmp_path / "runs",
        provider_mode="real",
        subtitle_mode="burn",
    )
    settings = Settings(
        GENERATION_FAILURE_POLICY="best_effort",
        PRESERVE_BACKGROUND_AUDIO=True,
    )

    def reject_background_separation(*_args, **_kwargs):
        raise RuntimeError("background separator failed")

    monkeypatch.setattr(
        "video_localizer.pipeline.separate_background_audio",
        reject_background_separation,
    )
    providers = build_providers(settings, "mock")
    report = await run_pipeline(request, providers, settings)

    run_root = tmp_path / "runs" / report["job_id"]
    assert request.output_path.exists()
    assert (run_root / "background-fallback.json").exists()
    assert report["fallbacks"][0]["stage"] == "background_audio"
    assert report["provider_results"]["background"]["fallback"] == "cloned_voice_only"


async def test_best_effort_pipeline_auto_repairs_measured_voice_timing(
    tmp_path: Path,
    profiles_file: Path,
    fixture_video: Path,
) -> None:
    request = PipelineRequest(
        input_path=fixture_video,
        output_path=tmp_path / "localized-auto-repair.mp4",
        target_language="en",
        voice_profile_name="target_voice",
        face_profile_name="target_face",
        profiles_path=profiles_file,
        runs_dir=tmp_path / "runs",
        provider_mode="mock",
        subtitle_mode="burn",
    )
    settings = Settings(GENERATION_FAILURE_POLICY="best_effort")
    base = build_providers(settings, "mock")
    translator = _RepairingTranslator(base.translator)
    voice_generator = _OverflowThenVoiceGenerator(base.voice_generator)
    providers = replace(
        base,
        translator=translator,
        voice_generator=voice_generator,
    )

    report = await run_pipeline(request, providers, settings)

    run_root = tmp_path / "runs" / report["job_id"]
    repaired_translation = json.loads(
        (run_root / "translation.json").read_text(encoding="utf-8")
    )
    self_check = json.loads((run_root / "self-check.json").read_text(encoding="utf-8"))
    repair_stage = next(
        stage for stage in self_check["stages"] if stage["name"] == "cloned_voice_repair_1"
    )
    voice_stage = next(
        stage for stage in self_check["stages"] if stage["name"] == "cloned_voice"
    )

    assert request.output_path.exists()
    assert translator.repair_calls == 1
    assert voice_generator.calls == 2
    assert repaired_translation["segments"][0]["text"] == "Short natural version."
    assert repair_stage["status"] == "warning"
    assert voice_stage["status"] == "passed"
    assert voice_stage["details"]["automatic_timing_repairs"] == 1


async def test_enabled_quality_standard_blocks_output_before_publish(
    tmp_path: Path,
    profiles_file: Path,
    fixture_video: Path,
) -> None:
    strict_profiles = tmp_path / "strict-profiles.yaml"
    strict_profiles.write_text(
        profiles_file.read_text(encoding="utf-8").replace(
            "    consent:\n      owner_id: person-001",
            "    metadata:\n"
            "      quality_standard:\n"
            "        enabled: true\n"
            "        name: newest\n"
            "    consent:\n"
            "      owner_id: person-001",
            1,
        ),
        encoding="utf-8",
    )
    request = PipelineRequest(
        input_path=fixture_video,
        output_path=tmp_path / "must-not-publish.mp4",
        target_language="en",
        voice_profile_name="target_voice",
        face_profile_name="target_face",
        profiles_path=strict_profiles,
        runs_dir=tmp_path / "runs",
        provider_mode="mock",
        subtitle_mode="burn",
    )

    with pytest.raises(ProviderError, match="blocked this video"):
        await run_pipeline(request, build_providers(Settings(), "mock"), Settings())

    assert not request.output_path.exists()
    run_roots = [path for path in request.runs_dir.iterdir() if path.is_dir()]
    assert len(run_roots) == 1
    quality_report = run_roots[0] / "quality-gate.json"
    assert quality_report.exists()
    assert '"passed": false' in quality_report.read_text(encoding="utf-8")
    self_check = json.loads(
        (run_roots[0] / "self-check.json").read_text(encoding="utf-8")
    )
    assert self_check["status"] == "failed"
    quality_stage = next(
        stage for stage in self_check["stages"] if stage["name"] == "quality_gate"
    )
    assert quality_stage["status"] == "failed"
