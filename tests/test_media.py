from __future__ import annotations

import subprocess
import wave
from array import array
from pathlib import Path

from video_localizer.media import (
    assemble_timed_audio,
    concat_video_segments,
    extract_audio,
    fit_audio_to_duration,
    media_duration,
    mix_narration_with_background,
    mux_audio,
    mute_audio_intervals,
    normalize_audio_loudness,
    prepare_lip_sync_chunks,
    prepare_selective_lip_sync_sections,
    smooth_visual_seams,
    stretch_video_to_duration,
)


def test_fit_audio_to_duration(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    fitted = tmp_path / "fitted.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            "2",
            "-c:a",
            "pcm_s16le",
            str(source),
        ],
        check=True,
        capture_output=True,
    )

    metadata = fit_audio_to_duration(source, fitted, 1.0)

    assert metadata["tempo"] == 2.0
    assert abs(media_duration(fitted) - 1.0) < 0.01


def test_normalize_audio_loudness_preserves_duration(tmp_path: Path) -> None:
    source = tmp_path / "quiet.wav"
    normalized = tmp_path / "normalized.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-filter:a",
            "volume=0.02",
            str(source),
        ],
        check=True,
        capture_output=True,
    )

    metadata = normalize_audio_loudness(
        source,
        normalized,
        target_loudness_lufs=-16.8,
        target_true_peak_dbfs=-1.5,
    )

    assert metadata["target_loudness_lufs"] == -16.8
    assert metadata["target_true_peak_dbfs"] == -1.5
    assert abs(media_duration(normalized) - 1.0) < 0.01


def test_assemble_timed_audio_uses_exact_offsets_and_duration(tmp_path: Path) -> None:
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    output = tmp_path / "timeline.wav"
    for path, frequency in ((first, 440), (second, 660)):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={frequency}:duration=0.3",
                str(path),
            ],
            check=True,
            capture_output=True,
        )

    metadata = assemble_timed_audio(
        [(first, 0.2), (second, 0.8)],
        output,
        target_duration=1.5,
    )

    assert metadata["clip_count"] == 2
    assert [clip["start"] for clip in metadata["clips"]] == [0.2, 0.8]
    assert abs(media_duration(output) - 1.5) < 0.01


def test_mix_narration_with_background_keeps_target_duration_and_stereo(
    tmp_path: Path,
) -> None:
    narration = tmp_path / "narration.wav"
    background = tmp_path / "background.wav"
    mixed = tmp_path / "mixed.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.2",
            "-ac",
            "1",
            str(narration),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=2",
            "-ac",
            "2",
            str(background),
        ],
        check=True,
        capture_output=True,
    )

    metadata = mix_narration_with_background(
        narration,
        background,
        mixed,
        target_duration=2.0,
    )
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(mixed),
        ],
        text=True,
        capture_output=True,
        check=True,
    )

    assert metadata["background_gain_db"] == -3.5
    assert abs(media_duration(mixed) - 2.0) < 0.01
    assert probe.stdout.strip() == "2"


def test_mux_audio_pads_to_exact_video_duration(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    narration = tmp_path / "short-narration.wav"
    output = tmp_path / "muxed.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.3",
            str(narration),
        ],
        check=True,
        capture_output=True,
    )

    mux_audio(fixture_video, narration, output)

    assert abs(media_duration(output) - media_duration(fixture_video)) < 0.05


def test_prepare_and_concat_lip_sync_chunks(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    audio = tmp_path / "voice.wav"
    extract_audio(fixture_video, audio)

    chunks, plan = prepare_lip_sync_chunks(
        fixture_video,
        audio,
        tmp_path / "chunks",
        max_chunk_seconds=0.6,
        scene_search_seconds=0.1,
    )
    joined = tmp_path / "joined.mp4"
    concat_video_segments([video for video, _ in chunks], joined)

    assert len(chunks) == 2
    assert plan["boundaries"] == [0.0, 0.6, 1.0]
    assert all(media_duration(video) <= 0.65 for video, _ in chunks)
    assert all(
        abs(media_duration(video) - media_duration(chunk_audio)) < 0.05
        for video, chunk_audio in chunks
    )
    assert abs(media_duration(joined) - media_duration(fixture_video)) < 0.05


def test_prepare_selective_lip_sync_sections_preserves_scene_timing(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    audio = tmp_path / "voice.wav"
    extract_audio(fixture_video, audio)

    sections = prepare_selective_lip_sync_sections(
        fixture_video,
        audio,
        [
            {"start": 0.0, "end": 0.4},
            {"start": 0.4, "end": 1.0},
        ],
        tmp_path / "selective",
    )

    assert len(sections) == 2
    assert abs(media_duration(sections[0][0]) - 0.4) < 0.05
    assert abs(media_duration(sections[0][1]) - 0.4) < 0.05
    assert abs(media_duration(sections[1][0]) - 0.6) < 0.05
    assert abs(media_duration(sections[1][1]) - 0.6) < 0.05


def test_smooth_visual_seams_preserves_duration(
    tmp_path: Path,
    fixture_video: Path,
) -> None:
    smoothed = tmp_path / "smoothed.mp4"

    metadata = smooth_visual_seams(fixture_video, smoothed, [0.6])

    assert metadata["applied"] is True
    assert metadata["seams"] == [0.6]
    assert abs(media_duration(smoothed) - media_duration(fixture_video)) < 0.05


def test_stretch_video_to_duration(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    stretched = tmp_path / "stretched.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x90:rate=24",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
        capture_output=True,
    )

    metadata = stretch_video_to_duration(source, stretched, 2.0)

    assert metadata["stretch_factor"] == 2.0
    assert abs(media_duration(stretched) - 2.0) < 0.05


def test_mute_audio_intervals(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    filtered = tmp_path / "filtered.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            "2",
            "-c:a",
            "pcm_s16le",
            str(source),
        ],
        check=True,
        capture_output=True,
    )

    metadata = mute_audio_intervals(source, filtered, [(0.75, 1.25)])

    with wave.open(str(filtered), "rb") as audio:
        sample_rate = audio.getframerate()
        samples = array("h", audio.readframes(audio.getnframes()))
    muted = samples[int(0.8 * sample_rate) : int(1.2 * sample_rate)]
    audible = samples[int(0.2 * sample_rate) : int(0.6 * sample_rate)]
    assert max(abs(sample) for sample in muted) == 0
    assert max(abs(sample) for sample in audible) > 100
    assert metadata["muted_seconds"] == 0.5
