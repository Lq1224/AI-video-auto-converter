from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from video_localizer.errors import MediaError


def require_media_tools() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise MediaError(f"Missing required media tool(s) on PATH: {', '.join(missing)}")


def probe_video(path: Path) -> dict:
    if not path.exists():
        raise MediaError(f"Input video not found: {path}")
    if not path.is_file():
        raise MediaError(f"Input is not a file: {path}")

    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise MediaError(f"Input video is unreadable by ffprobe: {result.stderr.strip()}")

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError("ffprobe returned invalid JSON.") from exc

    stream_types = {stream.get("codec_type") for stream in payload.get("streams", [])}
    if "video" not in stream_types:
        raise MediaError("Input file does not contain a video stream.")
    return payload


def extract_audio(video_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    _run(command, "audio extraction")


def extract_background_audio(video_path: Path, output_path: Path) -> None:
    """Extract a full-quality stereo copy for music/background separation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    _run(command, "background audio extraction")


def separate_background_audio(
    input_path: Path,
    output_root: Path,
    *,
    model: str = "htdemucs",
) -> tuple[Path, dict]:
    """Use Demucs to remove speech while retaining music and ambient sound."""
    if not input_path.exists():
        raise MediaError(f"Background-separation input not found: {input_path}")
    output_root.mkdir(parents=True, exist_ok=True)
    expected_path = output_root / model / input_path.stem / "no_vocals.wav"
    reused = expected_path.exists() and expected_path.stat().st_size > 0
    if not reused:
        command = [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems",
            "vocals",
            "-n",
            model,
            "-o",
            str(output_root),
            str(input_path),
        ]
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise MediaError(
                "Background separation failed. Install Demucs with "
                f"`python -m pip install demucs`, then retry. Details: {detail}"
            )
    if not expected_path.exists() or expected_path.stat().st_size == 0:
        candidates = list((output_root / model).glob("**/no_vocals.wav"))
        if len(candidates) == 1:
            expected_path = candidates[0]
        else:
            raise MediaError(
                f"Demucs finished but no unique no_vocals.wav was found under {output_root / model}"
            )
    return expected_path, {
        "provider": "demucs",
        "model": model,
        "input_path": str(input_path),
        "background_path": str(expected_path),
        "reused": reused,
    }


def mix_narration_with_background(
    narration_path: Path,
    background_path: Path,
    output_path: Path,
    *,
    target_duration: float,
    background_gain_db: float = -3.5,
    target_loudness_lufs: float = -19.0,
    target_true_peak_dbfs: float = -1.5,
) -> dict:
    """Mix dry narration with a speech-free background using the `newest` balance."""
    if target_duration <= 0:
        raise MediaError("Final audio mix duration must be greater than zero.")
    for path in (narration_path, background_path):
        if not path.exists():
            raise MediaError(f"Final audio mix input not found: {path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filters = (
        "[0:a]aformat=sample_rates=44100:channel_layouts=mono,"
        "pan=stereo|c0=c0|c1=c0[voice];"
        "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,"
        f"volume={background_gain_db:.2f}dB[background];"
        "[voice][background]amix=inputs=2:duration=longest:normalize=1,"
        f"apad=whole_dur={target_duration:.3f},"
        f"atrim=duration={target_duration:.3f},asetpts=PTS-STARTPTS,"
        f"loudnorm=I={target_loudness_lufs:.1f}:LRA=7:TP={target_true_peak_dbfs:.1f}[mix]"
    )
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(narration_path),
        "-i",
        str(background_path),
        "-filter_complex",
        filters,
        "-map",
        "[mix]",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    _run(command, "narration and background mix")
    return {
        "narration_path": str(narration_path),
        "background_path": str(background_path),
        "output_path": str(output_path),
        "target_duration": round(target_duration, 3),
        "background_gain_db": round(background_gain_db, 2),
        "target_loudness_lufs": round(target_loudness_lufs, 1),
        "target_true_peak_dbfs": round(target_true_peak_dbfs, 1),
    }


def prepare_lip_sync_chunks(
    video_path: Path,
    audio_path: Path,
    output_dir: Path,
    *,
    max_chunk_seconds: float,
    scene_search_seconds: float = 5.0,
    scene_threshold: float = 0.2,
) -> tuple[list[tuple[Path, Path]], dict]:
    """Split long lip-sync inputs at nearby real scene cuts."""
    if max_chunk_seconds <= 0:
        raise MediaError("Lip-sync chunk duration must be greater than zero.")
    duration = media_duration(video_path)
    scene_cuts = _detect_scene_cuts(video_path, threshold=scene_threshold)
    boundaries = [0.0]
    start = 0.0
    while duration - start > max_chunk_seconds:
        latest = start + max_chunk_seconds
        earliest = max(start + 1.0, latest - scene_search_seconds)
        candidates = [cut for cut in scene_cuts if earliest <= cut <= latest]
        boundary = max(candidates) if candidates else latest
        boundaries.append(round(boundary, 6))
        start = boundary
    boundaries.append(duration)

    output_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[tuple[Path, Path]] = []
    chunk_metadata: list[dict] = []
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1):
        chunk_duration = end - start
        video_chunk = output_dir / f"chunk-{index:03}.mp4"
        audio_chunk = output_dir / f"chunk-{index:03}.wav"
        if not video_chunk.exists() or video_chunk.stat().st_size == 0:
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(video_path),
                    "-vf",
                    (
                        f"trim=start={start:.6f}:end={end:.6f},"
                        "setpts=PTS-STARTPTS"
                    ),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(video_chunk),
                ],
                f"lip-sync video chunk {index}",
            )
        if not audio_chunk.exists() or audio_chunk.stat().st_size == 0:
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(audio_path),
                    "-filter:a",
                    (
                        f"atrim=start={start:.6f}:end={end:.6f},"
                        "asetpts=PTS-STARTPTS,"
                        f"apad=whole_dur={chunk_duration:.6f},"
                        f"atrim=duration={chunk_duration:.6f}"
                    ),
                    "-ac",
                    "1",
                    "-ar",
                    "44100",
                    "-c:a",
                    "pcm_s16le",
                    str(audio_chunk),
                ],
                f"lip-sync audio chunk {index}",
            )
        chunks.append((video_chunk, audio_chunk))
        chunk_metadata.append(
            {
                "index": index,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(chunk_duration, 3),
                "video": str(video_chunk),
                "audio": str(audio_chunk),
            }
        )
    return chunks, {
        "duration": round(duration, 3),
        "max_chunk_seconds": round(max_chunk_seconds, 3),
        "scene_search_seconds": round(scene_search_seconds, 3),
        "scene_threshold": scene_threshold,
        "scene_cuts": [round(value, 3) for value in scene_cuts],
        "boundaries": [round(value, 3) for value in boundaries],
        "chunks": chunk_metadata,
    }


def prepare_selective_lip_sync_sections(
    video_path: Path,
    audio_path: Path,
    sections: list[dict],
    output_dir: Path,
) -> list[tuple[Path, Path]]:
    """Extract exact scene-aligned video/audio sections for selective lip-sync."""
    if not sections:
        raise MediaError("At least one selective lip-sync section is required.")
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[tuple[Path, Path]] = []
    for index, section in enumerate(sections, start=1):
        start = float(section["start"])
        end = float(section["end"])
        section_duration = end - start
        if start < 0 or section_duration <= 0:
            raise MediaError(f"Selective lip-sync section {index} has invalid timing.")
        video_section = output_dir / f"scene-{index:03}.mp4"
        audio_section = output_dir / f"scene-{index:03}.wav"
        if not video_section.exists() or video_section.stat().st_size == 0:
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(video_path),
                    "-vf",
                    f"trim=start={start:.6f}:end={end:.6f},setpts=PTS-STARTPTS",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(video_section),
                ],
                f"selective lip-sync video scene {index}",
            )
        if not audio_section.exists() or audio_section.stat().st_size == 0:
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(audio_path),
                    "-filter:a",
                    (
                        f"atrim=start={start:.6f}:end={end:.6f},"
                        "asetpts=PTS-STARTPTS,"
                        f"apad=whole_dur={section_duration:.6f},"
                        f"atrim=duration={section_duration:.6f}"
                    ),
                    "-ac",
                    "1",
                    "-ar",
                    "44100",
                    "-c:a",
                    "pcm_s16le",
                    str(audio_section),
                ],
                f"selective lip-sync audio scene {index}",
            )
        prepared.append((video_section, audio_section))
    return prepared


def concat_video_segments(segment_paths: list[Path], output_path: Path) -> None:
    """Join independently encoded scenes without carrying broken H.264 state across cuts."""
    if not segment_paths:
        raise MediaError("At least one video segment is required for concatenation.")
    for path in segment_paths:
        if not path.exists():
            raise MediaError(f"Video segment not found: {path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    first_info = probe_video(segment_paths[0])
    first_video = next(
        (
            stream
            for stream in first_info.get("streams", [])
            if stream.get("codec_type") == "video"
        ),
        None,
    )
    if not first_video:
        raise MediaError(f"Could not find a video stream in {segment_paths[0]}")
    fps = _frame_rate_to_float(
        str(first_video.get("avg_frame_rate") or first_video.get("r_frame_rate") or "")
    )
    command = ["ffmpeg", "-y"]
    for path in segment_paths:
        command.extend(["-i", str(path)])
    filters = [
        f"[{index}:v]settb=AVTB,setpts=PTS-STARTPTS,setsar=1[scene{index}]"
        for index in range(len(segment_paths))
    ]
    joined_filter = (
        "".join(f"[scene{index}]" for index in range(len(segment_paths)))
        + f"concat=n={len(segment_paths)}:v=1:a=0"
    )
    if fps:
        joined_filter += f",fps={fps:.6f}"
    filters.append(joined_filter + ",format=yuv420p[joined]")
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[joined]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    _run(
        command,
        "lip-sync chunk concatenation",
    )


def smooth_visual_seams(
    input_path: Path,
    output_path: Path,
    seam_times: list[float],
    *,
    transition_seconds: float = 0.1,
) -> dict:
    """Replace short generated seam intervals with a frozen-frame crossfade."""
    if transition_seconds <= 0:
        raise MediaError("Visual seam transition must be greater than zero.")
    duration = media_duration(input_path)
    info = probe_video(input_path)
    video_stream = next(
        (
            stream
            for stream in info.get("streams", [])
            if stream.get("codec_type") == "video"
        ),
        None,
    )
    if not video_stream:
        raise MediaError(f"Could not find video stream for {input_path}")
    fps = _frame_rate_to_float(
        str(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "")
    ) or 30.0
    frame_duration = 1.0 / fps
    half_transition = transition_seconds / 2.0
    valid_seams = sorted(
        {
            float(value)
            for value in seam_times
            if half_transition + frame_duration
            < float(value)
            < duration - half_transition - frame_duration
        }
    )
    for previous, current in zip(valid_seams, valid_seams[1:]):
        if current - previous <= transition_seconds + frame_duration:
            raise MediaError("Visual seam transitions overlap.")
    if not valid_seams:
        shutil.copy2(input_path, output_path)
        return {
            "applied": False,
            "seams": [],
            "transition_seconds": transition_seconds,
        }

    branch_count = len(valid_seams) * 3 + 1
    branch_labels = [f"seamx{index}" for index in range(branch_count)]
    filters = [
        f"[0:v]split={branch_count}"
        + "".join(f"[{label}]" for label in branch_labels)
    ]
    ordered_outputs: list[str] = []
    branch_index = 0
    cursor = 0.0
    for index, seam_time in enumerate(valid_seams):
        start = seam_time - half_transition
        end = seam_time + half_transition
        normal = f"seamnormal{index}"
        before = f"seambefore{index}"
        after = f"seamafter{index}"
        transition = f"seamtransition{index}"
        filters.append(
            f"[{branch_labels[branch_index]}]"
            f"trim=start={cursor:.6f}:end={start:.6f},"
            f"settb=AVTB,setpts=PTS-STARTPTS[{normal}]"
        )
        branch_index += 1
        ordered_outputs.append(f"[{normal}]")
        filters.append(
            f"[{branch_labels[branch_index]}]"
            f"trim=start={start - frame_duration:.6f}:end={start:.6f},"
            f"settb=AVTB,setpts=PTS-STARTPTS,fps={fps:.6f},"
            f"tpad=stop_mode=clone:stop_duration={transition_seconds:.6f}[{before}]"
        )
        branch_index += 1
        filters.append(
            f"[{branch_labels[branch_index]}]"
            f"trim=start={end:.6f}:end={end + frame_duration:.6f},"
            f"settb=AVTB,setpts=PTS-STARTPTS,fps={fps:.6f},"
            f"tpad=stop_mode=clone:stop_duration={transition_seconds:.6f}[{after}]"
        )
        branch_index += 1
        filters.append(
            f"[{before}][{after}]"
            f"xfade=transition=fade:duration={transition_seconds:.6f}:offset=0,"
            f"trim=duration={transition_seconds:.6f},"
            f"settb=AVTB,setpts=PTS-STARTPTS[{transition}]"
        )
        ordered_outputs.append(f"[{transition}]")
        cursor = end
    filters.append(
        f"[{branch_labels[branch_index]}]"
        f"trim=start={cursor:.6f}:end={duration:.6f},"
        "settb=AVTB,setpts=PTS-STARTPTS[seamnormalend]"
    )
    ordered_outputs.append("[seamnormalend]")
    filters.append(
        "".join(ordered_outputs)
        + f"concat=n={len(ordered_outputs)}:v=1:a=0,"
        f"fps={fps:.6f},format=yuv420p[seamout]"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[seamout]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        "generated visual seam smoothing",
    )
    return {
        "applied": True,
        "method": "frozen-frame-crossfade",
        "seams": [round(value, 3) for value in valid_seams],
        "transition_seconds": transition_seconds,
        "frames_per_second": round(fps, 3),
    }


def _detect_scene_cuts(input_path: Path, *, threshold: float) -> list[float]:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(input_path),
        "-vf",
        f"select='gt(scene,{threshold:.3f})',metadata=print",
        "-an",
        "-f",
        "null",
        "NUL" if sys.platform == "win32" else "/dev/null",
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise MediaError(f"Scene-cut detection failed: {result.stderr.strip()}")
    return [
        float(match)
        for match in re.findall(r"pts_time:([0-9]+(?:\.[0-9]+)?)", result.stderr)
    ]


def convert_audio_to_wav(input_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    _run(command, "audio conversion")


def mute_audio_intervals(
    input_path: Path,
    output_path: Path,
    intervals: list[tuple[float, float]],
) -> dict:
    valid = [(max(0.0, start), end) for start, end in intervals if end > max(0.0, start)]
    if not valid:
        shutil.copy2(input_path, output_path)
        return {"intervals": [], "muted_seconds": 0.0}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    conditions = "+".join(
        f"between(t\\,{start:.3f}\\,{end:.3f})" for start, end in valid
    )
    filters = f"asetpts=PTS-STARTPTS,aeval=if({conditions}\\,0\\,val(0))"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-filter:a",
        filters,
        "-ac",
        "1",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    _run(command, "unclear speech muting")
    return {
        "intervals": [
            {"start": round(start, 3), "end": round(end, 3)} for start, end in valid
        ],
        "muted_seconds": round(sum(end - start for start, end in valid), 3),
    }


def media_duration(path: Path) -> float:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise MediaError(f"Could not determine media duration for {path}: {result.stderr.strip()}")
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise MediaError(f"ffprobe returned invalid duration for {path}: {result.stdout}") from exc
    if duration <= 0:
        raise MediaError(f"Media duration must be greater than zero for {path}")
    return duration


def fit_audio_to_duration(input_path: Path, output_path: Path, target_duration: float) -> dict:
    if target_duration <= 0:
        raise MediaError("Target audio duration must be greater than zero.")
    input_duration = media_duration(input_path)
    tempo = input_duration / target_duration
    filters = _atempo_filters(tempo)
    filters.extend(
        [
            "apad",
            f"atrim=duration={target_duration:.3f}",
            "asetpts=PTS-STARTPTS",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-filter:a",
        ",".join(filters),
        "-ac",
        "1",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    _run(command, "audio duration fitting")
    return {
        "input_duration": round(input_duration, 3),
        "target_duration": round(target_duration, 3),
        "tempo": round(tempo, 3),
    }


def assemble_timed_audio(
    clips: list[tuple[Path, float]],
    output_path: Path,
    *,
    target_duration: float,
) -> dict:
    """Place narration clips at exact timeline offsets without moving the video."""
    if target_duration <= 0:
        raise MediaError("Target audio duration must be greater than zero.")
    if not clips:
        raise MediaError("At least one timed audio clip is required.")
    for path, start in clips:
        if not path.exists():
            raise MediaError(f"Timed audio clip not found: {path}")
        if start < 0:
            raise MediaError("Timed audio clip start must not be negative.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-y"]
    filters: list[str] = []
    labels: list[str] = []
    for index, (path, start) in enumerate(clips):
        command.extend(["-i", str(path)])
        label = f"clip{index}"
        delay_ms = round(start * 1000)
        filters.append(
            f"[{index}:a]aformat=sample_rates=44100:channel_layouts=mono,"
            f"adelay={delay_ms}:all=1[{label}]"
        )
        labels.append(f"[{label}]")
    filters.append(
        f"anullsrc=r=44100:cl=mono:d={target_duration:.3f}[timeline_silence]"
    )
    labels.append("[timeline_silence]")
    filters.append(
        "".join(labels)
        + f"amix=inputs={len(labels)}:duration=longest:normalize=0,"
        + f"atrim=duration={target_duration:.3f},asetpts=PTS-STARTPTS[out]"
    )
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-ac",
            "1",
            "-ar",
            "44100",
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ]
    )
    _run(command, "timed narration assembly")
    return {
        "target_duration": round(target_duration, 3),
        "clip_count": len(clips),
        "clips": [
            {
                "path": str(path),
                "start": round(start, 3),
                "duration": round(media_duration(path), 3),
            }
            for path, start in clips
        ],
    }


def normalize_audio_loudness(
    input_path: Path,
    output_path: Path,
    *,
    target_loudness_lufs: float,
    target_true_peak_dbfs: float,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-filter:a",
        (
            f"loudnorm=I={target_loudness_lufs:.1f}:"
            f"TP={target_true_peak_dbfs:.1f}:LRA=7"
        ),
        "-ac",
        "1",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    _run(command, "audio loudness normalization")
    return {
        "target_loudness_lufs": round(target_loudness_lufs, 1),
        "target_true_peak_dbfs": round(target_true_peak_dbfs, 1),
    }


def stretch_video_to_duration(input_path: Path, output_path: Path, target_duration: float) -> dict:
    if target_duration <= 0:
        raise MediaError("Target video duration must be greater than zero.")
    input_duration = media_duration(input_path)
    stretch_factor = target_duration / input_duration
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vf",
        (
            f"setpts={stretch_factor:.6f}*PTS,"
            f"tpad=stop_mode=clone:stop_duration={target_duration:.3f},"
            f"trim=duration={target_duration:.3f},setpts=PTS-STARTPTS"
        ),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    _run(command, "video duration stretching")
    return {
        "input_duration": round(input_duration, 3),
        "target_duration": round(target_duration, 3),
        "stretch_factor": round(stretch_factor, 3),
    }


def mux_audio(video_path: Path, audio_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_duration = media_duration(video_path)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-af",
        (
            f"apad=whole_dur={target_duration:.6f},"
            f"atrim=duration={target_duration:.6f},asetpts=PTS-STARTPTS"
        ),
        "-c:a",
        "aac",
        "-t",
        f"{target_duration:.6f}",
        str(output_path),
    ]
    _run(command, "final mux")


def prepare_video_for_piapi(input_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-an",
        "-vf",
        "scale='if(gt(iw,ih),720,-2)':'if(gt(iw,ih),-2,720)'",
        "-r",
        "25",
        "-frames:v",
        "600",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    _run(command, "PiAPI video preparation")


def prepare_video_for_wavespeed(input_path: Path, output_path: Path) -> dict:
    input_size = input_path.stat().st_size
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-an",
        "-vf",
        (
            "scale='if(gt(iw,ih),1280,720)':'if(gt(iw,ih),720,1280)':"
            "force_original_aspect_ratio=decrease,"
            "pad='if(gt(iw,ih),1280,720)':'if(gt(iw,ih),720,1280)':"
            "(ow-iw)/2:(oh-ih)/2,"
            "fps=30"
        ),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "30",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    _run(command, "WaveSpeed upload video preparation")
    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "input_size_mb": round(input_size / 1024 / 1024, 2),
        "output_size_mb": round(output_path.stat().st_size / 1024 / 1024, 2),
    }


def prepare_video_segment_for_piapi(
    input_path: Path,
    output_path: Path,
    *,
    start_seconds: float,
    duration_seconds: float,
    fps: int,
    max_frames: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start_seconds:.3f}",
        "-t",
        f"{duration_seconds:.3f}",
        "-i",
        str(input_path),
        "-an",
        "-vf",
        "scale='if(gt(iw,ih),720,-2)':'if(gt(iw,ih),-2,720)'",
        "-r",
        str(fps),
        "-frames:v",
        str(max_frames),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    _run(command, "PiAPI video segment preparation")


def concat_videos(video_paths: list[Path], output_path: Path) -> None:
    if not video_paths:
        raise MediaError("No video chunks provided for concatenation.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    list_path = output_path.with_suffix(".concat.txt")
    list_path.write_text(
        "".join(f"file '{path.resolve()}'\n" for path in video_paths),
        encoding="utf-8",
    )
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-c",
        "copy",
        str(output_path),
    ]
    try:
        _run(command, "video chunk concatenation")
    finally:
        list_path.unlink(missing_ok=True)


def normalize_video_like(source_path: Path, input_path: Path, output_path: Path) -> None:
    source_info = probe_video(source_path)
    source_duration = float(source_info.get("format", {}).get("duration") or 0)
    video_stream = next(
        (stream for stream in source_info.get("streams", []) if stream.get("codec_type") == "video"),
        None,
    )
    if not video_stream:
        raise MediaError(f"Could not find source video stream for {source_path}")

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    fps = _frame_rate_to_float(
        str(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "")
    )
    if width <= 0 or height <= 0:
        raise MediaError(f"Could not determine source video size for {source_path}")
    if source_duration <= 0:
        raise MediaError(f"Could not determine source video duration for {source_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps_value = f"{fps:.3f}" if fps else "30"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vf",
        (
            f"scale={width}:{height},fps={fps_value},"
            f"tpad=stop_mode=clone:stop_duration={source_duration:.3f},"
            f"trim=duration={source_duration:.3f},setpts=PTS-STARTPTS"
        ),
        "-r",
        fps_value,
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    _run(command, "video normalization")


def mux_audio_with_soft_subtitles(
    video_path: Path,
    audio_path: Path,
    subtitles_path: Path,
    output_path: Path,
    *,
    language: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_duration = media_duration(video_path)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-i",
        str(subtitles_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-c:v",
        "copy",
        "-af",
        (
            f"apad=whole_dur={target_duration:.6f},"
            f"atrim=duration={target_duration:.6f},asetpts=PTS-STARTPTS"
        ),
        "-c:a",
        "aac",
        "-c:s",
        "mov_text",
        "-metadata:s:s:0",
        f"language={_mp4_subtitle_language(language)}",
        "-disposition:s:0",
        "default",
        "-t",
        f"{target_duration:.6f}",
        str(output_path),
    ]
    _run(command, "soft subtitle mux")


def burn_subtitles(video_path: Path, subtitles_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"subtitles=filename={_escape_filter_path(subtitles_path)}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(output_path),
    ]
    _run(command, "subtitle burn")


def _escape_filter_path(path: Path) -> str:
    # ffmpeg's subtitles filter receives a filter expression, not a shell command.
    value = str(path.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return f"'{value}'"


def _mp4_subtitle_language(language: str) -> str:
    return {"en": "eng"}.get(language.lower(), language.lower())


def _frame_rate_to_float(value: str) -> float | None:
    if not value or value == "0/0":
        return None
    if "/" not in value:
        try:
            return float(value)
        except ValueError:
            return None
    numerator, denominator = value.split("/", 1)
    try:
        denominator_float = float(denominator)
        if denominator_float == 0:
            return None
        return float(numerator) / denominator_float
    except ValueError:
        return None


def _atempo_filters(tempo: float) -> list[str]:
    if tempo <= 0:
        raise MediaError("Audio tempo must be greater than zero.")
    filters: list[str] = []
    remaining = tempo
    while remaining > 2.0:
        filters.append("atempo=2.000")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.500")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.3f}")
    return filters


def _run(command: list[str], label: str) -> None:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise MediaError(f"ffmpeg {label} failed: {result.stderr.strip()}")
