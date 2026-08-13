from __future__ import annotations

import re
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

import typer
from PIL import Image, ImageDraw, ImageFont

from video_localizer.errors import MediaError
from video_localizer.media import probe_video, require_media_tools


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


def burn(
    input_path: Path = typer.Option(..., "--input", "-i", help="Input MP4."),
    subtitles_path: Path = typer.Option(..., "--subtitles", "-s", help="SRT subtitle file."),
    output_path: Path = typer.Option(..., "--out", "-o", help="Burned-in output MP4."),
) -> None:
    try:
        require_media_tools()
        burn_srt_with_overlay(input_path, subtitles_path, output_path)
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Burned-in video written to {output_path}")


def burn_srt_with_overlay(input_path: Path, subtitles_path: Path, output_path: Path) -> None:
    cues = parse_srt(subtitles_path)
    if not cues:
        raise MediaError(f"No subtitle cues found in {subtitles_path}")

    media = probe_video(input_path)
    stream = next(
        (item for item in media.get("streams", []) if item.get("codec_type") == "video"),
        {},
    )
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if not width or not height:
        raise MediaError(f"Could not determine video dimensions for {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="subtitle-overlays-") as tmp:
        overlay_paths = []
        for index, cue in enumerate(cues, start=1):
            overlay_path = Path(tmp) / f"cue-{index:04}.png"
            render_cue_png(cue.text, overlay_path, width, height)
            overlay_paths.append(overlay_path)

        command = ["ffmpeg", "-y", "-i", str(input_path)]
        for overlay_path in overlay_paths:
            command.extend(["-i", str(overlay_path)])

        filter_parts = []
        previous = "[0:v]"
        for index, cue in enumerate(cues, start=1):
            current = f"[v{index}]"
            filter_parts.append(
                f"{previous}[{index}:v]overlay=0:0:enable='between(t,{cue.start:.3f},{cue.end:.3f})'{current}"
            )
            previous = current

        command.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                previous,
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        if result.returncode != 0:
            raise MediaError(f"ffmpeg subtitle overlay burn failed: {result.stderr.strip()}")


def parse_srt(path: Path) -> list[Cue]:
    blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").strip())
    cues: list[Cue] = []
    for block in blocks:
        lines = [line.strip("\ufeff") for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        timing_line = next((line for line in lines if "-->" in line), "")
        if not timing_line:
            continue
        timing_index = lines.index(timing_line)
        start_text, end_text = [part.strip() for part in timing_line.split("-->", 1)]
        text = "\n".join(lines[timing_index + 1 :]).strip()
        if not text:
            continue
        cues.append(Cue(start=parse_srt_time(start_text), end=parse_srt_time(end_text), text=text))
    return cues


def parse_srt_time(value: str) -> float:
    match = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", value)
    if not match:
        raise MediaError(f"Invalid SRT timestamp: {value}")
    hours, minutes, seconds, millis = [int(part) for part in match.groups()]
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def render_cue_png(text: str, output_path: Path, width: int, height: int) -> None:
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    outer_margin = max(18, round(width * 0.05))
    safe_text_width = width - outer_margin * 2
    max_block_height = round(height * 0.28)
    padding_x = max(18, round(width * 0.04))
    padding_y = max(12, round(height * 0.014))
    font, lines = fit_text(draw, text, safe_text_width - padding_x * 2, max_block_height)
    line_boxes = [text_bbox(draw, line, font) for line in lines]
    line_gap = max(5, round(height * 0.007))
    block_height = sum(box[3] for box in line_boxes) + line_gap * (len(lines) - 1)
    box_height = block_height + padding_y * 2
    box_width = min(width - outer_margin * 2, max(box[2] for box in line_boxes) + padding_x * 2)
    box_x = (width - box_width) // 2
    box_y = max(0, height - box_height - max(28, round(height * 0.055)))
    draw.rounded_rectangle(
        (box_x, box_y, box_x + box_width, box_y + box_height),
        radius=max(8, round(height * 0.01)),
        fill=(0, 0, 0, 170),
    )
    y = box_y + padding_y
    for line, (left, top, text_width, line_height) in zip(lines, line_boxes):
        x = (width - text_width) // 2
        draw.text(
            (x - left, y - top),
            line,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 255),
        )
        y += line_height + line_gap
    image.save(output_path)


def fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    max_height: int,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str]]:
    start_size = max(20, round(max_width * 0.055))
    min_size = 14
    for size in range(start_size, min_size - 1, -1):
        font = load_font(size)
        lines = wrap_text(text, max_width, draw, font)
        boxes = [text_bbox(draw, line, font) for line in lines]
        line_gap = max(5, round(size * 0.25))
        height = sum(box[3] for box in boxes) + line_gap * (len(lines) - 1)
        if boxes and max(box[2] for box in boxes) <= max_width and height <= max_height:
            return font, lines
    font = load_font(min_size)
    return font, wrap_text(text, max_width, draw, font)


def wrap_text(
    text: str,
    max_width: int,
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> list[str]:
    lines: list[str] = []
    for paragraph in text.replace("\r", "").split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if text_bbox(draw, candidate, font)[2] <= max_width:
                current = candidate
                continue
            if current:
                lines.append(current)
            if text_bbox(draw, word, font)[2] <= max_width:
                current = word
            else:
                broken = textwrap.wrap(word, width=max(8, len(word) // 2), break_long_words=True)
                lines.extend(broken[:-1])
                current = broken[-1] if broken else ""
        if current:
            lines.append(current)
    return lines or [""]


def text_bbox(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> tuple[int, int, int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font, stroke_width=2)
    return left, top, right - left, bottom - top


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def main() -> None:
    typer.run(burn)


if __name__ == "__main__":
    main()
