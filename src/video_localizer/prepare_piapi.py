from __future__ import annotations

from pathlib import Path

import typer

from video_localizer.errors import VideoLocalizerError
from video_localizer.media import prepare_video_for_piapi, require_media_tools


def prepare(
    input_path: Path = typer.Option(..., "--input", "-i", help="Source video."),
    output_path: Path = typer.Option(
        Path("output/piapi-input.mp4"),
        "--out",
        "-o",
        help="PiAPI-ready MP4 output path.",
    ),
) -> None:
    try:
        require_media_tools()
        prepare_video_for_piapi(input_path, output_path)
    except VideoLocalizerError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"PiAPI-ready video written to {output_path}")


def main() -> None:
    typer.run(prepare)


if __name__ == "__main__":
    main()
