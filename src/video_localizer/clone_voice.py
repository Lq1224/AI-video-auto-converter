from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import httpx
import typer
import yaml
from dotenv import load_dotenv

from video_localizer.config import Settings


def clone_elevenlabs_voice(
    sample: Annotated[
        list[Path],
        typer.Option(
            "--sample",
            "-s",
            exists=True,
            file_okay=True,
            dir_okay=False,
            help="Consented clean voice sample audio file. Repeat for multiple samples.",
        ),
    ],
    profile: Annotated[
        str,
        typer.Option("--profile", help="Voice profile name to create/update in profiles.yaml."),
    ] = "target_voice",
    name: Annotated[
        str,
        typer.Option("--name", help="Name for the cloned voice in ElevenLabs."),
    ] = "Target Cloned Voice",
    owner_name: Annotated[
        str,
        typer.Option(
            "--owner-name", help="Name/id of the person who owns or consented to the voice."
        ),
    ] = "Consented Voice Owner",
    owner_id: Annotated[
        str,
        typer.Option("--owner-id", help="Stable owner id for provenance metadata."),
    ] = "target-voice-owner",
    profiles_path: Annotated[
        Path,
        typer.Option("--profiles", help="Path to profiles.yaml."),
    ] = Path("profiles.yaml"),
    remove_background_noise: Annotated[
        bool,
        typer.Option("--remove-background-noise/--keep-background-noise"),
    ] = False,
) -> None:
    load_dotenv(".env")
    settings = Settings()
    if not settings.elevenlabs_api_key:
        raise typer.BadParameter("ELEVENLABS_API_KEY is missing in .env")
    if not sample:
        raise typer.BadParameter("At least one --sample audio file is required.")

    files = []
    handles = []
    try:
        for path in sample:
            handle = path.open("rb")
            handles.append(handle)
            files.append(("files", (path.name, handle, _content_type(path))))

        response = httpx.post(
            f"{settings.elevenlabs_base_url.rstrip('/')}/v1/voices/add",
            headers={"xi-api-key": settings.elevenlabs_api_key},
            data={
                "name": name,
                "description": f"Consented cloned voice for {owner_name}",
                "remove_background_noise": str(remove_background_noise).lower(),
            },
            files=files,
            timeout=180,
        )
    finally:
        for handle in handles:
            handle.close()

    if not response.is_success:
        typer.echo(
            f"ElevenLabs voice clone creation failed with HTTP {response.status_code}: "
            f"{response.text[:1000]}",
            err=True,
        )
        raise typer.Exit(code=1)

    payload = response.json()
    voice_id = payload.get("voice_id")
    if not voice_id:
        typer.echo(f"ElevenLabs did not return a voice_id: {payload}", err=True)
        raise typer.Exit(code=1)

    _update_profiles(
        profiles_path=profiles_path,
        profile=profile,
        voice_id=voice_id,
        sample_paths=sample,
        owner_name=owner_name,
        owner_id=owner_id,
    )
    typer.echo(f"Created ElevenLabs cloned voice for profile '{profile}'.")
    typer.echo(f"Voice id: {voice_id}")
    typer.echo(f"Updated: {profiles_path}")


def _content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".mp3":
        return "audio/mpeg"
    if suffix == ".m4a":
        return "audio/mp4"
    if suffix == ".wav":
        return "audio/wav"
    return "application/octet-stream"


def _update_profiles(
    *,
    profiles_path: Path,
    profile: str,
    voice_id: str,
    sample_paths: list[Path],
    owner_name: str,
    owner_id: str,
    clone_type: str = "instant",
    model_id: str | None = None,
    state_path: Path | None = None,
) -> None:
    data = (
        yaml.safe_load(profiles_path.read_text(encoding="utf-8")) if profiles_path.exists() else {}
    )
    data.setdefault("voice_profiles", {})
    voice_profiles = data["voice_profiles"]
    timestamp = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    first_sample = str(sample_paths[0])
    voice_profiles[profile] = {
        "provider": "elevenlabs",
        "provider_asset_id": voice_id,
        "sample_path": first_sample,
        "metadata": {
            "voice_clone_type": clone_type,
            "localization_mode": "profile_tts" if clone_type == "professional" else "default",
            **({"model_id": model_id} if model_id else {}),
            **({"state_path": str(state_path)} if state_path else {}),
            "sample_paths": [str(path) for path in sample_paths],
        },
        "consent": {
            "owner_id": owner_id,
            "owner_name": owner_name,
            "consent_timestamp": timestamp,
            "allowed_languages": ["en"],
            "allowed_usage": ["localization", "voice_clone"],
            "source_sample_path": first_sample,
            "provider_asset_id": voice_id,
            "expires_at": None,
        },
    }
    profiles_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def main() -> None:
    typer.run(clone_elevenlabs_voice)


if __name__ == "__main__":
    main()
