from __future__ import annotations

import base64
import json
import re
import time
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any

import httpx
import requests
import typer
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from pydantic import BaseModel, Field

from video_localizer.clone_voice import _update_profiles
from video_localizer.config import Settings


DEFAULT_MODEL = "eleven_multilingual_v2"
RECOMMENDED_SAMPLE_SECONDS = 30 * 60

app = typer.Typer(
    no_args_is_help=True,
    help="Create, verify, train, and activate a consented ElevenLabs Professional Voice Clone.",
)


class PvcSampleState(BaseModel):
    sample_id: str
    file_name: str | None = None
    source_path: str | None = None
    duration_secs: float = 0
    separation_status: str = "not_started"
    speakers: dict[str, float] = Field(default_factory=dict)
    selected_speaker_ids: list[str] = Field(default_factory=list)


class PvcState(BaseModel):
    version: int = 1
    profile_name: str
    voice_id: str
    name: str
    sample_language: str
    description: str
    owner_name: str
    owner_id: str
    consent_confirmed_at: str
    samples: list[PvcSampleState] = Field(default_factory=list)
    verification_status: str | None = None
    model_id: str = DEFAULT_MODEL
    training_state: str = "not_started"


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _state_path(profile: str, state_dir: Path) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", profile).strip("._")
    if not safe_name:
        raise typer.BadParameter("Profile name must contain at least one letter or number.")
    return state_dir / f"{safe_name}.json"


def _load_state(profile: str, state_dir: Path) -> tuple[PvcState, Path]:
    path = _state_path(profile, state_dir)
    if not path.exists():
        raise typer.BadParameter(
            f"No PVC state exists for profile '{profile}'. Run 'professional-voice-clone create' first."
        )
    try:
        return PvcState.model_validate_json(path.read_text(encoding="utf-8")), path
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(f"Could not read PVC state {path}: {exc}") from exc


def _save_state(state: PvcState, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(state.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _client() -> tuple[ElevenLabs, Settings]:
    load_dotenv(".env")
    settings = Settings()
    if not settings.elevenlabs_api_key:
        raise typer.BadParameter("ELEVENLABS_API_KEY is missing in .env")
    return ElevenLabs(api_key=settings.elevenlabs_api_key), settings


def _sample_by_id(state: PvcState, sample_id: str) -> PvcSampleState:
    for sample in state.samples:
        if sample.sample_id == sample_id:
            return sample
    raise typer.BadParameter(
        f"Unknown sample id '{sample_id}'. Run the status command to list IDs."
    )


def _fine_tuning_state(voice: Any, model_id: str) -> str:
    fine_tuning = _value(voice, "fine_tuning")
    states = _value(fine_tuning, "state", {}) or {}
    return str(states.get(model_id) or "not_started")


def _fine_tuning_progress(voice: Any, model_id: str) -> float | None:
    fine_tuning = _value(voice, "fine_tuning")
    progress = _value(fine_tuning, "progress", {}) or {}
    value = progress.get(model_id)
    return float(value) if value is not None else None


def _value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _update_separation(sample: PvcSampleState, response: Any) -> str:
    status = str(_value(response, "status", "unknown"))
    sample.separation_status = status
    sample.selected_speaker_ids = list(_value(response, "selected_speaker_ids", []) or [])
    speakers = _value(response, "speakers", {}) or {}
    values = speakers.values() if isinstance(speakers, dict) else speakers
    sample.speakers = {
        str(_value(speaker, "speaker_id")): float(_value(speaker, "duration_secs", 0))
        for speaker in values
        if speaker is not None
    }
    return status


def _get_json(settings: Settings, path: str) -> dict[str, Any]:
    response = requests.get(
        f"{settings.elevenlabs_base_url.rstrip('/')}/{path.lstrip('/')}",
        headers={"xi-api-key": settings.elevenlabs_api_key or ""},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"ElevenLabs returned an unexpected response for {path}.")
    return payload


def _get_separation(
    client: ElevenLabs,
    settings: Settings,
    voice_id: str,
    sample_id: str,
) -> Any:
    try:
        return client.voices.pvc.samples.speakers.get(voice_id, sample_id)
    except httpx.TransportError:
        typer.echo("SDK connection dropped; retrying the speaker status through HTTPS.")
        return _get_json(
            settings,
            f"v1/voices/pvc/{voice_id}/samples/{sample_id}/speakers",
        )


def _get_speaker_audio(
    client: ElevenLabs,
    settings: Settings,
    voice_id: str,
    sample_id: str,
    speaker_id: str,
) -> Any:
    try:
        return client.voices.pvc.samples.speakers.audio.get(voice_id, sample_id, speaker_id)
    except httpx.TransportError:
        typer.echo("SDK connection dropped; retrying the speaker audio through HTTPS.")
        return _get_json(
            settings,
            f"v1/voices/pvc/{voice_id}/samples/{sample_id}/speakers/{speaker_id}/audio",
        )


def _get_voice(client: ElevenLabs, settings: Settings, voice_id: str) -> Any:
    try:
        return client.voices.get(voice_id)
    except httpx.TransportError:
        typer.echo("SDK connection dropped; retrying voice status through HTTPS.")
        return _get_json(settings, f"v1/voices/{voice_id}")


@app.command("create")
def create_voice(
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    name: Annotated[str, typer.Option("--name")] = "Professional Target Voice",
    sample_language: Annotated[
        str,
        typer.Option(
            "--sample-language",
            help="Language spoken in the training recordings, such as zh or en.",
        ),
    ] = "zh",
    description: Annotated[
        str, typer.Option("--description")
    ] = "Consented professional voice clone for video localization",
    owner_name: Annotated[str, typer.Option("--owner-name")] = "Consented Voice Owner",
    owner_id: Annotated[str, typer.Option("--owner-id")] = "target-voice-owner",
    accent_label: Annotated[
        str | None,
        typer.Option(
            "--accent-label",
            help="Descriptive label only; this does not transform the trained accent.",
        ),
    ] = None,
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
    confirm_consent: Annotated[
        bool,
        typer.Option(
            "--confirm-consent",
            help="Confirm the named owner authorized professional cloning and localization.",
        ),
    ] = False,
) -> None:
    if not confirm_consent:
        raise typer.BadParameter(
            "The voice owner must authorize this clone. Re-run with --confirm-consent after permission is documented."
        )
    path = _state_path(profile, state_dir)
    if path.exists():
        raise typer.BadParameter(
            f"PVC state already exists at {path}. Continue that workflow instead of creating a paid duplicate."
        )

    client, _ = _client()
    labels: dict[str, str] = {"language": sample_language}
    if accent_label:
        labels["accent"] = accent_label
    voice = client.voices.pvc.create(
        name=name,
        language=sample_language,
        description=description,
        labels=labels,
    )
    state = PvcState(
        profile_name=profile,
        voice_id=voice.voice_id,
        name=name,
        sample_language=sample_language,
        description=description,
        owner_name=owner_name,
        owner_id=owner_id,
        consent_confirmed_at=_now(),
    )
    _save_state(state, path)
    typer.echo(f"Created PVC voice {state.voice_id} and saved resumable state to {path}.")


@app.command("upload")
def upload_samples(
    sample: Annotated[
        list[Path],
        typer.Option(
            "--sample",
            "-s",
            exists=True,
            file_okay=True,
            dir_okay=False,
            help="Clean, consented training recording. Repeat for multiple files.",
        ),
    ],
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
    remove_background_noise: Annotated[
        bool,
        typer.Option("--remove-background-noise/--keep-background-noise"),
    ] = False,
) -> None:
    if not sample:
        raise typer.BadParameter("At least one --sample file is required.")
    state, path = _load_state(profile, state_dir)
    known_paths = {
        str(Path(item.source_path).resolve())
        for item in state.samples
        if item.source_path is not None
    }
    new_paths = [item.resolve() for item in sample if str(item.resolve()) not in known_paths]
    if not new_paths:
        typer.echo(
            "All requested files are already present in the PVC state; nothing was uploaded."
        )
        return

    buffers: list[BytesIO] = []
    for source in new_paths:
        buffer = BytesIO(source.read_bytes())
        buffer.name = source.name
        buffers.append(buffer)
    client, _ = _client()
    uploaded = client.voices.pvc.samples.create(
        voice_id=state.voice_id,
        files=buffers,
        remove_background_noise=remove_background_noise,
    )
    for index, item in enumerate(uploaded):
        if not item.sample_id:
            continue
        source = new_paths[index] if index < len(new_paths) else None
        state.samples.append(
            PvcSampleState(
                sample_id=item.sample_id,
                file_name=item.file_name or (source.name if source else None),
                source_path=str(source) if source else None,
                duration_secs=float(item.duration_secs or 0),
            )
        )
    _save_state(state, path)
    total_seconds = sum(item.duration_secs for item in state.samples)
    typer.echo(
        f"Uploaded {len(uploaded)} sample(s). Total training audio: {total_seconds / 60:.1f} minutes."
    )
    if total_seconds < RECOMMENDED_SAMPLE_SECONDS:
        typer.echo(
            "Quality warning: about 30 minutes of clean, consistent, single-speaker audio is recommended."
        )


@app.command("separate")
def separate_speakers(
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    sample_id: Annotated[
        list[str], typer.Option("--sample-id", help="Limit work to selected sample IDs.")
    ] = [],
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
    poll_seconds: Annotated[float, typer.Option("--poll-seconds", min=1)] = 5,
    timeout_seconds: Annotated[float, typer.Option("--timeout-seconds", min=1)] = 1800,
) -> None:
    state, path = _load_state(profile, state_dir)
    targets = [_sample_by_id(state, item) for item in sample_id] if sample_id else state.samples
    if not targets:
        raise typer.BadParameter("No samples are uploaded yet.")
    client, settings = _client()
    pending: dict[str, PvcSampleState] = {}
    for sample_state in targets:
        response = _get_separation(client, settings, state.voice_id, sample_state.sample_id)
        status = _update_separation(sample_state, response)
        if status == "not_started":
            client.voices.pvc.samples.speakers.separate(state.voice_id, sample_state.sample_id)
            status = "pending"
            sample_state.separation_status = status
        if status == "pending":
            pending[sample_state.sample_id] = sample_state
        typer.echo(f"Sample {sample_state.sample_id}: {status}")
    _save_state(state, path)

    deadline = time.monotonic() + timeout_seconds
    while pending and time.monotonic() < deadline:
        time.sleep(poll_seconds)
        for current_id, sample_state in list(pending.items()):
            response = _get_separation(client, settings, state.voice_id, current_id)
            status = _update_separation(sample_state, response)
            typer.echo(f"Sample {current_id}: {status}")
            if status in {"completed", "failed"}:
                pending.pop(current_id)
        _save_state(state, path)
    if pending:
        names = ", ".join(pending)
        typer.echo(
            f"Speaker separation is still pending for: {names}. Re-run this command later.",
            err=True,
        )
        raise typer.Exit(code=2)
    if any(item.separation_status == "failed" for item in targets):
        raise typer.Exit(code=1)


@app.command("export-speakers")
def export_speakers(
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    output_dir: Annotated[Path | None, typer.Option("--out")] = None,
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
) -> None:
    state, path = _load_state(profile, state_dir)
    destination = output_dir or state_dir / path.stem / "speakers"
    destination.mkdir(parents=True, exist_ok=True)
    client, settings = _client()
    exported = 0
    for sample_state in state.samples:
        separation = _get_separation(client, settings, state.voice_id, sample_state.sample_id)
        if _update_separation(sample_state, separation) != "completed":
            typer.echo(f"Skipping {sample_state.sample_id}: separation is not completed.")
            continue
        for speaker_id, duration in sample_state.speakers.items():
            if duration <= 0:
                typer.echo(f"Skipping {speaker_id}: ElevenLabs detected no usable audio.")
                continue
            audio = _get_speaker_audio(
                client,
                settings,
                state.voice_id,
                sample_state.sample_id,
                speaker_id,
            )
            media_type = str(_value(audio, "media_type", "audio/mpeg"))
            extension = ".wav" if "wav" in media_type.lower() else ".mp3"
            output = destination / f"sample_{sample_state.sample_id}_{speaker_id}{extension}"
            output.write_bytes(base64.b64decode(_value(audio, "audio_base_64")))
            exported += 1
            typer.echo(f"{sample_state.sample_id}={speaker_id} ({duration:.1f}s): {output}")
    _save_state(state, path)
    typer.echo(f"Exported {exported} speaker preview(s). Listen before running select.")


@app.command("select")
def select_speakers(
    speaker: Annotated[
        list[str],
        typer.Option(
            "--speaker",
            help="Selection in SAMPLE_ID=SPEAKER_ID form. Repeat to select more than one.",
        ),
    ],
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
) -> None:
    if not speaker:
        raise typer.BadParameter("At least one --speaker SAMPLE_ID=SPEAKER_ID is required.")
    state, path = _load_state(profile, state_dir)
    selections: dict[str, list[str]] = {}
    for value in speaker:
        if "=" not in value:
            raise typer.BadParameter(f"Invalid selection '{value}'; expected SAMPLE_ID=SPEAKER_ID.")
        current_sample, current_speaker = (part.strip() for part in value.split("=", 1))
        if not current_sample or not current_speaker:
            raise typer.BadParameter(f"Invalid selection '{value}'; IDs cannot be empty.")
        selections.setdefault(current_sample, []).append(current_speaker)

    client, _ = _client()
    for current_sample, speaker_ids in selections.items():
        sample_state = _sample_by_id(state, current_sample)
        unknown = sorted(set(speaker_ids) - set(sample_state.speakers))
        if sample_state.speakers and unknown:
            raise typer.BadParameter(
                f"Unknown speaker(s) for sample {current_sample}: {', '.join(unknown)}"
            )
        client.voices.pvc.samples.update(
            state.voice_id,
            current_sample,
            selected_speaker_ids=speaker_ids,
        )
        sample_state.selected_speaker_ids = speaker_ids
        typer.echo(f"Selected {', '.join(speaker_ids)} for sample {current_sample}.")
    _save_state(state, path)


def _decode_captcha(content: bytes) -> bytes:
    if content.startswith((b"\x89PNG", b"\xff\xd8\xff")):
        return content
    candidate: Any
    try:
        candidate = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        candidate = content.decode("utf-8").strip()
    if isinstance(candidate, dict):
        candidate = candidate.get("captcha") or candidate.get("image") or candidate.get("data")
    if not isinstance(candidate, str):
        raise ValueError("ElevenLabs CAPTCHA response did not contain image data.")
    if candidate.startswith("data:"):
        candidate = candidate.split(",", 1)[1]
    return base64.b64decode(candidate)


@app.command("captcha")
def download_captcha(
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    output: Annotated[Path, typer.Option("--out")] = Path("captcha.png"),
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
) -> None:
    state, _ = _load_state(profile, state_dir)
    _, settings = _client()
    response = requests.get(
        f"{settings.elevenlabs_base_url.rstrip('/')}/v1/voices/pvc/{state.voice_id}/captcha",
        headers={"xi-api-key": settings.elevenlabs_api_key or ""},
        timeout=60,
    )
    if not response.ok:
        typer.echo(
            f"ElevenLabs CAPTCHA request failed with HTTP {response.status_code}: {response.text[:1000]}",
            err=True,
        )
        raise typer.Exit(code=1)
    try:
        image = _decode_captcha(response.content)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(image)
    typer.echo(
        f"Saved {output}. The voice owner must read and freshly record every displayed line."
    )


@app.command("verify")
def verify_captcha(
    recording: Annotated[
        Path,
        typer.Option("--recording", exists=True, file_okay=True, dir_okay=False),
    ],
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
    confirm_owner_recording: Annotated[
        bool,
        typer.Option(
            "--confirm-owner-recording",
            help="Confirm this is a fresh CAPTCHA recording made by the authorized voice owner.",
        ),
    ] = False,
) -> None:
    if not confirm_owner_recording:
        raise typer.BadParameter(
            "The authorized owner must make the fresh recording. Re-run with --confirm-owner-recording."
        )
    state, path = _load_state(profile, state_dir)
    client, settings = _client()
    with recording.open("rb") as audio:
        response = client.voices.pvc.verification.captcha.verify(
            state.voice_id,
            recording=audio,
        )
    voice = _get_voice(client, settings, state.voice_id)
    verification = _value(voice, "voice_verification")
    verified = bool(_value(verification, "is_verified", False))
    state.verification_status = "verified" if verified else str(response.status)
    _save_state(state, path)
    typer.echo(f"Verification status: {state.verification_status}")


@app.command("request-manual-verification")
def request_manual_verification(
    evidence: Annotated[
        list[Path],
        typer.Option("--evidence", exists=True, file_okay=True, dir_okay=False),
    ],
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    extra_text: Annotated[str | None, typer.Option("--note")] = None,
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
    confirm_support_instructions: Annotated[
        bool,
        typer.Option(
            "--confirm-support-instructions",
            help="Confirm ElevenLabs Support specified these exact evidence files.",
        ),
    ] = False,
) -> None:
    if not confirm_support_instructions:
        raise typer.BadParameter(
            "Contact ElevenLabs Support first, then re-run with --confirm-support-instructions."
        )
    if not evidence:
        raise typer.BadParameter("At least one --evidence file is required.")
    state, path = _load_state(profile, state_dir)
    buffers: list[BytesIO] = []
    for source in evidence:
        buffer = BytesIO(source.read_bytes())
        buffer.name = source.name
        buffers.append(buffer)
    client, _ = _client()
    response = client.voices.pvc.verification.request(
        state.voice_id,
        files=buffers,
        extra_text=extra_text,
    )
    state.verification_status = str(getattr(response, "status", "manual_requested"))
    _save_state(state, path)
    typer.echo(f"Manual verification status: {state.verification_status}")


def _refresh_training_state(
    client: ElevenLabs,
    settings: Settings,
    state: PvcState,
    path: Path,
) -> tuple[str, float | None]:
    voice = _get_voice(client, settings, state.voice_id)
    current = _fine_tuning_state(voice, state.model_id)
    progress = _fine_tuning_progress(voice, state.model_id)
    state.training_state = current
    verification = _value(voice, "voice_verification")
    if verification is not None:
        state.verification_status = (
            "verified" if _value(verification, "is_verified", False) else "not_verified"
        )
    _save_state(state, path)
    return current, progress


@app.command("train")
def train_voice(
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    model_id: Annotated[str, typer.Option("--model-id")] = DEFAULT_MODEL,
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
    wait: Annotated[bool, typer.Option("--wait/--no-wait")] = False,
    poll_seconds: Annotated[float, typer.Option("--poll-seconds", min=1)] = 10,
    timeout_seconds: Annotated[float, typer.Option("--timeout-seconds", min=1)] = 7200,
) -> None:
    state, path = _load_state(profile, state_dir)
    client, settings = _client()
    voice = _get_voice(client, settings, state.voice_id)
    verification = _value(voice, "voice_verification")
    if not bool(_value(verification, "is_verified", False)):
        raise typer.BadParameter("ElevenLabs has not verified this voice owner yet.")
    if not state.samples:
        raise typer.BadParameter("No training samples are uploaded.")
    state.model_id = model_id
    current = _fine_tuning_state(voice, model_id)
    if current in {"queued", "fine_tuning", "fine_tuned", "delayed"}:
        state.training_state = current
        _save_state(state, path)
        typer.echo(f"Training was not restarted because {model_id} is already '{current}'.")
        return
    unselected_multi_speaker = [
        item.sample_id
        for item in state.samples
        if len(item.speakers) > 1 and not item.selected_speaker_ids
    ]
    if unselected_multi_speaker:
        raise typer.BadParameter(
            "Select the authorized owner in every multi-speaker sample before training: "
            + ", ".join(unselected_multi_speaker)
        )
    response = client.voices.pvc.train(state.voice_id, model_id=model_id)
    state.training_state = str(response.status)
    _save_state(state, path)
    typer.echo(f"Training request status: {state.training_state}")
    if not wait:
        typer.echo("Training continues at ElevenLabs. Run the status command to check it.")
        return

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        current, progress = _refresh_training_state(client, settings, state, path)
        progress_text = f" ({progress:.1%})" if progress is not None else ""
        typer.echo(f"Training: {current}{progress_text}")
        if current == "fine_tuned":
            return
        if current == "failed":
            raise typer.Exit(code=1)
        time.sleep(poll_seconds)
    typer.echo("Training is still running. Re-run the status command later.", err=True)
    raise typer.Exit(code=2)


@app.command("status")
def show_status(
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
) -> None:
    state, path = _load_state(profile, state_dir)
    client, settings = _client()
    current, progress = _refresh_training_state(client, settings, state, path)
    total_seconds = sum(item.duration_secs for item in state.samples)
    typer.echo(f"Profile: {state.profile_name}")
    typer.echo(f"Voice id: {state.voice_id}")
    typer.echo(f"Samples: {len(state.samples)} ({total_seconds / 60:.1f} minutes)")
    typer.echo(f"Verification: {state.verification_status or 'unknown'}")
    typer.echo(f"Training model: {state.model_id}")
    typer.echo(f"Training state: {current}")
    if progress is not None:
        typer.echo(f"Training progress: {progress:.1%}")
    for item in state.samples:
        selected = ",".join(item.selected_speaker_ids) or "none"
        typer.echo(
            f"  {item.sample_id}: {item.duration_secs:.1f}s, separation={item.separation_status}, selected={selected}"
        )


@app.command("activate")
def activate_voice(
    profile: Annotated[str, typer.Option("--profile")] = "target_voice",
    profiles_path: Annotated[Path, typer.Option("--profiles")] = Path("profiles.yaml"),
    state_dir: Annotated[Path, typer.Option("--state-dir")] = Path(".voice-clones"),
) -> None:
    state, path = _load_state(profile, state_dir)
    client, settings = _client()
    current, _ = _refresh_training_state(client, settings, state, path)
    if current != "fine_tuned":
        raise typer.BadParameter(
            f"Voice is not ready for activation; {state.model_id} state is '{current}'."
        )
    sample_paths = [
        Path(item.source_path) for item in state.samples if item.source_path is not None
    ]
    if not sample_paths:
        raise typer.BadParameter("PVC state has no local sample provenance paths.")
    _update_profiles(
        profiles_path=profiles_path,
        profile=profile,
        voice_id=state.voice_id,
        sample_paths=sample_paths,
        owner_name=state.owner_name,
        owner_id=state.owner_id,
        clone_type="professional",
        model_id=state.model_id,
        state_path=path,
    )
    typer.echo(f"Activated professional voice '{profile}' in {profiles_path}.")
    typer.echo("Future localization runs will use this PVC voice for English narration.")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
