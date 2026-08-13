from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from video_localizer.errors import ConfigurationError
from video_localizer.models import Profile, ProfileCatalog


def load_profiles(path: Path) -> ProfileCatalog:
    if not path.exists():
        raise ConfigurationError(f"Profiles file not found: {path}")

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return ProfileCatalog.model_validate(data)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in profiles file: {exc}") from exc
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid profiles file: {exc}") from exc


def require_profile(profiles: dict[str, Profile], name: str, kind: str) -> Profile:
    if not name:
        raise ConfigurationError(f"No {kind} profile selected.")
    try:
        return profiles[name]
    except KeyError as exc:
        available = ", ".join(sorted(profiles)) or "none"
        raise ConfigurationError(
            f"Unknown {kind} profile '{name}'. Available {kind} profiles: {available}."
        ) from exc
