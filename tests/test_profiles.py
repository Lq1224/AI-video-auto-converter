from __future__ import annotations

from pathlib import Path

import pytest

from video_localizer.errors import ConfigurationError, ConsentError
from video_localizer.profiles import load_profiles, require_profile


def test_load_profiles_and_require_profile(profiles_file: Path) -> None:
    catalog = load_profiles(profiles_file)

    voice = require_profile(catalog.voice_profiles, "target_voice", "voice")

    assert voice.provider == "elevenlabs"
    assert voice.consent.owner_id == "person-001"


def test_missing_profile_lists_available(profiles_file: Path) -> None:
    catalog = load_profiles(profiles_file)

    with pytest.raises(ConfigurationError, match="Available voice profiles: target_voice"):
        require_profile(catalog.voice_profiles, "missing", "voice")


def test_consent_rejects_unsupported_usage(profiles_file: Path) -> None:
    catalog = load_profiles(profiles_file)
    voice = catalog.voice_profiles["target_voice"]

    with pytest.raises(ConsentError, match="does not allow usage"):
        voice.consent.assert_allows(
            language="en",
            usages={"localization", "commercial_ad"},
            profile_name="voice",
        )
