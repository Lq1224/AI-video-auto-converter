from __future__ import annotations

import pytest

from video_localizer.languages import language_name, normalize_target_language


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Spanish", "es"),
        ("DE", "de"),
        ("pt_BR", "pt-br"),
        ("American English", "en"),
    ],
)
def test_normalizes_language_names_and_codes(value: str, expected: str) -> None:
    assert normalize_target_language(value) == expected


def test_displays_language_name() -> None:
    assert language_name("es") == "Spanish"
    assert language_name("pt-br") == "Brazilian Portuguese"


def test_rejects_invalid_language_value() -> None:
    with pytest.raises(ValueError, match="ISO language code"):
        normalize_target_language("not a language!")
