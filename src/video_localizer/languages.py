from __future__ import annotations

import re


_LANGUAGE_NAMES = {
    "af": "Afrikaans",
    "ar": "Arabic",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "ca": "Catalan",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "fr": "French",
    "gu": "Gujarati",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "kn": "Kannada",
    "ko": "Korean",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pa": "Punjabi",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sr": "Serbian",
    "sv": "Swedish",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh": "Chinese",
}
_NAME_TO_CODE = {name.casefold(): code for code, name in _LANGUAGE_NAMES.items()}
_NAME_TO_CODE.update(
    {
        "mandarin": "zh",
        "mandarin chinese": "zh",
        "brazilian portuguese": "pt-br",
        "american english": "en",
        "british english": "en-gb",
    }
)
_LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})*$")


def normalize_target_language(value: str) -> str:
    """Return a normalized ISO-style language code from a code or common name."""
    cleaned = value.strip().replace("_", "-").casefold()
    cleaned = _NAME_TO_CODE.get(cleaned, cleaned)
    if not _LANGUAGE_CODE.fullmatch(cleaned):
        raise ValueError(
            "target language must be an ISO language code such as en, es, de, fr, "
            "ja, or a common language name such as Spanish"
        )
    return cleaned


def base_language(value: str) -> str:
    return normalize_target_language(value).split("-", 1)[0]


def language_name(value: str) -> str:
    code = normalize_target_language(value)
    base = code.split("-", 1)[0]
    name = _LANGUAGE_NAMES.get(base, f"language '{code}'")
    if code == "en-us":
        return "American English"
    if code == "en-gb":
        return "British English"
    if code == "pt-br":
        return "Brazilian Portuguese"
    return name


def is_english(value: str) -> bool:
    return base_language(value) == "en"


def safe_language_suffix(value: str) -> str:
    return normalize_target_language(value).replace("-", "_")
