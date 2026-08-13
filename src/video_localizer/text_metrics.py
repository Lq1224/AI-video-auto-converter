from __future__ import annotations

import math
import re


def speech_unit_count(text: str) -> int:
    """Estimate spoken-word units across space-delimited and compact scripts."""
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text, flags=re.UNICODE)
    count = 0
    for word in words:
        compact_characters = sum(
            "\u3040" <= character <= "\u30ff"
            or "\u3400" <= character <= "\u9fff"
            for character in word
        )
        if compact_characters:
            count += math.ceil(compact_characters / 2)
            continue
        thai_characters = sum("\u0e00" <= character <= "\u0e7f" for character in word)
        if thai_characters:
            count += math.ceil(thai_characters / 3)
            continue
        count += 1
    return count
