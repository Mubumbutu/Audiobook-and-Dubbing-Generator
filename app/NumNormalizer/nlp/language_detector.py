from __future__ import annotations

import re
from typing import Any

from NumNormalizer.languages.registry import supported_language_codes

SUPPORTED_CODES = set(supported_language_codes())
LANGUAGE_ALIASES = {
    "polish": "pl", "polski": "pl", "english": "en", "angielski": "en",
    "german": "de", "deutsch": "de", "niemiecki": "de",
}


def _normalize_code(value: str) -> str | None:
    raw = value.strip().lower().replace("_", "-")
    code = LANGUAGE_ALIASES.get(raw, raw.split("-")[0])
    return code if code in SUPPORTED_CODES else None


def _find_language_setting(settings: Any) -> str | None:
    if isinstance(settings, str):
        return _normalize_code(settings)
    if isinstance(settings, dict):
        for key in ("language", "lang", "language_code", "target_language", "tts_language"):
            value = settings.get(key)
            if isinstance(value, str):
                result = _normalize_code(value)
                if result:
                    return result
        for value in settings.values():
            result = _find_language_setting(value)
            if result:
                return result
    elif isinstance(settings, (list, tuple)):
        for value in settings:
            result = _find_language_setting(value)
            if result:
                return result
    return None


def detect_language(text: str, settings: Any = None) -> str:
    configured = _find_language_setting(settings)
    if configured:
        return configured

    sample = re.sub(r"\d+", " ", str(text or "")).strip()
    if len(re.sub(r"\W", "", sample, flags=re.UNICODE)) < 25:
        return "unknown"

    try:
        from langdetect import DetectorFactory, detect_langs

        DetectorFactory.seed = 0
        candidates = detect_langs(sample)
        if candidates and candidates[0].prob >= 0.70 and candidates[0].lang in SUPPORTED_CODES:
            return candidates[0].lang
    except Exception:
        pass

    lowered = f" {sample.lower()} "
    signals = {
        "pl": (" i ", " oraz ", " jest ", " się ", " nie ", " powyżej ", " poziom ", " osoby "),
        "de": (" und ", " ist ", " nicht ", " der ", " die ", " das ", " mit ", " über "),
        "en": (" the ", " and ", " is ", " are ", " with ", " above ", " level ", " people "),
    }
    scores = {code: sum(lowered.count(item) for item in markers) for code, markers in signals.items() if code in SUPPORTED_CODES}
    if not scores:
        return "unknown"
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "unknown"
