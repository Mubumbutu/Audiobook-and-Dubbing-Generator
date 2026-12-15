from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from NumNormalizer.engine.converter import NumberNormalizer
from NumNormalizer.languages.registry import language_capabilities, supported_languages
from NumNormalizer.nlp.language_detector import detect_language


@lru_cache(maxsize=1)
def get_normalizer() -> NumberNormalizer:
    return NumberNormalizer(Path(__file__).resolve().parents[2])


def convert_numbers_in_text(text: str, language: str, options: dict[str, Any] | None = None) -> str:
    return get_normalizer().normalize(text, language, options)


def _convert_numbers_in_text(text: str, language: str, options: dict[str, Any] | None = None) -> str:
    return convert_numbers_in_text(text, language, options)


def normalize_text(text: str, language: str, options: dict[str, Any] | None = None) -> str:
    return convert_numbers_in_text(text, language, options)


__all__ = [
    "convert_numbers_in_text",
    "_convert_numbers_in_text",
    "normalize_text",
    "detect_language",
    "supported_languages",
    "language_capabilities",
    "get_normalizer",
]
