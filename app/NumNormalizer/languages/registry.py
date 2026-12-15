from __future__ import annotations

import importlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_MANIFEST_PATH = Path(__file__).with_name("manifest.json")


@lru_cache(maxsize=1)
def _manifest() -> dict[str, dict[str, Any]]:
    with _MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {str(code).lower(): entry for code, entry in data.items()}


def supported_language_codes() -> tuple[str, ...]:
    return tuple(_manifest())


@lru_cache(maxsize=32)
def get_language(code: str):
    normalized = str(code or "").lower().replace("_", "-").split("-")[0]
    entry = _manifest().get(normalized)
    if not entry:
        return None
    module = importlib.import_module(entry["module"])
    adapter_type = getattr(module, entry["class"])
    return adapter_type()


def supported_languages() -> list[tuple[str, str]]:
    return [(entry["name"], code) for code, entry in _manifest().items()]


def language_capabilities(code: str) -> frozenset[str]:
    normalized = str(code or "").lower().replace("_", "-").split("-")[0]
    entry = _manifest().get(normalized)
    return frozenset(entry.get("capabilities", ())) if entry else frozenset()
