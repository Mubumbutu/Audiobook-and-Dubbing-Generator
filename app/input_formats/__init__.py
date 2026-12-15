"""Input format interfaces, registry and automatic format discovery.

Place concrete format implementations in this package as ``*_format.py``.
Each module should register its format with :func:`register_format`.
"""
from __future__ import annotations

import importlib
import logging
import pkgutil
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


# Shared helpers used by every ``*_format`` module.  They must be bound here
# BEFORE _load_builtin_formats() runs at the bottom of this file.
from ._text_utils import (  # noqa: E402
    _WHITESPACE_RE,
    _NOISE_RE,
    _FOOTNOTE_RE,
    _URL_RE,
    _SENTENCE_SPLIT_RE,
    _SENTENCE_END_RE,
    _PRONOUN_I_RE,
    _local_tag,
    _clean_text,
    _split_sentences,
    _is_continuation_start,
    _merge_continuations,
)

@dataclass
class Segment:
    index: int
    start_ms: int
    end_ms: int
    text: str
    speaker: Optional[str] = None


class InputFormat(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def extensions(self) -> List[str]: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @abstractmethod
    def load(self, path: str, merge_continuations: bool = True) -> List[Segment]: ...

    @abstractmethod
    def save(self, segments: List[Segment], path: str) -> None: ...


_FORMATS: dict[str, InputFormat] = {}
_FORMATS_LOCK = threading.RLock()
_FORMAT_MODULES_LOADED = False


def register_format(fmt: InputFormat) -> None:
    """Register a format instance for all of its supported extensions."""
    if not isinstance(fmt, InputFormat):
        raise TypeError("register_format() expects an InputFormat instance")

    extensions = list(fmt.extensions)
    if not extensions:
        raise ValueError(f"Input format {type(fmt).__name__} declares no extensions")

    with _FORMATS_LOCK:
        for ext in extensions:
            if not isinstance(ext, str) or not ext.startswith("."):
                raise ValueError(
                    f"Invalid extension {ext!r} in input format {type(fmt).__name__}; "
                    "extensions must start with a dot (for example '.srt')."
                )
            previous = _FORMATS.get(ext)
            if previous is not None and type(previous) is not type(fmt):
                logger.warning(
                    "Input extension %s was registered by %s; replacing it with %s.",
                    ext,
                    type(previous).__name__,
                    type(fmt).__name__,
                )
            _FORMATS[ext] = fmt


def _load_builtin_formats() -> None:
    """Import every ``*_format.py`` module in this package exactly once.

    This makes adding a new format simple: put ``my_format.py`` in this
    directory and call ``register_format(MyFormat())`` at module level.
    """
    global _FORMAT_MODULES_LOADED

    with _FORMATS_LOCK:
        if _FORMAT_MODULES_LOADED:
            return

        module_names = sorted(
            module.name
            for module in pkgutil.iter_modules(__path__)
            if module.name.endswith("_format") and not module.name.startswith("_")
        )

        for module_name in module_names:
            qualified_name = f"{__name__}.{module_name}"
            try:
                importlib.import_module(qualified_name)
            except Exception:
                logger.exception("Could not load input format module %s", qualified_name)

        _FORMAT_MODULES_LOADED = True


def get_format(ext: str) -> InputFormat:
    _load_builtin_formats()
    normalized = str(ext or "").strip().lower()
    with _FORMATS_LOCK:
        fmt = _FORMATS.get(normalized)
    if fmt is None:
        raise ValueError(f"Unsupported format: {ext}")
    return fmt


def all_formats() -> List[InputFormat]:
    _load_builtin_formats()
    with _FORMATS_LOCK:
        # One format can register more than one extension.
        return list({id(value): value for value in _FORMATS.values()}.values())


def supported_extensions() -> List[str]:
    _load_builtin_formats()
    with _FORMATS_LOCK:
        return list(_FORMATS.keys())


# Preserve the old behaviour: importing ``input_formats`` makes the built-in
# formats available immediately, while new modules are discovered automatically.
_load_builtin_formats()


__all__ = [
    "Segment",
    "InputFormat",
    "register_format",
    "get_format",
    "all_formats",
    "supported_extensions",
]
