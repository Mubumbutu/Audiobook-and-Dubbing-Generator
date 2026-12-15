from __future__ import annotations

from typing import Protocol, runtime_checkable

from NumNormalizer.engine.models import GrammaticalRequest


@runtime_checkable
class MorphologyBackend(Protocol):
    @property
    def available(self) -> bool:
        ...

    def inflect(self, form: str, request: GrammaticalRequest) -> str | None:
        ...
