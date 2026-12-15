from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any

from NumNormalizer.engine.models import GrammaticalRequest, NumericSpan


class LanguageAdapter(ABC):
    code: str
    name: str
    capabilities = frozenset({"numbers", "decimals", "dates", "years", "times", "currencies", "percentages", "measurements", "alphanumeric_codes"})

    @abstractmethod
    def render_number(self, value: int, request: GrammaticalRequest) -> str:
        raise NotImplementedError

    @abstractmethod
    def convert_span(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        raise NotImplementedError

    def convert_code(self, value: str) -> str:
        return value

    def validate_generated(
        self,
        replacement: str,
        request: GrammaticalRequest,
        span: NumericSpan | None = None,
    ) -> bool | None:
        return None

    @staticmethod
    def clean_words(value: str) -> str:
        return " ".join(str(value).split())

    @staticmethod
    def as_int(value: Decimal | None) -> int | None:
        if value is None or value != value.to_integral_value():
            return None
        return int(value)
