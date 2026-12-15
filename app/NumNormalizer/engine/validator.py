from __future__ import annotations

from dataclasses import dataclass
import re

from .models import GrammaticalRequest, NumericSpan


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    reason: str = ""
    morphology_checked: bool = False

    @property
    def status(self) -> str:
        if not self.accepted:
            return "rejected"
        return "confirmed" if self.morphology_checked else "uncertain"


class OutputValidator:
    def validate(
        self,
        span: NumericSpan,
        replacement: str,
        request: GrammaticalRequest,
        adapter=None,
    ) -> ValidationResult:
        if not isinstance(replacement, str) or not replacement.strip():
            return ValidationResult(False, "empty_replacement")
        if "\n" in replacement or "\r" in replacement:
            return ValidationResult(False, "line_break_in_replacement")
        if any(ord(char) < 32 and char not in "\t" for char in replacement):
            return ValidationResult(False, "control_character")
        if any(char.isdigit() for char in replacement):
            return ValidationResult(False, "digits_left_in_replacement")
        if not re.search(r"[^\W\d_]", replacement, re.UNICODE):
            return ValidationResult(False, "no_spoken_word")
        if len(replacement) > max(512, len(span.raw) * 32):
            return ValidationResult(False, "replacement_too_long")

        verifier = getattr(adapter, "validate_generated", None)
        if span.kind in {"number", "ordinal"} and callable(verifier):
            try:
                result = verifier(replacement, request, span)
            except Exception as exc:
                return ValidationResult(False, f"morphology_validator_error:{type(exc).__name__}")
            if result is False:
                return ValidationResult(False, "morphology_validation_failed", True)
            if result is True:
                return ValidationResult(True, "", True)
        return ValidationResult(True)
