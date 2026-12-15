from __future__ import annotations

import logging
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from NumNormalizer.engine.composite import KINDS, render_composite
from NumNormalizer.engine.config import Thresholds
from NumNormalizer.engine.decision_engine import DecisionEngine
from NumNormalizer.engine.models import GrammaticalRequest
from NumNormalizer.engine.scanner import NumberScanner
from NumNormalizer.engine.validator import OutputValidator
from NumNormalizer.languages.fractions import render_fraction
from NumNormalizer.languages.registry import get_language, supported_languages
from NumNormalizer.nlp.stanza_backend import StanzaBackend


_LOGGER = logging.getLogger("NumNormalizer.converter")

_DEFAULT_OPTIONS = {
    "numbers": True,
    "decimals": True,
    "dates": True,
    "years": True,
    "times": True,
    "currencies": True,
    "percentages": True,
    "measurements": True,
    "alphanumeric_codes": False,
    "strict_validation": False,
}


class NumberNormalizer:
    def __init__(self, root_dir: str | Path | None = None, use_nlp: bool = True) -> None:
        module_path = Path(__file__).resolve()
        self.root_dir = Path(root_dir).resolve() if root_dir else module_path.parents[3]
        self.model_dir = self.root_dir / "models" / "number_normalizer" / "stanza_resources"
        self.uralic_home = self.root_dir / "models" / "number_normalizer" / "uralic_home"
        self.derbi_home = self.root_dir / "repo" / "number_normalizer" / "DERBI"
        os.environ.setdefault("NUMBER_NORMALIZER_URALIC_HOME", str(self.uralic_home))
        os.environ.setdefault("NUMBER_NORMALIZER_DERBI_HOME", str(self.derbi_home))
        self.scanner = NumberScanner()
        self.decision_engine = DecisionEngine()
        self.validator = OutputValidator()
        self.thresholds = Thresholds.from_env()
        self.nlp = StanzaBackend(self.model_dir, enabled=use_nlp)
        self.last_issues: list[dict[str, str]] = []


    def normalize(self, text: str, language: str, options: dict[str, Any] | None = None) -> str:
        if not isinstance(text, str) or not text:
            return text
        code = str(language or "").lower().replace("_", "-").split("-")[0]
        adapter = get_language(code)
        if adapter is None:
            return text

        settings = dict(_DEFAULT_OPTIONS)
        if options is not None:
            settings.update({key: bool(value) for key, value in options.items() if key in settings})
        order = str((options or {}).get("date_order") or "").upper()
        settings["date_order"] = order if order in {"DMY", "MDY"} else None

        scan_settings = dict(settings)
        if code == "pl" and settings.get("years", False):
            scan_settings["numbers"] = True

        self.last_issues = []
        try:
            spans = self.scanner.scan(text, code, scan_settings)
        except Exception as exc:
            self.last_issues.append({"language": code, "span": text[:80], "error": f"{type(exc).__name__}: {exc}", "severity": "error"})
            _LOGGER.exception("Number scanning failed in %s", code)
            return text
        if not spans:
            return text

        if code == "pl":
            protected_ranges = [
                match.span()
                for match in re.finditer(r"(?<![\w])0\d{2,}/\d{1,4}(?![\w])", text)
            ]
            filtered_spans = []
            number_controlled_kinds = {
                "number", "ordinal", "phone", "fraction", "scientific",
                "ratio", "range", "house_number",
            }

            for span in spans:
                if any(
                    not (span.end <= left or span.start >= right)
                    for left, right in protected_ranges
                ):
                    continue

                if (
                    span.kind == "number"
                    and span.value is not None
                    and span.value == span.value.to_integral_value()
                ):
                    year_value = int(span.value)
                    before = text[max(0, span.start - 80):span.start]
                    after = text[span.end:min(len(text), span.end + 40)]

                    year_before = re.search(
                        r"\b(?:rok|roku|rokiem|r\.)\s*$",
                        before,
                        re.IGNORECASE,
                    )
                    year_after = re.match(
                        r"^\s*(?:rok(?:u|iem)?\b|r\.(?!\w))",
                        after,
                        re.IGNORECASE,
                    )

                    if 1 <= year_value <= 9999 and (year_before or year_after):
                        if not settings.get("years", False):
                            continue

                        previous = re.findall(
                            r"[^\W\d_]+",
                            before.lower(),
                            re.UNICODE,
                        )[-6:]
                        next_word = (
                            after.strip().split()[0].strip(".,;:!?").lower()
                            if after.strip() else ""
                        )

                        metadata = {
                            **span.metadata,
                            "previous": previous,
                            "next": next_word,
                        }

                        if year_after and year_after.group(0).strip().lower().startswith("r."):
                            metadata["abbreviation"] = True
                            metadata["next"] = "roku"
                            suffix_end = span.end + year_after.end()
                            tail = text[suffix_end:]

                            if re.match(
                                r"\s*$|[ \t]*[\r\n]|\s+[A-ZĄĆĘŁŃÓŚŹŻÄÖÜ]",
                                tail,
                            ):
                                metadata["sentence_end"] = True

                            span = replace(
                                span,
                                end=suffix_end,
                                raw=text[span.start:suffix_end],
                                metadata=metadata,
                                kind="year",
                            )
                        else:
                            span = replace(
                                span,
                                kind="year",
                                metadata=metadata,
                            )

                if not settings.get("numbers", False) and span.kind in number_controlled_kinds:
                    if span.kind != "range" or not span.metadata.get("years", False):
                        continue

                filtered_spans.append(span)

            spans = filtered_spans
            if not spans:
                return text

        tokens = self.nlp.analyze(text, code)
        replacements: list[tuple[int, int, str]] = []

        for span in spans:
            try:
                if span.kind == "ambiguous_date":
                    self.last_issues.append({
                        "language": code,
                        "span": span.raw,
                        "error": "ambiguous_date_order",
                        "severity": "warning",
                    })
                    continue

                decide = getattr(adapter, "decide", None) or self.decision_engine.decide
                request = decide(
                    text,
                    span,
                    code,
                    tokens=tokens,
                    morphology=getattr(adapter, "morphology", None),
                )

                if span.kind not in {"number", "ordinal"}:
                    request = replace(
                        request,
                        confidence=max(request.confidence, 0.9),
                    )

                list_item = bool(re.match(
                    r"\s*(?:[,;:.!?)]|$|(?:i|oraz|lub|albo)\b)",
                    text[span.end:span.end + 12],
                ))

                if list_item and span.kind == "number" and request.features.get("governor"):
                    request = replace(
                        request,
                        grammatical_case="nom",
                        gender="m3",
                        grammatical_number=None,
                        features={
                            **request.features,
                            "virile": False,
                            "gender_inferred": True,
                        },
                    )

                if (
                    code == "pl"
                    and span.kind in {"number", "ordinal"}
                    and span.value is not None
                    and request.features.get("governor")
                    and not list_item
                    and not request.features.get("gender_inferred")
                    and self._gender_matters(int(span.value), request)
                ):
                    self.last_issues.append({
                        "language": code,
                        "span": span.raw,
                        "error": "ambiguous_noun_gender_preserved",
                        "severity": "warning",
                    })
                    continue

                if (
                    code == "pl"
                    and span.kind == "number"
                    and span.value == 1
                    and not list_item
                    and str(request.grammatical_number or "").lower().startswith("p")
                ):
                    self.last_issues.append({
                        "language": code,
                        "span": span.raw,
                        "error": "ambiguous_noun_gender_preserved",
                        "severity": "warning",
                    })
                    continue

                if request.confidence < self.thresholds.auto:
                    issue = {
                        "language": code,
                        "span": span.raw,
                        "error": f"low_confidence:{request.confidence:.2f}:{request.source}",
                        "severity": "warning",
                    }
                    if request.confidence >= self.thresholds.review:
                        issue["suggestion"] = self._render(adapter, span, request, text) or span.raw
                    self.last_issues.append(issue)
                    continue

                replacement = self._render(adapter, span, request, text)
                if not replacement or replacement == span.raw:
                    continue

                validation = self.validator.validate(span, replacement, request, adapter)

                if validation.status == "uncertain":
                    self.last_issues.append({
                        "language": code,
                        "span": span.raw,
                        "error": "uncertain",
                        "severity": "info",
                    })
                    if settings["strict_validation"]:
                        continue

                if validation.accepted:
                    replacements.append((span.start, span.end, replacement))
                else:
                    self.last_issues.append({
                        "language": code,
                        "span": span.raw,
                        "error": f"validation_rejected:{validation.reason}",
                        "severity": "error",
                    })

            except Exception as exc:
                issue = {
                    "language": code,
                    "span": span.raw,
                    "error": f"{type(exc).__name__}: {exc}",
                    "severity": "error",
                }
                self.last_issues.append(issue)
                _LOGGER.exception(
                    "Number normalization failed for %r in %s",
                    span.raw,
                    code,
                )
                continue

        for start, end, replacement in reversed(replacements):
            text = text[:start] + replacement + text[end:]

        return text

    @staticmethod
    def _gender_matters(value: int, request: GrammaticalRequest) -> bool:
        if request.number_type == "ordinal":
            return True
        amount = abs(value)
        if amount not in {1, 2, 3, 4}:
            return False
        case = request.grammatical_case
        if amount == 1:
            return True
        if case in {"nom", "acc"}:
            return True
        return amount == 2 and case == "ins"

    def _render_phone(self, adapter, raw: str) -> str:
        groups = re.findall(r"\d+", raw)
        if len(groups) == 1 and len(groups[0]) == 9:
            groups = [groups[0][index:index + 3] for index in range(0, 9, 3)]
        plain = GrammaticalRequest(adapter.code)
        spoken = ", ".join(" ".join(adapter.render_number(int(digit), plain) for digit in group) for group in groups)
        return f"plus {spoken}" if raw.startswith("+") else spoken

    def _render(self, adapter, span, request, text: str) -> str | None:
        if span.kind == "phone":
            return self._render_phone(adapter, span.raw)
        if span.kind == "fraction":
            custom = getattr(adapter, "render_fraction", None)
            if custom:
                return custom(span.metadata, request.grammatical_case)
            return render_fraction(adapter.code, span.metadata, request.grammatical_case)
        if span.kind in KINDS:
            return render_composite(adapter, span, request, text[:span.start], text[span.end:span.end + 100])
        if span.value is not None and span.value < 0 and span.kind != "decimal":
            words = adapter.convert_span(replace(span, value=-span.value), request)
            return f"minus {words}" if words != span.raw else span.raw
        return adapter.convert_span(span, request)

    def review(self, text: str, language: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self.normalize(text, language, options)
        return {"text": result, "issues": list(self.last_issues)}

    def normalize_many(self, texts: list[str], language: str, options: dict[str, Any] | None = None) -> list[str]:
        if not texts:
            return []
        return [self.normalize(text, language, options) for text in texts]

    def diagnostics(self) -> dict[str, Any]:
        language_status = {}
        for name, code in supported_languages():
            adapter = get_language(code)
            status = {"name": name, "capabilities": sorted(getattr(adapter, "capabilities", ())) }
            diagnostic = getattr(adapter, "diagnostics", None)
            if callable(diagnostic):
                try:
                    status["morphology"] = diagnostic()
                except Exception as exc:
                    status["morphology_error"] = str(exc)
            language_status[code] = status
        return {
            "root_dir": str(self.root_dir),
            "model_dir": str(self.model_dir),
            "stanza_model_dir_exists": self.model_dir.exists(),
            "stanza_enabled": self.nlp.enabled,
            "stanza": self.nlp.diagnostics(),
            "stanza_models": {
                code: self.nlp.model_status(code)
                for _, code in supported_languages()
            },
            "languages": language_status,
            "last_issues": self.last_issues[-20:],
        }
