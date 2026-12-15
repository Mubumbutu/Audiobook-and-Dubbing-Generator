from __future__ import annotations

import re
from dataclasses import replace

from .models import GrammaticalRequest, NumericSpan

KINDS = frozenset({"range", "ratio", "scientific", "house_number"})
_WORDS = {
    "pl": {"ratio": " do ", "range": "od {0} do {1}", "open_range": "{0} do {1}", "openers": {"od"},
           "scientific": "{0} razy dziesięć do potęgi {1}"},
    "en": {"ratio": " to ", "range": "{0} to {1}", "open_range": "{0} to {1}", "openers": set(),
           "scientific": "{0} times ten to the power of {1}"},
    "de": {"ratio": " zu ", "range": "{0} bis {1}", "open_range": "{0} bis {1}", "openers": set(),
           "scientific": "{0} mal zehn hoch {1}"},
}


def render_composite(adapter, span: NumericSpan, request: GrammaticalRequest, prefix: str, suffix: str = "") -> str | None:
    words = getattr(adapter, "composite_words", None) or _WORDS.get(adapter.code)
    if not words:
        return None
    language = adapter.code
    plain = GrammaticalRequest(language)
    oblique = replace(plain, grammatical_case="gen") if language == "pl" else plain
    if span.kind == "house_number":
        joiner = {"pl": " łamane przez ", "en": " slash ", "de": " Schrägstrich "}.get(language)
        return joiner.join(adapter.render_number(part, plain) for part in span.metadata["parts"]) if joiner else None
    if span.kind == "ratio":
        first, *rest = span.metadata["parts"]
        rendered = [adapter.render_number(first, plain)] + [adapter.render_number(part, oblique) for part in rest]
        return words["ratio"].join(rendered)
    if span.kind == "range" and span.metadata.get("years"):
        year_range = getattr(adapter, "render_year_range", None)
        if year_range:
            return year_range(span.metadata)
    if span.kind == "range":
        custom_range = getattr(adapter, "render_range", None)
        if custom_range:
            rendered = custom_range(span.metadata["parts"], prefix, suffix)
            if rendered is not None:
                return rendered
        if language == "pl" and request.grammatical_case not in {"nom", "acc", "gen"}:
            return None
        previous = re.findall(r"\w+", prefix.lower())[-1:]
        if previous and previous[0] in {"lata", "latach", "latami", "roku"}:
            return None
        template = words["open_range" if previous and previous[0] in words["openers"] else "range"]
        return template.format(*(adapter.render_number(part, oblique) for part in span.metadata["parts"]))
    mantissa = span.metadata["mantissa"]
    exponent = span.metadata["exponent"]
    separator = "," if "," in mantissa else "."
    value = span.value
    part = NumericSpan(0, len(mantissa), mantissa, mantissa, "decimal" if separator in mantissa else "number", value,
                       {"fraction_text": mantissa.partition(separator)[2]})
    if part.kind == "number":
        base = adapter.render_number(abs(int(value)), plain)
        base = f"minus {base}" if value < 0 else base
    else:
        base = adapter.convert_span(part, plain)
    if language == "pl":
        power = adapter.render_number(abs(exponent), GrammaticalRequest("pl", "ordinal", "gen", "f", "sing"))
    else:
        power = adapter.render_number(abs(exponent), plain)
    if exponent < 0:
        power = f"minus {power}"
    return words["scientific"].format(base, power)
