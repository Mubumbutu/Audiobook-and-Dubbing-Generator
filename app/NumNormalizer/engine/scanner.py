from __future__ import annotations

import datetime as _datetime
import re
from decimal import Decimal, InvalidOperation

from .models import NumericSpan


_NUMBER_RE = re.compile(r"(?<![\w])[-+]?(?:\d{1,3}(?P<group>[., \u00a0])\d{3}(?:(?P=group)\d{3})*|\d+)(?:[.,]\d+)?(?![\w])", re.UNICODE)
_EN_ORDINAL_RE = re.compile(r"(?<![\w])(?P<number>\d{1,3}(?:,\d{3})+|\d+)(?P<suffix>st|nd|rd|th)(?![\w])", re.IGNORECASE)
_DATE_RE = re.compile(r"(?<![\d.vV])(?P<day>\d{1,2})(?P<sep>[./-])(?P<month>\d{1,2})(?P=sep)(?P<year>\d{4}|\d{2})(?!\d|\.\d)")
_ISO_DATE_RE = re.compile(r"(?<![\w.-])(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})(?![\d-])")
_DE_MONTHS = ("Januar", "Jänner", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember")
_PL_MONTHS = ("stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca", "lipca", "sierpnia", "września", "października", "listopada", "grudnia")
_EN_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
_PL_WRITTEN_DATE_RE = re.compile(r"(?<![\w.,])(?P<day>\d{1,2})\s+(?P<name>" + "|".join(_PL_MONTHS) + r")(?!\w)(?:\s+(?P<year>\d{4})(?!\d))?", re.IGNORECASE)
_EN_MONTH_FIRST_RE = re.compile(r"(?<!\w)(?P<name>" + "|".join(_EN_MONTHS) + r")\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?(?![\w:/]|[.,]\d)(?:(?P<comma>,?)\s+(?P<year>\d{4})(?!\d))?")
_EN_DAY_FIRST_RE = re.compile(r"(?<![\w.,])(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<name>" + "|".join(_EN_MONTHS) + r")(?!\w)(?:(?P<comma>,?)\s+(?P<year>\d{4})(?!\d))?")
_PL_DAY_RANGE_RE = re.compile(r"(?<![\w.,])(?P<day1>\d{1,2})(?:\s+do\s+|\s*[–—-]\s*)(?P<day2>\d{1,2})\s+(?P<name>" + "|".join(_PL_MONTHS) + r")(?!\w)", re.IGNORECASE)
_PL_YEAR_SUFFIX_RE = re.compile(r"\s*(?:roku(?!\w)|r\.)", re.IGNORECASE)
_PL_NUMERIC_YEAR_SUFFIX_RE = re.compile(r"\s*(?P<word>roku|rokiem|rok)(?!\w)", re.IGNORECASE)
_PL_SEASON_YEAR_WORDS = frozenset({
    "lato", "latem", "lecie", "wiosna", "wiosną", "wiosny", "wiośnie",
    "jesień", "jesienią", "jesieni", "zima", "zimą", "zimy", "zimie",
})
_PL_YEAR_NOUNS = frozenset({"rok", "roku", "rokiem", "r"})
_PL_YEAR_PREPOSITIONS = frozenset({
    "w", "we", "od", "do", "przed", "po", "z", "ze", "około", "koło",
    "podczas", "przez", "za", "o",
})
_PL_TEMPORAL_YEAR_WORDS = frozenset({
    "czasie", "okresie", "początku", "końcu", "przełomie", "połowie", "trakcie",
})
_PL_LEADING_ZERO_SLASH_CODE_RE = re.compile(r"(?<![\w])0\d{2,}/\d{1,4}(?![\w])")
_SENTENCE_END_RE = re.compile(r"\s*$|[ \t]*[\r\n]|\s+[A-ZĄĆĘŁŃÓŚŹŻÄÖÜ]")
_INTERNATIONAL_PHONE_RE = re.compile(r"(?<![\w+])\+\d{1,3}(?:[ \u00a0.-]?\(\d{1,4}\))?(?:[ \u00a0.-]?\d{1,12}){1,6}(?![\w]|[.,]\d)")
_HYPHEN_PHONE_RE = re.compile(r"(?<![\w+.,/-])(?:\d{1,2}-)?\d{3}-\d{3}-\d{3,4}(?![\w-]|[.,]\d)")
_PAREN_PHONE_RE = re.compile(r"(?<![\w+])\(\d{3}\)[ \u00a0]?\d{3}[- ]\d{4}(?![\w-]|[.,]\d)")
_CONTEXT_PHONE_RE = re.compile(
    r"(?<!\w)(?:numer\w*|number|nummer|tel(?:\.|efon\w*)?|phone|call|zadzwoń\w*|dzwoń\w*|kom\.|komórk\w*|mobile|handy\w*|anruf\w*|rufnummer|fax|faks)(?!\w)"
    r"(?:[ \t]*(?:[:.=–-]|(?:to|is|ist|pod|na|at|unter|lautet|jest|me|us|mnie|mój|nr|numer|number|nummer|komórkowy|kontaktowy)(?!\w)))*[ \t]*"
    r"(?P<number>(?<!\w)\(?\d{1,12}\)?(?:[ \u00a0.-]?\d{1,12}){0,6})(?![\w]|[.,]\d)",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"(?<!\d)(?P<hour>[01]?\d|2[0-3]):(?P<minute>[0-5]\d)(?::(?P<second>[0-5]\d))?(?!\d)")
_URL_RE = re.compile(r"(?:\b[a-z][a-z0-9+.-]*://|\bwww\.)[^\s<>\"]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.IGNORECASE)
_IP_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_VERSION_RE = re.compile(r"(?<![\w])v\d+(?:\.\d+)+(?:[-+][\w.-]+)?(?![\w])|(?<![\w])\d+(?:\.\d+){2,}(?:[-+][\w.-]+)?(?![\w])", re.IGNORECASE)
_DOTTED_THOUSANDS_RE = re.compile(r"\d{1,3}(?:\.\d{3}){2,}")
_VERSION_CONTEXT_RE = re.compile(r"\b(?:python|version|ver\.?|build|release|sdk)\s+v?\d+(?:\.\d+)+(?:[-+][\w.-]+)?", re.IGNORECASE)
_IDENTIFIER_CONTEXT_RE = re.compile(r"\b(?:id|isbn|uuid|serial(?:\s+number)?|reference|ref|sku|pin|order\s*(?:id|no|number)?|ticket\s*(?:id|no|number)?|code|kod(?:u|em)?|numer\s+(?:seryjny|zamówienia|klienta|faktury)|(?:bestell|kunden|rechnungs|seriennummer)nummer)\s*[:#=-]?\s*\d+(?:[-/][\dA-Za-z]+)*", re.IGNORECASE)
_LONG_IDENTIFIER_RE = re.compile(r"\b(?:pesel|nip|regon|krs|iban|ssn)\b\s*[:#=-]?\s*(?:[A-Z]{2}[ \u00a0]?)?\d+(?:[ \u00a0-]\d+)*", re.IGNORECASE)
_POSTAL_RE = re.compile(r"(?<![\w.,/-])\d{2}-\d{3}(?![\w-]|[.,]\d)")
_POSTAL_CONTEXT_RE = re.compile(r"(?:kod(?:zie|u)?|pocztowy|pocztowym|adres|poczta)[\s:]*$", re.IGNORECASE)
_HOUSE_NUMBER_RE = re.compile(r"(?<![\w/.,-])\d{1,4}/\d{1,4}(?![\w/]|[.,]\d)")
_STREET_CONTEXT_RE = re.compile(r"(?:\bul\.|\bulica\b|\bal\.|\baleja\b|\bpl\.|\bplac\b|\bos\.|\bosiedle\b)\s+[^\W\d_]+(?:[ -][^\W\d_]+){0,2}\s*$", re.IGNORECASE)
_CODE_RE = re.compile(r"(?<!\w)(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*(?!\w)")
_MAGNITUDE_RE = re.compile(r"^\s+(thousand|million|billion|trillion)(?!\w)", re.IGNORECASE)
_UNIT_ALIASES = {
    "km/h": "km/h", "m/s": "m/s", "km²": "km2", "km2": "km2", "m²": "m2", "m2": "m2", "cm²": "cm2", "cm2": "cm2",
    "mm²": "mm2", "mm2": "mm2", "m³": "m3", "m3": "m3", "cm³": "cm3", "cm3": "cm3", "°c": "°c", "℃": "°c", "°f": "°f",
    "℉": "°f", "kwh": "kwh", "kw": "kw", "mw": "mw", "w": "w", "km": "km", "cm": "cm", "mm": "mm", "mg": "mg",
    "kg": "kg", "ml": "ml", "cl": "cl", "min": "min", "ms": "ms", "h": "h", "s": "s", "g": "g", "l": "l", "m": "m",
}
_UNIT_RE = re.compile(r"^\s*(" + "|".join(re.escape(unit) for unit in sorted(_UNIT_ALIASES, key=len, reverse=True)) + r")(?![\w²³/])", re.IGNORECASE)
_CURRENCY_WORDS = (
    r"złot(?:ymi|ych|ego|emu|ym|y|e)|groszy|zloty(?:ch|s)?|euros?|us-dollars?|dollars?|dolar(?:ami|ach|om|ów|em|y|a|owi|ze)?|"
    r"schweizer\s+franken|swiss\s+francs?|franken|francs?|frank(?:ów|ami|ach|om|ie|iem|owi|i|a)?|"
    r"pounds?|pfund|funt(?:ami|ach|om|ów|em|y|a|owi)?|yen|jen(?:ami|ach|om|ów|em|y|a)?"
)
_CURRENCY_SUFFIX_RE = re.compile(r"^\s*((?:zł|pln|eur|usd|gbp|chf)(?!\w)|[€$£¥])", re.IGNORECASE)
_CURRENCY_WORD_RE = re.compile(r"^\s*(" + _CURRENCY_WORDS + r")(?!\w)", re.IGNORECASE)
_CURRENCY_PREFIX_RE = re.compile(r"(?:zł|pln|eur|usd|gbp|chf|€|\$|£|¥)\s*$", re.IGNORECASE)
_PERCENT_RE = re.compile(r"^\s*(%|percent|per cent|procent|prozent)(?=\s|$|[.,!?])", re.IGNORECASE)
_FRACTION_RE = re.compile(r"(?<![\w/.,-])(?:(?P<whole>\d+) )?(?P<num>\d{1,3})/(?P<den>\d{1,3})(?![\w/]|[.,]\d)")
_EN_MEASURE_RE = re.compile(r"^\s+(?:cup|teaspoon|tablespoon|mile|pound)\b", re.IGNORECASE)
_SCIENTIFIC_RE = re.compile(r"(?<![\w.,])(?P<mantissa>[-+]?\d+(?:[.,]\d+)?)[eE](?P<exponent>[-+]?\d{1,3})(?!\w)")
_RATIO_RE = re.compile(r"(?<![\w.,:])\d+(?:[ \u00a0]\d{3})*(?::\d+(?:[ \u00a0]\d{3})*)+(?![\w:]|[.,]\d)")
_RATIO_CONTEXT_WORDS = frozenset({"skala", "skali", "skalę", "scale", "maßstab", "massstab", "proporcja", "proporcji", "stosunek", "stosunku", "ratio", "verhältnis", "verhaeltnis", "mixture", "mieszanka", "mieszanki"})
_RANGE_RE = re.compile(r"(?<![\w.,:/–-])(\d+) ?[–—-] ?(\d+)(?![\w:/–-]|[.,]\d)")
_PL_SENTENCE_STARTERS = frozenset({
    "nie", "to", "ale", "jest", "była", "było", "był", "potem", "następnie", "wtedy", "tak", "oraz", "i", "a", "jak",
    "gdy", "kiedy", "ponieważ", "bo", "czy", "co", "który", "w", "na", "z", "do", "od", "za", "przy", "przez", "dla",
    "jeśli", "jeżeli", "więc", "dlatego", "również", "także", "jednak", "teraz", "tutaj", "tam", "on", "ona", "ono",
    "oni", "one", "ja", "ty", "my", "wy", "pan", "pani", "mam", "ma", "mamy", "wiem", "wszystko", "wszyscy",
})
_DOT_TIME_RE = re.compile(r"(?<![\d.,:])(?P<hour>[01]?\d|2[0-3])\.(?P<minute>[0-5]\d)(?P<second>)(?!\d|\.\d)")
_ORDINAL_FOLLOW_RE = re.compile(r"^\.[ \t]+[^\W\d_]+", re.UNICODE)


def _previous_words(text: str, start: int, count: int = 6) -> list[str]:
    return re.findall(r"[^\W\d_]+", text[max(0, start - 80):start].lower())[-count:]


def _currency_code(word: str) -> str:
    value = word.lower()
    for prefix, code in (("schweizer", "chf"), ("swiss", "chf"), ("franken", "chf"), ("franc", "chf"), ("frank", "chf"), ("zł", "zł"), ("zlot", "zł"), ("eur", "eur"), ("us-", "usd"), ("dol", "$"),
                         ("pound", "gbp"), ("pfund", "gbp"), ("funt", "gbp"), ("yen", "¥"), ("jen", "¥")):
        if value.startswith(prefix):
            return code
    return value


def _unit_key(source: str) -> str | None:
    key = _UNIT_ALIASES.get(source.lower())
    if key == "w" and source != "W":
        return None
    if key == "mw" and source != "MW":
        return None
    if key in {"m", "g", "s", "h"} and not source.islower():
        return None
    return key


class NumberScanner:
    def scan(self, text: str, language: str, options: dict) -> list[NumericSpan]:
        if not text:
            return []

        spans: list[NumericSpan] = []
        occupied: list[tuple[int, int]] = []

        def overlaps(start: int, end: int) -> bool:
            return any(not (end <= left or start >= right) for left, right in occupied)

        def add(span: NumericSpan) -> None:
            if overlaps(span.start, span.end):
                return
            spans.append(span)
            occupied.append((span.start, span.end))

        for match in _IP_RE.finditer(text):
            occupied.append(match.span())
        for match in _URL_RE.finditer(text):
            occupied.append(match.span())
        if language == "pl":
            for match in _PL_LEADING_ZERO_SLASH_CODE_RE.finditer(text):
                occupied.append(match.span())

        self._scan_phones(text, language, options, overlaps, add, occupied)

        for pattern in (_VERSION_CONTEXT_RE, _IDENTIFIER_CONTEXT_RE, _LONG_IDENTIFIER_RE):
            for match in pattern.finditer(text):
                if pattern is not _VERSION_CONTEXT_RE and options.get("alphanumeric_codes", False) and not overlaps(*match.span()):
                    digit = re.search(r"\d", match.group(0))
                    start = match.start() + digit.start()
                    add(NumericSpan(start, match.end(), text[start:match.end()], text[start:match.end()], "code"))
                    continue
                occupied.append(match.span())

        self._scan_dates(text, language, options, overlaps, add, occupied)

        for match in _VERSION_RE.finditer(text):
            if language in {"de", "pl"} and _DOTTED_THOUSANDS_RE.fullmatch(match.group(0)):
                continue
            occupied.append(match.span())

        time_matches = list(_TIME_RE.finditer(text))
        if language in {"pl", "de"}:
            for match in _DOT_TIME_RE.finditer(text):
                if language == "pl":
                    valid_context = re.search(r"(?:\bgodz\.|\bgodzin\w*)\s*$", text[max(0, match.start() - 14):match.start()], re.IGNORECASE)
                else:
                    valid_context = re.match(r"\s+Uhr\b", text[match.end():])
                if valid_context:
                    time_matches.append(match)
            time_matches.sort(key=lambda item: item.start())
        for match in time_matches:
            if overlaps(*match.span()):
                continue
            if re.match(r"[ \u00a0]\d{3}(?!\d)", text[match.end():]) or set(_previous_words(text, match.start(), 2)) & _RATIO_CONTEXT_WORDS:
                continue
            replace_end = match.end()
            metadata = {
                "hour": int(match.group("hour")),
                "minute": int(match.group("minute")),
                "second": match.group("second"),
            }
            if language == "de":
                suffix = re.match(r"\s+Uhr\b", text[replace_end:], re.IGNORECASE)
                if suffix:
                    replace_end += suffix.end()
                    metadata["source_had_uhr"] = True
            metadata["previous"] = _previous_words(text, match.start())
            if language == "en":
                meridiem = re.match(r"\s*([ap])(?:\.\s?m\.|m(?![a-z]))", text[replace_end:], re.IGNORECASE)
                following = re.match(r"\s*(o'clock|o’clock|noon|midnight)(?!\w)", text[replace_end:], re.IGNORECASE)
                metadata["followed_by"] = following.group(1).lower() if following else ""
                if meridiem:
                    metadata["meridiem"] = meridiem.group(1).lower()
                    if metadata["hour"] == 12 and metadata["minute"] == 0 and not metadata["second"]:
                        dotted = meridiem.group(0).endswith(".")
                        replace_end += meridiem.end()
                        metadata["sentence_end"] = dotted and bool(_SENTENCE_END_RE.match(text[replace_end:]))
            occupied.append((match.start(), replace_end))
            if options.get("times", False):
                spans.append(NumericSpan(
                    match.start(), replace_end, text[match.start():replace_end], match.group(0), "time",
                    metadata=metadata,
                ))

        if options.get("alphanumeric_codes", False):
            for match in _CODE_RE.finditer(text):
                raw = match.group(0)
                if raw.isdigit() or not any(ch.isdigit() for ch in raw) or not any(ch.isalpha() for ch in raw):
                    continue
                add(NumericSpan(match.start(), match.end(), raw, raw, "code"))

        if options.get("numbers", False):
            for match in _EN_ORDINAL_RE.finditer(text):
                if overlaps(*match.span()):
                    continue
                add(NumericSpan(
                    match.start(), match.end(), match.group(0), match.group("number"), "ordinal",
                    self._parse_decimal(match.group("number"), language), {"suffix": match.group("suffix")},
                ))

        if options.get("numbers", False):
            for match in _SCIENTIFIC_RE.finditer(text):
                if not overlaps(*match.span()):
                    mantissa = match.group("mantissa")
                    add(NumericSpan(
                        match.start(), match.end(), match.group(0), match.group(0), "scientific",
                        Decimal(mantissa.replace(",", ".")),
                        {"mantissa": mantissa.lstrip("+-"), "exponent": int(match.group("exponent"))},
                    ))
            for match in _RATIO_RE.finditer(text):
                if not overlaps(*match.span()):
                    add(NumericSpan(
                        match.start(), match.end(), match.group(0), match.group(0), "ratio", None,
                        {"parts": [int(re.sub(r"\D", "", part)) for part in match.group(0).split(":")]},
                    ))
            for match in _RANGE_RE.finditer(text):
                low, high = int(match.group(1)), int(match.group(2))
                if any(len(group) > 1 and group.startswith("0") for group in match.groups()):
                    occupied.append(match.span())
                    continue
                if not overlaps(*match.span()) and low < high:
                    previous = _previous_words(text, match.start(), 1)
                    year_words = {
                        "pl": {"lata", "latach", "latami", "lat"},
                        "en": {"years", "from", "in", "lived", "during", "between", "reigned", "served", "until", "since"},
                        "de": {"jahre", "jahren", "von", "zwischen", "lebte"},
                    }
                    years = (
                        bool(previous)
                        and previous[0] in year_words.get(language, set())
                        and (
                            (language == "pl" and 100 <= low < high <= 2999)
                            or (language != "pl" and 1100 <= low < high <= 2099)
                        )
                    )
                    if years and not options.get("years", False):
                        occupied.append(match.span())
                        continue
                    add(NumericSpan(
                        match.start(), match.end(), match.group(0), match.group(0), "range", None,
                        {"parts": [low, high], "years": years, "previous": previous},
                    ))

        if language == "pl" and options.get("numbers", False):
            for match in _HOUSE_NUMBER_RE.finditer(text):
                if overlaps(*match.span()) or not _STREET_CONTEXT_RE.search(text[max(0, match.start() - 60):match.start()]):
                    continue
                add(NumericSpan(
                    match.start(), match.end(), match.group(0), match.group(0), "house_number", None,
                    {"parts": [int(part) for part in match.group(0).split("/")]},
                ))

        for match in _FRACTION_RE.finditer(text):
            if overlaps(*match.span()) or not options.get("numbers", False) or int(match.group("den")) == 0:
                occupied.append(match.span())
                continue
            following_word = re.match(r"[ \t\u00a0]+([^\W\d_]+)", text[match.end():], re.UNICODE)
            add(NumericSpan(
                match.start(), match.end(), match.group(0), match.group(0), "fraction", None,
                {
                    "whole": int(match.group("whole") or 0),
                    "numerator": int(match.group("num")),
                    "denominator": int(match.group("den")),
                    "of_a": bool(_EN_MEASURE_RE.match(text[match.end():])),
                    "next_word": following_word.group(1) if following_word else "",
                },
            ))

        for match in _NUMBER_RE.finditer(text):
            start, end = match.span()
            if overlaps(start, end):
                continue

            raw_number = match.group(0)
            if raw_number[0] in "+-" and start and text[start - 1].isdigit():
                start += 1
                raw_number = raw_number[1:]
            unsigned = raw_number.lstrip("+-")
            if len(unsigned) > 1 and unsigned.startswith("0") and unsigned[1] not in ".,":
                if options.get("alphanumeric_codes", False) and unsigned.isdigit():
                    add(NumericSpan(start, end, raw_number, raw_number, "code"))
                continue

            before = text[max(0, start - 24):start]
            after = text[end:min(len(text), end + 40)]
            kind = "number"
            replace_start, replace_end = start, end
            metadata: dict[str, object] = {}
            decimal_separator = self._decimal_separator(raw_number, language)

            ordinal_match = _ORDINAL_FOLLOW_RE.match(after)
            if ordinal_match and not text[:start].split("\n")[-1].strip() and after[2:3].isupper() and language == "pl":
                occupied.append((start, end))
                continue
            if ordinal_match and language == "pl" and re.match(r"^\.\s+([A-ZĄĆĘŁŃÓŚŹŻ][^\W\d_]*)", after) and re.match(r"^\.\s+([^\W\d_]+)", after).group(1).lower() in _PL_SENTENCE_STARTERS:
                ordinal_match = None
            if ordinal_match:
                kind = "ordinal"
                replace_end += 1
                metadata["ordinal_marker"] = "."
            elif after.startswith("%") or _PERCENT_RE.match(after):
                kind = "percentage"
                suffix = _PERCENT_RE.match(after)
                replace_end = end + (suffix.end() if suffix else 1)
                metadata["unit"] = text[end:replace_end].strip()
            else:
                currency_prefix = _CURRENCY_PREFIX_RE.search(before)
                currency_suffix = _CURRENCY_SUFFIX_RE.match(after)
                currency_word = None if currency_suffix or currency_prefix else _CURRENCY_WORD_RE.match(after)
                unit_match = _UNIT_RE.match(after)
                unit = _unit_key(unit_match.group(1)) if unit_match else None
                if currency_prefix or currency_suffix:
                    kind = "currency"
                    if currency_prefix:
                        replace_start = start - len(currency_prefix.group(0))
                        metadata["currency"] = currency_prefix.group(0).strip()
                        magnitude = _MAGNITUDE_RE.match(after) if language == "en" else None
                        if magnitude:
                            replace_end = end + magnitude.end()
                            metadata["magnitude"] = magnitude.group(1).lower()
                    if currency_suffix:
                        replace_end = end + currency_suffix.end()
                        metadata["currency"] = currency_suffix.group(1)
                elif currency_word:
                    kind = "currency"
                    metadata["currency"] = _currency_code(currency_word.group(1))
                    amount = self._parse_decimal(raw_number, language, decimal_separator)
                    if currency_word.group(1).lower() == "groszy" or (amount is not None and amount == amount.to_integral_value()):
                        metadata["word"] = currency_word.group(1)
                    else:
                        replace_end = end + currency_word.end()
                elif unit:
                    kind = "measurement"
                    replace_end = end + unit_match.end()
                    metadata["unit"] = unit
                elif decimal_separator:
                    kind = "decimal"
                    metadata["fraction_text"] = self._fraction_text(raw_number, decimal_separator)
                else:
                    value = self._parse_decimal(raw_number, language)
                    if language == "pl":
                        previous_words = _previous_words(text, start)
                        previous_word = previous_words[-1] if previous_words else ""
                        previous_two = previous_words[-2:] if len(previous_words) >= 2 else previous_words
                        temporal_phrase = tuple(previous_two) in {
                            ("pod", "koniec"),
                            ("na", "początku"),
                            ("na", "przełomie"),
                            ("w", "połowie"),
                        }
                        next_suffix = _PL_NUMERIC_YEAR_SUFFIX_RE.match(after)
                        year_abbreviation = re.match(r"^[ \u00a0]*r\.(?!\w)", after, re.IGNORECASE)
                        explicit_before = previous_word in _PL_YEAR_NOUNS
                        season_before = previous_word in _PL_SEASON_YEAR_WORDS
                        temporal_preposition = (
                            previous_word in _PL_YEAR_PREPOSITIONS
                            or previous_word in _PL_TEMPORAL_YEAR_WORDS
                            or temporal_phrase
                        )
                        value_is_year = (
                            value is not None
                            and value == value.to_integral_value()
                            and 1 <= int(value) <= 9999
                            and unsigned.isdigit()
                        )
                        preposition_year = (
                            temporal_preposition
                            and value is not None
                            and value == value.to_integral_value()
                            and 1000 <= int(value) <= 2999
                            and unsigned.isdigit()
                        )
                        if value_is_year and (explicit_before or season_before or next_suffix or year_abbreviation or preposition_year):
                            kind = "year"
                            metadata["previous"] = previous_words
                            metadata["next"] = (
                                next_suffix.group("word").lower()
                                if next_suffix else
                                ("roku" if year_abbreviation else "")
                            )
                            if season_before:
                                metadata["year_case_hint"] = "gen"
                                if not next_suffix and not year_abbreviation:
                                    metadata["append_year_noun"] = "roku"
                            elif preposition_year and not next_suffix and not year_abbreviation:
                                metadata["append_year_noun"] = (
                                    "rokiem" if previous_word == "przed"
                                    else "rok" if previous_word in {"przez", "za"}
                                    else "roku"
                                )
                            if year_abbreviation:
                                replace_end = end + year_abbreviation.end()
                                metadata["abbreviation"] = True
                                metadata["next"] = "roku"
                                if _SENTENCE_END_RE.match(text[replace_end:]):
                                    metadata["sentence_end"] = True
                    else:
                        year_context = re.search(r"\b(?:roku|r\.|year|anno|jahre?|im)\s*$", before, re.IGNORECASE)
                        year_context_after = re.match(r"^\s*(?:roku|rokiem|rok|year|jahre?)\b", after, re.IGNORECASE)
                        if language == "en" and value is not None and 1100 <= value <= 2099 and re.search(
                            r"\b(?:in|since|until|till|circa)\s+$|\byear\s+(?:was|is|of|in)\s+$", before, re.IGNORECASE
                        ):
                            year_context = True
                        if value is not None and 1100 <= value <= 2099 and language in {"en", "de"} and re.search(
                            r"\b(?:" + "|".join(_EN_MONTHS if language == "en" else _DE_MONTHS) + r")\s+$", before, re.IGNORECASE
                        ):
                            year_context = True
                        if language == "de" and value is not None and 1100 <= value <= 2099:
                            if re.search(r"\bseit\s+$", before, re.IGNORECASE) and not re.match(
                                r"\s*(?:jahr|tag|woche|monat|stunde|minute|sekunde|mal|euro)", after, re.IGNORECASE
                            ):
                                year_context = True
                            if re.match(r"\s*(?:geboren|gestorben|gegründet|eröffnet|erbaut)\b", after, re.IGNORECASE):
                                year_context_after = True
                        if value is not None and 1000 <= value <= 2999 and unsigned.isdigit() and (year_context or year_context_after):
                            kind = "year"
                            metadata["previous"] = _previous_words(text, start)
                            metadata["next"] = after.strip().split(" ")[0].strip(".,;:!?").lower() if after.strip() else ""

            if decimal_separator and kind in {"currency", "measurement", "percentage"}:
                metadata.setdefault("fraction_text", self._fraction_text(raw_number, decimal_separator))

            enabled = {
                "number": options.get("numbers", False),
                "ordinal": options.get("numbers", False),
                "decimal": options.get("decimals", False),
                "percentage": options.get("percentages", False),
                "currency": options.get("currencies", False),
                "measurement": options.get("measurements", False),
                "year": options.get("years", False),
            }.get(kind, False)
            if not enabled:
                occupied.append((replace_start, replace_end))
                continue

            value = self._parse_decimal(raw_number, language, decimal_separator)
            if (kind == "currency" and value is not None and replace_start < start and replace_start > 0
                    and text[replace_start - 1] == "-" and (replace_start == 1 or text[replace_start - 2].isspace())):
                replace_start -= 1
                value = -value
            raw = text[replace_start:replace_end]
            add(NumericSpan(replace_start, replace_end, raw, raw_number, kind, value, metadata))

        return sorted(spans, key=lambda span: span.start)

    def _scan_phones(self, text, language, options, overlaps, add, occupied) -> None:
        candidates = []
        if language == "pl":
            for match in _POSTAL_RE.finditer(text):
                following = re.match(r"[ \t]+[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]", text[match.end():])
                if following or _POSTAL_CONTEXT_RE.search(text[max(0, match.start() - 24):match.start()]):
                    candidates.append((match.start(), match.end(), 5))
        for match in _INTERNATIONAL_PHONE_RE.finditer(text):
            candidates.append((match.start(), match.end(), 8))
        for match in _HYPHEN_PHONE_RE.finditer(text):
            candidates.append((match.start(), match.end(), 9))
        for match in _PAREN_PHONE_RE.finditer(text):
            candidates.append((match.start(), match.end(), 10))
        for match in _CONTEXT_PHONE_RE.finditer(text):
            candidates.append((match.start("number"), match.end("number"), 7))
        for start, end, minimum in candidates:
            raw = text[start:end]
            digits = sum(char.isdigit() for char in raw)
            if not minimum <= digits <= 15 or overlaps(start, end):
                continue
            after = text[end:end + 20]
            unit = _UNIT_RE.match(after)
            if _PERCENT_RE.match(after) or _CURRENCY_SUFFIX_RE.match(after) or _CURRENCY_WORD_RE.match(after) or (unit and _unit_key(unit.group(1))):
                continue
            if options.get("numbers", False):
                add(NumericSpan(start, end, raw, raw, "phone"))
            else:
                occupied.append((start, end))

    def _scan_dates(self, text, language, options, overlaps, add, occupied) -> None:
        enabled = options.get("dates", False)

        def emit(start: int, end: int, metadata: dict, kind: str = "date") -> None:
            if overlaps(start, end):
                return
            if not enabled:
                occupied.append((start, end))
                return
            metadata["previous"] = _previous_words(text, start)
            add(NumericSpan(start, end, text[start:end], text[start:end], kind, metadata=metadata))

        def valid(day: int, month: int, year: int) -> bool:
            try:
                _datetime.date(year, month, day)
            except ValueError:
                return False
            return True

        def year_suffix(end: int, metadata: dict) -> int:
            if language != "pl":
                return end
            suffix = _PL_YEAR_SUFFIX_RE.match(text[end:])
            if not suffix:
                return end
            end += suffix.end()
            metadata["has_year_word"] = True
            if suffix.group(0).endswith(".") and _SENTENCE_END_RE.match(text[end:]):
                metadata["sentence_end"] = True
            return end

        for match in _ISO_DATE_RE.finditer(text):
            day, month, year = (int(match.group(name)) for name in ("day", "month", "year"))
            if not valid(day, month, year):
                occupied.append(match.span())
                continue
            metadata = {"day": day, "month": month, "year": year}
            emit(match.start(), year_suffix(match.end(), metadata), metadata)

        for match in _DATE_RE.finditer(text):
            if overlaps(*match.span()):
                continue
            day, month, year = (int(match.group(name)) for name in ("day", "month", "year"))
            ambiguous = False
            if language == "en":
                order = options.get("date_order")
                if order == "MDY":
                    day, month = month, day
                elif order != "DMY":
                    if month > 12 and day <= 12:
                        day, month = month, day
                    elif day <= 12 and month <= 12 and day != month:
                        ambiguous = True
            normalized_year = year + (2000 if year < 50 else 1900) if year < 100 else year
            if not valid(day, month, normalized_year):
                occupied.append(match.span())
                continue
            if ambiguous:
                emit(match.start(), match.end(), {}, "ambiguous_date")
                continue
            metadata = {"day": day, "month": month, "year": year}
            emit(match.start(), year_suffix(match.end(), metadata), metadata)

        if language == "pl":
            for match in _PL_DAY_RANGE_RE.finditer(text):
                first, second = int(match.group("day1")), int(match.group("day2"))
                month = [item.lower() for item in _PL_MONTHS].index(match.group("name").lower()) + 1
                if first >= second or not valid(first, month, 2000) or not valid(second, month, 2000):
                    continue
                if overlaps(match.start("day1"), match.end("day1")):
                    continue
                if not enabled:
                    occupied.append((match.start("day1"), match.end("day1")))
                    continue
                add(NumericSpan(
                    match.start("day1"), match.end("day1"), match.group("day1"), match.group("day1"), "ordinal",
                    Decimal(first), {"date_day": True},
                ))
            patterns = (_PL_WRITTEN_DATE_RE,)
        elif language == "en":
            patterns = (_EN_MONTH_FIRST_RE, _EN_DAY_FIRST_RE)
        else:
            patterns = ()
        for pattern in patterns:
            for match in pattern.finditer(text):
                day = int(match.group("day"))
                name = match.group("name")
                months = _PL_MONTHS if language == "pl" else _EN_MONTHS
                month = [item.lower() for item in months].index(name.lower()) + 1
                year = int(match.group("year")) if match.group("year") else None
                if not valid(day, month, year or 2000):
                    continue
                if language == "en" and year is None and name in {"May", "March"} and re.match(r"\s+[a-z]", text[match.end():]):
                    continue
                metadata = {"day": day, "month": month, "year": year, "written": True, "name": name}
                if language == "en":
                    metadata["month_first"] = pattern is _EN_MONTH_FIRST_RE
                    metadata["comma"] = match.group("comma") or ""
                    end = match.end()
                else:
                    end = year_suffix(match.end(), metadata)
                emit(match.start(), end, metadata)

    @staticmethod
    def _decimal_separator(value: str, language: str) -> str | None:
        cleaned = value.strip().replace(" ", "").replace("\u00a0", "").lstrip("+-")
        has_dot = "." in cleaned
        has_comma = "," in cleaned
        if has_dot and has_comma:
            return "." if cleaned.rfind(".") > cleaned.rfind(",") else ","
        separator = "," if has_comma else "." if has_dot else None
        if separator is None:
            return None
        groups = cleaned.split(separator)
        grouped = len(groups) > 1 and 1 <= len(groups[0]) <= 3 and all(len(group) == 3 for group in groups[1:])
        if grouped and len(groups) > 2:
            return None
        if grouped and ((language == "en" and separator == ",") or (language in {"pl", "de"} and separator == ".")):
            return None
        return separator

    @staticmethod
    def _fraction_text(value: str, decimal_separator: str) -> str:
        cleaned = value.strip().replace("\u00a0", "").replace(" ", "")
        position = cleaned.rfind(decimal_separator)
        return cleaned[position + 1:] if position >= 0 else "0"

    @classmethod
    def _parse_decimal(cls, value: str, language: str, decimal_separator: str | None = None) -> Decimal | None:
        cleaned = value.strip().replace(" ", "").replace("\u00a0", "")
        if decimal_separator is None:
            cleaned = cleaned.replace(",", "").replace(".", "")
        else:
            decimal_position = cleaned.rfind(decimal_separator)
            integer_part = cleaned[:decimal_position].replace(",", "").replace(".", "")
            fractional_part = cleaned[decimal_position + 1:]
            cleaned = integer_part + "." + fractional_part
        try:
            return Decimal(cleaned)
        except InvalidOperation:
            return None
