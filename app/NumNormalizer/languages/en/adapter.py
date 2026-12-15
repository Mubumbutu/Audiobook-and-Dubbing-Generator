from __future__ import annotations

import re
from decimal import Decimal

from NumNormalizer.engine.models import GrammaticalRequest, NumericSpan
from NumNormalizer.languages.base import LanguageAdapter


_MONTHS = ("", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
_DOLLAR = ("dollar", "dollars", "cent", "cents")
_EURO = ("euro", "euros", "cent", "cents")
_POUND = ("pound", "pounds", "penny", "pence")
_ZLOTY = ("Polish zloty", "Polish zlotys", "grosz", "groszy")
_CURRENCIES = {
    "$": _DOLLAR, "usd": ("US dollar", "US dollars", "cent", "cents"), "€": _EURO, "eur": _EURO,
    "£": _POUND, "gbp": _POUND, "chf": ("Swiss franc", "Swiss francs", "centime", "centimes"), "pln": _ZLOTY, "zł": _ZLOTY, "¥": ("yen", "yen", None, None),
}
_UNITS = {
    "km": ("kilometre", "kilometres"), "m": ("metre", "metres"),
    "cm": ("centimetre", "centimetres"), "mm": ("millimetre", "millimetres"),
    "kg": ("kilogram", "kilograms"), "g": ("gram", "grams"), "mg": ("milligram", "milligrams"),
    "l": ("litre", "litres"), "ml": ("millilitre", "millilitres"), "cl": ("centilitre", "centilitres"),
    "h": ("hour", "hours"), "min": ("minute", "minutes"),
    "s": ("second", "seconds"), "ms": ("millisecond", "milliseconds"),
    "km/h": ("kilometre per hour", "kilometres per hour"), "m/s": ("metre per second", "metres per second"),
    "km2": ("square kilometre", "square kilometres"), "m2": ("square metre", "square metres"),
    "cm2": ("square centimetre", "square centimetres"), "mm2": ("square millimetre", "square millimetres"),
    "m3": ("cubic metre", "cubic metres"), "cm3": ("cubic centimetre", "cubic centimetres"),
    "°c": ("degree Celsius", "degrees Celsius"), "°f": ("degree Fahrenheit", "degrees Fahrenheit"),
    "w": ("watt", "watts"), "kw": ("kilowatt", "kilowatts"), "mw": ("megawatt", "megawatts"),
    "kwh": ("kilowatt-hour", "kilowatt-hours"),
}


class EnglishAdapter(LanguageAdapter):
    code = "en"
    name = "English"

    def __init__(self) -> None:
        self._inflect = None
        self._num2words = None
        try:
            import inflect
            self._inflect = inflect.engine()
        except Exception:
            pass
        try:
            from num2words import num2words
            self._num2words = num2words
        except Exception:
            pass

    @staticmethod
    def _fallback_cardinal(value: int) -> str:
        small = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
        tens = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}
        if value < 0:
            return "minus " + EnglishAdapter._fallback_cardinal(-value)
        if value < 20:
            return small[value]
        if value < 100:
            base, rem = divmod(value, 10)
            return tens[base * 10] + ("-" + small[rem] if rem else "")
        if value < 1000:
            base, rem = divmod(value, 100)
            return small[base] + " hundred" + (" " + EnglishAdapter._fallback_cardinal(rem) if rem else "")
        if value < 1_000_000:
            base, rem = divmod(value, 1000)
            return EnglishAdapter._fallback_cardinal(base) + " thousand" + (" " + EnglishAdapter._fallback_cardinal(rem) if rem else "")
        return str(value)

    @staticmethod
    def _fallback_ordinal(value: int) -> str:
        special = {0: "zeroth", 1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth", 20: "twentieth", 30: "thirtieth", 40: "fortieth", 50: "fiftieth", 60: "sixtieth", 70: "seventieth", 80: "eightieth", 90: "ninetieth"}
        if value < 0:
            return "minus " + EnglishAdapter._fallback_ordinal(-value)
        if value in special:
            return special[value]
        if value < 100:
            base, rem = divmod(value, 10)
            return EnglishAdapter._fallback_cardinal(base * 10) + "-" + EnglishAdapter._fallback_ordinal(rem)
        if value < 1000:
            hundreds, remainder = divmod(value, 100)
            prefix = EnglishAdapter._fallback_cardinal(hundreds) + " hundred"
            return prefix + ("th" if remainder == 0 else " " + EnglishAdapter._fallback_ordinal(remainder))
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = EnglishAdapter._fallback_cardinal(thousands) + " thousand"
            return prefix + ("th" if remainder == 0 else " " + EnglishAdapter._fallback_ordinal(remainder))
        return str(value)

    def _cardinal(self, value: int) -> str:
        if self._inflect:
            try:
                return self._inflect.number_to_words(value, andword="", comma="")
            except Exception:
                pass
        if self._num2words:
            try:
                return self._num2words(value, lang="en").replace(",", "")
            except Exception:
                pass
        return self._fallback_cardinal(value)

    def _ordinal(self, value: int) -> str:
        if self._num2words:
            try:
                return self._num2words(value, to="ordinal", lang="en").replace(",", "")
            except Exception:
                pass
        if self._inflect:
            try:
                return self._inflect.number_to_words(value, ordinal=True, andword="", comma="")
            except Exception:
                pass
        return self._fallback_ordinal(value)

    def render_number(self, value: int, request: GrammaticalRequest) -> str:
        return self._ordinal(value) if request.number_type == "ordinal" else self._cardinal(value)

    def _convert_decimal(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        value = span.value
        if value is None:
            return span.raw
        whole = abs(int(value))
        fraction = str(span.metadata.get("fraction_text") or "0")
        sign = "minus " if value < 0 else ""
        return f"{sign}{self._cardinal(whole)} point {' '.join(self._cardinal(int(digit)) for digit in fraction)}"

    def _amount(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        value = span.value
        return self._cardinal(int(value)) if value == value.to_integral_value() else self._convert_decimal(span, request)

    def _year(self, year: int) -> str:
        if 1100 <= year <= 1999 and self._num2words:
            return self._num2words(year, to="year", lang="en")
        return self._cardinal(year)

    def render_year_range(self, metadata: dict) -> str:
        return " to ".join(self._year(year) for year in metadata["parts"])

    def _convert_currency(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        value = span.value
        currency = str(span.metadata.get("currency", "$")).lower()
        if span.metadata.get("word"):
            return self._cardinal(int(value))
        forms = _CURRENCIES.get(currency)
        if not forms:
            return f"{self._amount(span, request)} {currency}"
        major, majors, minor, minors = forms
        magnitude = span.metadata.get("magnitude")
        if magnitude:
            return f"{self._amount(span, request)} {magnitude} {majors}"
        digits = str(span.metadata.get("fraction_text") or "")
        if minor and len(digits) <= 2:
            absolute = abs(value)
            whole = int(absolute)
            part = int((absolute - whole) * 100)
            pieces = []
            if whole or not part:
                pieces.append(f"{self._cardinal(whole)} {major if whole == 1 else majors}")
            if part:
                pieces.append(f"{self._cardinal(part)} {minor if part == 1 else minors}")
            result = " and ".join(pieces)
            return f"minus {result}" if value < 0 else result
        return f"{self._amount(span, request)} {major if abs(value) == 1 else majors}"

    def _convert_date(self, span: NumericSpan) -> str:
        data = span.metadata
        day, month, year = int(data["day"]), int(data["month"]), data.get("year")
        if year is not None:
            year = int(year)
            if year < 100:
                year += 2000 if year < 50 else 1900
        if not data.get("written"):
            return f"{self._ordinal(day)} of {_MONTHS[month]} {self._year(year)}"
        name = data["name"]
        if data.get("month_first"):
            result = f"{name} {self._ordinal(day)}"
        else:
            article = "" if (data.get("previous") or [""])[-1] == "the" else "the "
            result = f"{article}{self._ordinal(day)} of {name}"
        if year is not None:
            result = f"{result}{data.get('comma', '')} {self._year(year)}"
        return result

    def _convert_time(self, span: NumericSpan) -> str:
        data = span.metadata
        hour, minute = int(data["hour"]), int(data["minute"])
        meridiem = data.get("meridiem")
        if meridiem and hour == 12 and not minute and not data.get("second"):
            result = "noon" if meridiem == "p" else "midnight"
            return f"{result}." if data.get("sentence_end") else result
        if minute:
            padding = "oh " if minute < 10 else ""
            return f"{self._cardinal(hour)} {padding}{self._cardinal(minute)}"
        if meridiem or data.get("followed_by"):
            return self._cardinal(hour)
        if 1 <= hour <= 12:
            return f"{self._cardinal(hour)} o'clock"
        return f"{self._cardinal(hour)} hundred"

    def convert_span(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        value = span.value
        if span.kind == "date":
            return self._convert_date(span)
        if span.kind == "time":
            return self._convert_time(span)
        if span.kind == "code":
            return self.convert_code(span.raw)
        if value is None:
            return span.raw
        if span.kind == "year":
            if self._num2words:
                return self._num2words(int(value), to="year", lang="en")
            return self._cardinal(int(value))
        if span.kind in {"number", "ordinal"}:
            return self.render_number(int(value), request)
        if span.kind == "decimal":
            return self._convert_decimal(span, request)
        if span.kind == "percentage":
            return f"{self._amount(span, request)} percent"
        if span.kind == "currency":
            return self._convert_currency(span, request)
        if span.kind == "measurement":
            unit = str(span.metadata.get("unit", ""))
            forms = _UNITS.get(unit)
            if not forms:
                return span.raw
            return f"{self._amount(span, request)} {forms[0] if abs(value) == 1 else forms[1]}"
        return span.raw

    def convert_code(self, value: str) -> str:
        result = []
        for part in re.findall(r"[A-Za-z]+|\d+", value):
            if not part.isdigit():
                result.extend(list(part))
            else:
                result.extend(self._cardinal(int(char)) for char in part)
        return " ".join(result)
