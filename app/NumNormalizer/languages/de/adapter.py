from __future__ import annotations

import os
import re
from dataclasses import replace

from NumNormalizer.engine.models import GrammaticalRequest, NumericSpan
from NumNormalizer.languages.base import LanguageAdapter
from .morphology import GermanMorphology
from ..morphology_backend import MorphologyBackend


_CURRENCIES = {
    "€": ("Euro", "Euro", "Masc", "Euro"), "eur": ("Euro", "Euro", "Masc", "Euro"),
    "$": ("US-Dollar", "US-Dollar", "Masc", "US-Dollars"), "usd": ("US-Dollar", "US-Dollar", "Masc", "US-Dollars"),
    "£": ("Pfund", "Pfund", "Neut", "Pfund"), "gbp": ("Pfund", "Pfund", "Neut", "Pfund"),
    "pln": ("Zloty", "Zloty", "Masc", "Zlotys"), "zł": ("Zloty", "Zloty", "Masc", "Zlotys"),
    "¥": ("Yen", "Yen", "Masc", "Yen"),
    "chf": ("Schweizer Franken", "Schweizer Franken", "Masc", "Schweizer Franken"),
}
_UNITS = {
    "km": ("Kilometer", "Kilometer", "Masc", "Kilometers"),
    "m": ("Meter", "Meter", "Masc", "Meters"),
    "cm": ("Zentimeter", "Zentimeter", "Masc", "Zentimeters"),
    "mm": ("Millimeter", "Millimeter", "Masc", "Millimeters"),
    "kg": ("Kilogramm", "Kilogramm", "Neut", "Kilogramms"),
    "g": ("Gramm", "Gramm", "Neut", "Gramm"),
    "l": ("Liter", "Liter", "Masc", "Liters"),
    "ml": ("Milliliter", "Milliliter", "Masc", "Milliliters"),
    "h": ("Stunde", "Stunden", "Fem", "Stunde"),
    "min": ("Minute", "Minuten", "Fem", "Minute"),
    "s": ("Sekunde", "Sekunden", "Fem", "Sekunde"),
    "ms": ("Millisekunde", "Millisekunden", "Fem", "Millisekunde"),
    "mg": ("Milligramm", "Milligramm", "Neut", "Milligramms"),
    "cl": ("Zentiliter", "Zentiliter", "Masc", "Zentiliters"),
    "km/h": ("Kilometer pro Stunde", "Kilometer pro Stunde", "Masc", "Kilometers pro Stunde"),
    "m/s": ("Meter pro Sekunde", "Meter pro Sekunde", "Masc", "Meters pro Sekunde"),
    "km2": ("Quadratkilometer", "Quadratkilometer", "Masc", "Quadratkilometers"),
    "m2": ("Quadratmeter", "Quadratmeter", "Masc", "Quadratmeters"),
    "cm2": ("Quadratzentimeter", "Quadratzentimeter", "Masc", "Quadratzentimeters"),
    "mm2": ("Quadratmillimeter", "Quadratmillimeter", "Masc", "Quadratmillimeters"),
    "m3": ("Kubikmeter", "Kubikmeter", "Masc", "Kubikmeters"),
    "cm3": ("Kubikzentimeter", "Kubikzentimeter", "Masc", "Kubikzentimeters"),
    "°c": ("Grad Celsius", "Grad Celsius", "Neut", "Grad Celsius"),
    "°f": ("Grad Fahrenheit", "Grad Fahrenheit", "Neut", "Grad Fahrenheit"),
    "w": ("Watt", "Watt", "Neut", "Watt"),
    "kw": ("Kilowatt", "Kilowatt", "Neut", "Kilowatt"),
    "mw": ("Megawatt", "Megawatt", "Neut", "Megawatt"),
    "kwh": ("Kilowattstunde", "Kilowattstunden", "Fem", "Kilowattstunde"),
}
_MINOR = {
    "€": ("Cent", "Cent"), "eur": ("Cent", "Cent"), "$": ("Cent", "Cent"), "usd": ("Cent", "Cent"),
    "£": ("Penny", "Pence"), "gbp": ("Penny", "Pence"), "zł": ("Grosz", "Groszy"), "pln": ("Grosz", "Groszy"), "chf": ("Rappen", "Rappen"),
}
_MONTHS = ("", "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember")
_DATIVE_DATE_WORDS = {
    "am", "an", "dem", "den", "des", "vom", "zum", "beim", "im", "seit", "ab", "bis", "einem", "diesem", "jedem", "jeden",
    "montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonnabend", "sonntag",
}


class GermanAdapter(LanguageAdapter):
    code = "de"
    name = "Deutsch"

    def __init__(self) -> None:
        self._num2words = None
        try:
            from num2words import num2words
            self._num2words = num2words
        except Exception:
            pass
        self.morphology: MorphologyBackend = GermanMorphology(os.environ.get("NUMBER_NORMALIZER_URALIC_HOME"))

    @staticmethod
    def _fallback_cardinal(value: int) -> str:
        small = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"]
        tens = {20: "zwanzig", 30: "dreißig", 40: "vierzig", 50: "fünfzig", 60: "sechzig", 70: "siebzig", 80: "achtzig", 90: "neunzig"}
        if value < 0:
            return "minus " + GermanAdapter._fallback_cardinal(-value)
        if value < 20:
            return small[value]
        if value < 100:
            base, remainder = divmod(value, 10)
            unit = "ein" if remainder == 1 else small[remainder]
            return (unit + "und" if remainder else "") + tens[base * 10]
        if value < 1000:
            base, remainder = divmod(value, 100)
            prefix = "einhundert" if base == 1 else small[base] + "hundert"
            return prefix + (GermanAdapter._fallback_cardinal(remainder) if remainder else "")
        if value < 1_000_000:
            base, remainder = divmod(value, 1000)
            prefix = "eintausend" if base == 1 else GermanAdapter._fallback_cardinal(base) + "tausend"
            return prefix + (GermanAdapter._fallback_cardinal(remainder) if remainder else "")
        return str(value)

    def _cardinal(self, value: int) -> str:
        if self._num2words:
            try:
                return self._num2words(value, lang="de")
            except Exception:
                pass
        return self._fallback_cardinal(value)

    def _ordinal_base(self, value: int) -> str:
        if self._num2words:
            try:
                word = self._num2words(value, to="ordinal", lang="de")
                if word and " " not in word:
                    return word.lower()
            except Exception:
                pass
        special = {
            1: "erste", 2: "zweite", 3: "dritte", 4: "vierte", 5: "fünfte", 6: "sechste",
            7: "siebte", 8: "achte", 9: "neunte", 10: "zehnte", 11: "elfte", 12: "zwölfte",
            13: "dreizehnte", 14: "vierzehnte", 15: "fünfzehnte", 16: "sechzehnte", 17: "siebzehnte",
            18: "achtzehnte", 19: "neunzehnte", 20: "zwanzigste", 30: "dreißigste", 40: "vierzigste",
            50: "fünfzigste", 60: "sechzigste", 70: "siebzigste", 80: "achtzigste", 90: "neunzigste",
            100: "hundertste", 200: "zweihundertste", 300: "dreihundertste", 400: "vierhundertste",
            500: "fünfhundertste", 600: "sechshundertste", 700: "siebenhundertste", 800: "achthundertste",
            900: "neunhundertste", 1000: "tausendste",
        }
        if value in special:
            return special[value]
        if value < 100:
            return self._cardinal(value) + "ste"
        if value < 1000:
            hundreds, remainder = divmod(value, 100)
            prefix = "einhundert" if hundreds == 1 else self._cardinal(hundreds) + "hundert"
            return prefix + (self._ordinal_base(remainder) if remainder else "ste")
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = "eintausend" if thousands == 1 else self._cardinal(thousands) + "tausend"
            return prefix + (self._ordinal_base(remainder) if remainder else "ste")
        return self._cardinal(value) + "ste"

    @staticmethod
    def _normalize_case(value: str) -> str:
        return value if value in {"nom", "gen", "dat", "acc"} else "nom"

    @staticmethod
    def _normalize_gender(value: str | None) -> str:
        return value if value in {"Masc", "Fem", "Neut"} else "Masc"

    @staticmethod
    def _normalize_number(value: str | None) -> str:
        if not value:
            return "Sing"
        return "Plur" if value.lower() in {"pl", "plur", "plural"} else "Sing"

    @staticmethod
    def _declension_ending(request: GrammaticalRequest) -> str:
        case = GermanAdapter._normalize_case(request.grammatical_case)
        gender = GermanAdapter._normalize_gender(request.gender)
        number = GermanAdapter._normalize_number(request.grammatical_number)
        declension = str(request.features.get("declension", "strong"))
        declension = declension if declension in {"strong", "weak", "mixed"} else "strong"
        tables = {
            "strong": {
                "nom": {"Masc": "er", "Fem": "e", "Neut": "es", "Plur": "e"},
                "gen": {"Masc": "en", "Fem": "er", "Neut": "en", "Plur": "er"},
                "dat": {"Masc": "em", "Fem": "er", "Neut": "em", "Plur": "en"},
                "acc": {"Masc": "en", "Fem": "e", "Neut": "es", "Plur": "e"},
            },
            "weak": {
                "nom": {"Masc": "e", "Fem": "e", "Neut": "e", "Plur": "en"},
                "gen": {"Masc": "en", "Fem": "en", "Neut": "en", "Plur": "en"},
                "dat": {"Masc": "en", "Fem": "en", "Neut": "en", "Plur": "en"},
                "acc": {"Masc": "en", "Fem": "e", "Neut": "e", "Plur": "en"},
            },
            "mixed": {
                "nom": {"Masc": "er", "Fem": "e", "Neut": "es", "Plur": "e"},
                "gen": {"Masc": "en", "Fem": "en", "Neut": "en", "Plur": "en"},
                "dat": {"Masc": "en", "Fem": "en", "Neut": "en", "Plur": "en"},
                "acc": {"Masc": "en", "Fem": "e", "Neut": "es", "Plur": "e"},
            },
        }
        return tables[declension][case][number if number == "Plur" else gender]

    def _gender_is_required(self, request: GrammaticalRequest) -> bool:
        if request.gender or self._normalize_number(request.grammatical_number) == "Plur":
            return False
        case = self._normalize_case(request.grammatical_case)
        declension = str(request.features.get("declension", "strong"))
        declension = declension if declension in {"strong", "weak", "mixed"} else "strong"
        endings = {
            self._declension_ending(GrammaticalRequest("de", "ordinal", case, gender, request.grammatical_number, features={"declension": declension}))
            for gender in ("Masc", "Fem", "Neut")
        }
        return len(endings) > 1

    def _ordinal(self, value: int, request: GrammaticalRequest) -> str | None:
        if self._gender_is_required(request):
            return None
        base = self._ordinal_base(value)
        if self.morphology:
            generated = self.morphology.inflect(base, request)
            if generated:
                return generated
        stem = base[:-1] if base.endswith("e") else base
        return stem + self._declension_ending(request)

    def _one_before_noun(self, request: GrammaticalRequest) -> str | None:
        if not request.features.get("governor"):
            return None
        case = self._normalize_case(request.grammatical_case)
        gender = request.gender
        if gender not in {"Masc", "Fem", "Neut"}:
            return None
        forms = {
            "nom": {"Masc": "ein", "Fem": "eine", "Neut": "ein"},
            "gen": {"Masc": "eines", "Fem": "einer", "Neut": "eines"},
            "dat": {"Masc": "einem", "Fem": "einer", "Neut": "einem"},
            "acc": {"Masc": "einen", "Fem": "eine", "Neut": "ein"},
        }
        return forms[case][gender]

    def render_number(self, value: int, request: GrammaticalRequest) -> str:
        if request.number_type == "ordinal":
            return self._ordinal(value, request)
        if value == 1:
            return self._one_before_noun(request) or "eins"
        return self._cardinal(value)

    def _decimal_words(self, span: NumericSpan) -> str:
        fraction = str(span.metadata.get("fraction_text") or "0")
        sign = "minus " if span.value < 0 else ""
        return f"{sign}{self._cardinal(abs(int(span.value)))} Komma {' '.join(self._cardinal(int(digit)) for digit in fraction)}"

    @staticmethod
    def _quantity_request(request: GrammaticalRequest) -> GrammaticalRequest:
        if request.source in {"stanza_nominal_features", "german_morphology_noun_features"} and request.grammatical_case == "gen":
            return replace(request, grammatical_case="nom")
        return request

    def _quantity(self, amount: int, noun: str, gender: str, request: GrammaticalRequest) -> str:
        if abs(amount) != 1:
            return self._cardinal(amount)
        singular = GrammaticalRequest("de", "cardinal", request.grammatical_case, gender, "Sing", request.context,
                                      request.confidence, request.source, {"governor": noun})
        return self._one_before_noun(singular) or "eins"

    def _year(self, year: int) -> str:
        if 1100 <= year <= 1999 and self._num2words:
            return self._num2words(year, to="year", lang="de")
        return self._cardinal(year)

    def render_year_range(self, metadata: dict) -> str:
        return " bis ".join(self._year(year) for year in metadata["parts"])

    def _convert_currency(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        value = span.value
        request = self._quantity_request(request)
        currency = str(span.metadata.get("currency", "€")).lower()
        forms = _CURRENCIES.get(currency)
        if not forms:
            words = self._cardinal(int(value)) if value == value.to_integral_value() else self._decimal_words(span)
            return words if span.metadata.get("word") else f"{words} {currency}"
        singular, plural, gender, genitive = forms

        def noun(amount) -> str:
            if abs(amount) != 1:
                return plural
            return genitive if request.grammatical_case == "gen" else singular

        if span.metadata.get("word"):
            return self._quantity(int(value), singular, gender, request)
        if value == value.to_integral_value():
            amount = int(value)
            return f"{self._quantity(amount, singular, gender, request)} {noun(amount)}"
        digits = str(span.metadata.get("fraction_text") or "")
        minor = _MINOR.get(currency)
        if minor and len(digits) <= 2:
            absolute = abs(value)
            whole = int(absolute)
            part = int((absolute - whole) * 100)
            minor_name = minor[0] if part == 1 else minor[1]
            part_words = "ein" if part == 1 else self._cardinal(part)
            if whole:
                result = f"{self._quantity(whole, singular, gender, request)} {noun(whole)}"
                if part:
                    result = f"{result} und {part_words} {minor_name}"
            else:
                result = f"{part_words} {minor_name}"
            return f"minus {result}" if value < 0 else result
        return f"{self._decimal_words(span)} {plural}"

    def _convert_date(self, span: NumericSpan) -> str:
        day, month, year = (int(span.metadata[key]) for key in ("day", "month", "year"))
        if year < 100:
            year += 2000 if year < 50 else 1900
        previous = span.metadata.get("previous", [])
        before = previous[-1] if previous else ""
        ending = "n" if before in _DATIVE_DATE_WORDS else "" if before in {"der", "die", "das"} else "r"
        return f"{self._ordinal_base(day)}{ending} {_MONTHS[month]} {self._year(year)}"

    def _convert_time(self, span: NumericSpan) -> str:
        hour, minute = int(span.metadata["hour"]), int(span.metadata["minute"])
        result = f"{'ein' if hour == 1 else self._cardinal(hour)} Uhr"
        return f"{result} {self._cardinal(minute)}" if minute else result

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
            return self._year(int(value))
        if span.kind in {"number", "ordinal"}:
            return self.render_number(int(value), request) or span.raw
        if span.kind == "decimal":
            return self._decimal_words(span)
        if span.kind == "percentage":
            words = self._cardinal(int(value)) if value == value.to_integral_value() else self._decimal_words(span)
            return f"{words} Prozent"
        if span.kind == "currency":
            return self._convert_currency(span, request)
        if span.kind == "measurement":
            forms = _UNITS.get(str(span.metadata.get("unit", "")))
            if not forms:
                return span.raw
            singular, plural, gender, genitive = forms
            request = self._quantity_request(request)
            if value != value.to_integral_value():
                return f"{self._decimal_words(span)} {plural}"
            amount = int(value)
            name = plural if abs(amount) != 1 else genitive if request.grammatical_case == "gen" else singular
            return f"{self._quantity(amount, singular, gender, request)} {name}"
        return span.raw

    def convert_code(self, value: str) -> str:
        result = []
        for part in re.findall(r"[A-Za-zÄÖÜäöüß]+|\d+", value):
            if not part.isdigit():
                result.extend(list(part))
            else:
                result.extend(self._cardinal(int(char)) for char in part)
        return " ".join(result)

    def diagnostics(self) -> dict:
        return self.morphology.diagnostics() if self.morphology else {"backend": "rule_based_fallback"}
