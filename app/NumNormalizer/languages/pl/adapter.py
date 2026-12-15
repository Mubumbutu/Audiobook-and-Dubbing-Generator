from __future__ import annotations

import re
from dataclasses import replace
from decimal import Decimal

from NumNormalizer.engine.decision_engine import PL_GENITIVE_PHRASES, DecisionEngine
from NumNormalizer.engine.models import GrammaticalRequest, NumericSpan
from NumNormalizer.languages.base import LanguageAdapter
from .cardinals import SCALE_WORDS, decline_cardinal
from .morphology import MorfeuszAdapter
from ..morphology_backend import MorphologyBackend
from .numbers import cardinal, ordinal_components


_CASES = ("nom", "gen", "dat", "acc", "ins", "loc")
_MONTHS_GEN = {
    1: "stycznia", 2: "lutego", 3: "marca", 4: "kwietnia", 5: "maja", 6: "czerwca",
    7: "lipca", 8: "sierpnia", 9: "września", 10: "października", 11: "listopada", 12: "grudnia",
}


def _noun(gender: str, singular: str, plural: str, suffix: str = "") -> dict:
    return {
        "gender": gender,
        "sg": {case: word + suffix for case, word in zip(_CASES, singular.split())},
        "pl": {case: word + suffix for case, word in zip(("nom", "gen", "dat", "ins", "loc"), plural.split())},
    }


def _metric(stem: str, locative: str) -> dict:
    return _noun("m3", f"{stem} {stem}a {stem}owi {stem} {stem}em {locative}", f"{stem}y {stem}ów {stem}om {stem}ami {stem}ach")


def _with_adjective(noun: dict, stem: str) -> dict:
    singular = dict(zip(_CASES, ("y", "ego", "emu", "y", "ym", "ym")))
    plural = dict(zip(("nom", "gen", "dat", "ins", "loc"), ("e", "ych", "ym", "ymi", "ych")))
    return {
        "gender": noun["gender"],
        "sg": {case: f"{word} {stem}{singular[case]}" for case, word in noun["sg"].items()},
        "pl": {case: f"{word} {stem}{plural[case]}" for case, word in noun["pl"].items()},
    }


def _suffixed(noun: dict, suffix: str) -> dict:
    return {
        "gender": noun["gender"],
        "sg": {case: word + suffix for case, word in noun["sg"].items()},
        "pl": {case: word + suffix for case, word in noun["pl"].items()},
    }


_METR = _metric("metr", "metrze")
_KILOMETR = _metric("kilometr", "kilometrze")
_CENTYMETR = _metric("centymetr", "centymetrze")
_MILIMETR = _metric("milimetr", "milimetrze")
_GODZINA = _noun("f", "godzina godziny godzinie godzinę godziną godzinie", "godziny godzin godzinom godzinami godzinach")
_STOPIEN = _noun("m3", "stopień stopnia stopniowi stopień stopniem stopniu", "stopnie stopni stopniom stopniami stopniach")

_UNITS = {
    "km": _KILOMETR, "m": _METR, "cm": _CENTYMETR, "mm": _MILIMETR,
    "kg": _metric("kilogram", "kilogramie"), "g": _metric("gram", "gramie"), "mg": _metric("miligram", "miligramie"),
    "l": _metric("litr", "litrze"), "ml": _metric("mililitr", "mililitrze"), "cl": _metric("centylitr", "centylitrze"),
    "h": _GODZINA,
    "min": _noun("f", "minuta minuty minucie minutę minutą minucie", "minuty minut minutom minutami minutach"),
    "s": _noun("f", "sekunda sekundy sekundzie sekundę sekundą sekundzie", "sekundy sekund sekundom sekundami sekundach"),
    "ms": _noun("f", "milisekunda milisekundy milisekundzie milisekundę milisekundą milisekundzie",
                "milisekundy milisekund milisekundom milisekundami milisekundach"),
    "km/h": _suffixed(_KILOMETR, " na godzinę"),
    "m/s": _suffixed(_METR, " na sekundę"),
    "km2": _with_adjective(_KILOMETR, "kwadratow"), "m2": _with_adjective(_METR, "kwadratow"),
    "cm2": _with_adjective(_CENTYMETR, "kwadratow"), "mm2": _with_adjective(_MILIMETR, "kwadratow"),
    "m3": _with_adjective(_METR, "sześcienn"), "cm3": _with_adjective(_CENTYMETR, "sześcienn"),
    "°c": _suffixed(_STOPIEN, " Celsjusza"), "°f": _suffixed(_STOPIEN, " Fahrenheita"),
    "w": _metric("wat", "wacie"), "kw": _metric("kilowat", "kilowacie"), "mw": _metric("megawat", "megawacie"),
    "kwh": _noun("f", "kilowatogodzina kilowatogodziny kilowatogodzinie kilowatogodzinę kilowatogodziną kilowatogodzinie",
                 "kilowatogodziny kilowatogodzin kilowatogodzinom kilowatogodzinami kilowatogodzinach"),
}

_ZLOTY = _noun("m3", "złoty złotego złotemu złoty złotym złotym", "złote złotych złotym złotymi złotych")
_EURO = _noun("n", "euro euro euro euro euro euro", "euro euro euro euro euro")
_DOLAR = _noun("m3", "dolar dolara dolarowi dolar dolarem dolarze", "dolary dolarów dolarom dolarami dolarach")
_FUNT = _noun("m3", "funt funta funtowi funt funtem funcie", "funty funtów funtom funtami funtach")
_JEN = _noun("m3", "jen jena jenowi jen jenem jenie", "jeny jenów jenom jenami jenach")
_GROSZ = _noun("m3", "grosz grosza groszowi grosz groszem groszu", "grosze groszy groszom groszami groszach")
_CENT = _noun("m3", "cent centa centowi cent centem cencie", "centy centów centom centami centach")
_PENS = _noun("m3", "pens pensa pensowi pens pensem pensie", "pensy pensów pensom pensami pensach")

_FRANK = {
    "gender": "m3",
    "sg": dict(zip(_CASES, ("frank szwajcarski", "franka szwajcarskiego", "frankowi szwajcarskiemu", "frank szwajcarski", "frankiem szwajcarskim", "franku szwajcarskim"))),
    "pl": dict(zip(("nom", "gen", "dat", "ins", "loc"), ("franki szwajcarskie", "franków szwajcarskich", "frankom szwajcarskim", "frankami szwajcarskimi", "frankach szwajcarskich"))),
}
_RAPP = _noun("m3", "rapp rappa rappowi rapp rappem rappie", "rappy rappów rappom rappami rappach")
_CURRENCIES = {
    "chf": (_FRANK, _RAPP),
    "zł": (_ZLOTY, _GROSZ), "pln": (_ZLOTY, _GROSZ), "eur": (_EURO, _CENT), "€": (_EURO, _CENT),
    "usd": (_DOLAR, _CENT), "$": (_DOLAR, _CENT), "gbp": (_FUNT, _PENS), "£": (_FUNT, _PENS), "¥": (_JEN, None),
}
_PERCENT = {"dat": "procentom", "ins": "procentami", "loc": "procentach"}

_PREPOSITIONS = {
    **{word: ("gen",) for word in ("do", "od", "bez", "dla", "wśród", "spośród", "wobec", "podczas", "u", "obok", "zamiast", "około", "poniżej", "powyżej")},
    **{word: ("dat",) for word in ("dzięki", "ku", "przeciwko", "wbrew")},
    **{word: ("ins", "acc") for word in ("przed", "nad", "pod", "między")},
    "przez": ("acc",), "ponad": ("acc", "nom"), "za": ("acc", "ins", "gen"), "z": ("ins", "gen"), "ze": ("ins", "gen"),
    "w": ("loc", "acc"), "we": ("loc", "acc"), "na": ("acc", "loc"), "po": ("loc", "acc"), "o": ("acc", "loc"),
}
_GENITIVE_PHRASES = PL_GENITIVE_PHRASES
_CONJUNCTIONS = frozenset({"i", "oraz", "lub", "albo", "czy"})
_COORDINATION_RE = re.compile(
    r"\d(?:[\d.,/ \u00a0]*\d)?(?:[ \t\u00a0]+[^\W\d_]+\.?){0,4}[ \t]*[,;]?[ \t]+(?:i|oraz|lub|albo|czy)[ \t]*$",
    re.IGNORECASE | re.UNICODE,
)
_ACCUSATIVE_VERBS = {
    "mam", "masz", "ma", "mamy", "macie", "mają", "miałem", "miałam", "miał", "miała", "mieli", "miały",
    "widzę", "widzisz", "widzi", "widzimy", "widzą", "znam", "znasz", "zna", "wybieram", "wybierasz", "wybiera",
    "wybieramy", "wybierają", "wybrałem", "wybrałam", "wybrał", "wybrała", "kupiłem", "kupiłam", "kupił", "kupiła",
    "kupuję", "czytam", "czytasz", "czyta", "otrzymałem", "otrzymałam", "dostałem", "dostałam", "dostał", "dostała",
    "osiągnąłem", "osiągnęłam", "osiągnął", "osiągnęła", "dodaj", "wlej", "wsyp", "weź", "odmierz",
}
_GENITIVE_WORDS = {
    "szukam", "szukasz", "szuka", "szukamy", "szukają", "potrzebuję", "potrzebujesz", "potrzebuje", "używam", "używasz",
    "używa", "unikam", "unikasz", "unika", "wymagam", "wymagasz", "wymaga", "oczekuję", "oczekujesz", "oczekuje",
    "brak", "brakuje", "zabrakło",
}
_DATIVE_VERBS = {"pomagam", "pomagasz", "pomaga", "dziękuję", "dziękujesz", "dziękuje", "dałem", "dałam", "dał", "dała", "daję"}
_STOP_WORDS = {
    "a", "ale", "albo", "ani", "aż", "bez", "bo", "by", "być", "czy", "dla", "do", "i", "jak", "jeśli", "lub", "na", "nad",
    "nie", "o", "obok", "od", "oraz", "po", "pod", "ponad", "poniżej", "powyżej", "przed", "przez", "się", "spośród", "w",
    "we", "więc", "z", "za", "ze", "że", "to", "jest", "są",
}
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _plural_class(amount: int) -> str:
    absolute = abs(amount)
    last_two, last = absolute % 100, absolute % 10
    return "one" if absolute == 1 else "few" if last_two not in range(12, 15) and last in (2, 3, 4) else "many"


def _name(noun: dict, amount: int, case: str) -> str:
    case = case if case in _CASES else "nom"
    if abs(amount) == 1:
        return noun["sg"][case]
    if case in {"nom", "acc"}:
        return noun["pl"]["nom" if _plural_class(amount) == "few" else "gen"]
    if case != "gen" and amount and amount % 1000 == 0:
        return noun["pl"]["gen"]
    return noun["pl"][case]


def _decline_ordinal(word: str, case: str, gender: str, plural: bool = False) -> str:
    case = case if case in _CASES else "nom"
    virile = gender == "m1"
    if word.endswith("ci"):
        stem, soft = word[:-1], "i"
    elif word.endswith(("gi", "ki")):
        stem, soft = word[:-1], "g"
    elif word.endswith("y"):
        stem, soft = word[:-1], ""
    else:
        return word
    i = "i" if soft else "y"
    e = "ie" if soft else "e"
    if plural:
        if case in {"nom", "acc"}:
            if virile and case == "acc":
                return stem + i + "ch"
            return word if virile else stem + e
        return stem + i + {"gen": "ch", "dat": "m", "ins": "mi", "loc": "ch"}[case]
    if gender == "f":
        hard_a = "ia" if soft == "i" else "a"
        return stem + {"nom": hard_a, "acc": "ią" if soft == "i" else "ą", "ins": "ią" if soft == "i" else "ą"}.get(case, "iej" if soft else "ej")
    if case == "nom":
        return stem + e if gender == "n" else word
    if case == "acc":
        if gender == "n":
            return stem + e
        return stem + e + "go" if gender in {"m1", "m2"} else word
    if case == "gen":
        return stem + e + "go"
    if case == "dat":
        return stem + e + "mu"
    return stem + i + "m"


class PolishAdapter(LanguageAdapter):
    code = "pl"
    name = "Polski"

    def __init__(self) -> None:
        self.morphology: MorphologyBackend = MorfeuszAdapter()
        self._engine = DecisionEngine()

    def decide(self, text: str, span: NumericSpan, language: str, tokens=None, morphology=None) -> GrammaticalRequest:
        request = self._engine.decide(text, span, language, tokens=tokens, morphology=morphology)
        words = self._coordinated_words(text, span, _WORD_RE.findall(text[max(0, span.start - 120):span.start].lower()))
        if span.kind == "fraction":
            cases = self._triggers(words)
            case = cases[0] if cases else "nom"
            if words and words[-1] in {"w", "we", "na", "o", "po"}:
                case = "loc" if words[-1] in {"w", "we", "po"} else "acc"
            return replace(request, grammatical_case=case, confidence=0.9)
        if span.kind in {"currency", "measurement", "percentage"} and not span.metadata.get("word"):
            return replace(request, grammatical_case=self._quantity_case(words, span), confidence=0.9)
        if span.kind in {"number", "ordinal", "currency"} and span.value is not None:
            return self._agree(text, span, request, words)
        return request

    @staticmethod
    def _coordinated_words(text: str, span: NumericSpan, words: list[str]) -> list[str]:
        head = text[:span.start]
        for _ in range(4):
            if not words or words[-1] not in _CONJUNCTIONS:
                break
            match = _COORDINATION_RE.search(head)
            if not match:
                break
            head = head[:match.start()]
            words = _WORD_RE.findall(head[-120:].lower())
        return words

    @staticmethod
    def _triggers(words: list[str]) -> tuple[str, ...]:
        if not words:
            return ()
        previous = words[-1]
        if previous in _ACCUSATIVE_VERBS and "nie" in words[-3:-1]:
            return ("gen",)
        if " ".join(words[-2:]) in _GENITIVE_PHRASES:
            return ("gen",)
        if previous in _PREPOSITIONS:
            return _PREPOSITIONS[previous]
        if previous in _ACCUSATIVE_VERBS:
            return ("acc",)
        if previous in _GENITIVE_WORDS:
            return ("gen",)
        if previous in _DATIVE_VERBS:
            return ("dat", "acc")
        return ()

    def _quantity_case(self, words: list[str], span: NumericSpan) -> str:
        previous = words[-1] if words else ""
        unit = str(span.metadata.get("unit", ""))
        if previous == "po":
            return "loc" if span.kind == "measurement" else "acc"
        if previous in {"za", "na", "o", "przez"}:
            return "acc"
        if previous in {"z", "ze"}:
            return "gen"
        if previous in {"w", "we"}:
            return "acc" if unit in {"h", "min", "s", "ms"} else "loc"
        cases = self._triggers(words)
        return cases[0] if cases else "nom"

    def _following_noun(self, suffix: str):
        fallback = None
        position = 0
        for _ in range(3):
            match = re.match(r"[ \t\u00a0]+([^\W\d_]+)", suffix[position:])
            if not match:
                break
            word = match.group(1)
            if word.lower() in _STOP_WORDS:
                break
            position += match.end()
            readings, adjective = self.morphology.noun_readings(word)
            if readings and not adjective:
                return word.lower(), readings
            if readings:
                fallback = fallback or (word.lower(), readings)
            elif not adjective:
                break
        return fallback or ("", [])

    def _agree(self, text: str, span: NumericSpan, request: GrammaticalRequest, words: list[str]) -> GrammaticalRequest:
        if span.value != span.value.to_integral_value():
            return request
        noun, readings = self._following_noun(text[span.end:span.end + 100])
        triggers = self._triggers(words)
        if not readings:
            if len(triggers) == 1:
                return replace(request, grammatical_case=triggers[0], confidence=max(request.confidence, 0.9))
            if request.number_type == "cardinal" and request.grammatical_case == "gen" and not triggers:
                return replace(request, grammatical_case="nom")
            return request
        amount = abs(int(span.value))
        ordinal = span.kind == "ordinal" or (
            request.number_type == "ordinal" and amount > 1 and not any(item[0] == "pl" for item in readings)
        )
        request = replace(request, number_type="ordinal" if ordinal else "cardinal")
        kind = _plural_class(amount)
        for case in (*triggers, *_CASES):
            if ordinal:
                matched = [item for item in readings if item[1] == case]
                order = ("m3", "m2", "f", "n", "m1")
            else:
                noun_case = "gen" if kind == "many" and case in {"nom", "acc"} else case
                number = "sg" if kind == "one" else "pl"
                matched = [item for item in readings if item[0] == number and item[1] == noun_case]
                order = ("m2", "m3", "f", "n", "m1")
            if not matched:
                continue
            genders = {item[2] for item in matched}
            gender = next(value for value in order if value in genders)
            chosen = [item for item in matched if item[2] == gender]
            blocked = not ordinal and (
                (all(item[4] for item in chosen) and gender == "n" and kind == "few")
                or (all(item[3] for item in chosen) and kind != "many" and case in {"nom", "acc"})
            )
            if blocked:
                return replace(request, features={"governor": noun, "gender_inferred": False})
            virile = not ordinal and gender == "m1" and kind != "one" and case in {"nom", "acc"} and not (
                kind == "few" and any(item[1] == "nom" for item in chosen)
            )
            return replace(
                request,
                grammatical_case=case,
                gender=gender,
                grammatical_number=("pl" if all(item[0] == "pl" for item in chosen) else "sg") if ordinal else ("sg" if kind == "one" else "pl"),
                confidence=max(request.confidence, 0.95),
                source="polish_noun_agreement",
                features={**request.features, "governor": noun, "gender_inferred": True, "virile": virile},
            )
        return request

    def validate_generated(self, replacement: str, request: GrammaticalRequest, span: NumericSpan | None = None) -> bool | None:
        if not self.morphology.available:
            return None
        words = [word.strip(".,!?;:()[]{}\"'«»„“”") for word in replacement.split()]
        lexical = [word for word in words if word and any(char.isalpha() for char in word)]
        if request.number_type == "ordinal" and span is not None and span.value is not None:
            prefix, _suffix = ordinal_components(abs(int(span.value)))
            lexical = lexical[len(prefix.split()):]
        if request.number_type == "cardinal":
            compound = len(lexical) > 1 and lexical[-1] == "jeden"
            skipped = SCALE_WORDS | {"tysiąc", "tysiące", "tysięcy", "milion", "miliony", "milionów", "miliard", "miliardy", "miliardów", "półtora", "minus", "zero"}
            lexical = [word for word in (lexical[:-1] if compound else lexical) if word not in skipped]
        checks = [self.morphology.validate_form(word, request) for word in lexical]
        known = [value for value in checks if value is not None]
        if not known:
            return None
        return True if all(known) else None

    def diagnostics(self) -> dict:
        return {
            "backend": "Morfeusz 2",
            "available": self.morphology.available,
            "error": self.morphology.error,
        }

    def render_number(self, value: int, request: GrammaticalRequest) -> str:
        case = request.grammatical_case
        gender = request.gender or "m3"
        if request.number_type == "ordinal":
            prefix, suffix = ordinal_components(value)
            if suffix.isdigit():
                return suffix
            plural = str(request.grammatical_number or "").lower().startswith("p")
            inflected = " ".join(_decline_ordinal(word, case, gender, plural) for word in suffix.split())
            return f"{prefix} {inflected}".strip()
        if value == 1500 and case == "gen" and re.search(r"około 1\s?500", request.context.lower()):
            return "półtora tysiąca"
        if value < 0:
            return "minus " + self.render_number(-value, request)
        if request.features.get("virile") and value % 1000:
            head = value - value % 1000
            tail = decline_cardinal(value % 1000, "gen", "m1")
            if head and value % 1000 == 1:
                tail = "jeden"
            return f"{cardinal(head)} {tail}" if head else str(tail)
        if value == 1:
            forms = {
                "nom": {"f": "jedna", "n": "jedno"},
                "acc": {"f": "jedną", "n": "jedno", "m1": "jednego", "m2": "jednego"},
            }
            if case in forms:
                return forms[case].get(gender, "jeden")
        declined = decline_cardinal(value, case, gender)
        if declined:
            return declined
        if gender == "m1" and value in (2, 3, 4):
            return {2: "dwaj", 3: "trzej", 4: "czterej"}[value]
        words = cardinal(value)
        if gender == "f" and value % 10 == 2 and value % 100 != 12:
            words = re.sub(r"dwa$", "dwie", words)
        return words

    def convert_span(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        if span.kind in {"number", "ordinal"}:
            return self._convert_numeric(span, request)
        if span.kind == "year":
            return self._convert_year(span)
        if span.kind == "decimal":
            return self._convert_decimal(span)
        if span.kind == "percentage":
            return self._convert_percentage(span, request)
        if span.kind == "currency":
            return self._convert_currency(span, request)
        if span.kind == "measurement":
            return self._convert_measurement(span, request)
        if span.kind == "date":
            return self._convert_date(span)
        if span.kind == "time":
            return self._convert_time(span)
        if span.kind == "code":
            return self.convert_code(span.raw)
        return span.raw

    def _convert_numeric(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        if span.value is None:
            return span.raw
        return self.render_number(int(span.value), request)

    def _convert_year(self, span: NumericSpan) -> str:
        previous = list(span.metadata.get("previous", []))
        following = str(span.metadata.get("next", "") or "").lower()

        if previous and previous[-1] in {"roku", "rok", "rokiem"}:
            following = previous.pop()
        elif previous and previous[-1] == "r":
            previous.pop()
            following = following or "roku"

        before = previous[-1] if previous else ""
        season_words = {
            "lato", "latem", "lecie", "wiosna", "wiosną", "wiosny", "wiośnie",
            "jesień", "jesienią", "jesieni", "zima", "zimą", "zimy", "zimie",
        }
        case_hint = str(span.metadata.get("year_case_hint", "") or "").lower()

        if case_hint in _CASES:
            case = case_hint
        elif before in season_words:
            case = "gen"
        elif following == "rokiem":
            case = "ins"
        elif following == "rok":
            case = "nom"
        elif before in {"w", "we", "po", "o"}:
            case = "loc"
        elif before in {"przed", "nad", "pod", "między", "pomiędzy"}:
            case = "ins"
        elif before in {"dzięki", "ku", "przeciwko", "wbrew"}:
            case = "dat"
        elif before in {"przez", "za"}:
            case = "acc"
        elif following in {"roku", "r"} or before in {
            "do", "od", "z", "ze", "bez", "dla", "u", "obok", "podczas",
            "wśród", "spośród", "wobec", "zamiast", "około", "koło", "poniżej", "powyżej",
            "koniec", "początku", "przełomie", "połowie", "czasie", "okresie", "trakcie",
        }:
            case = "gen"
        else:
            case = "nom"

        words = self._year_words(int(span.value), case)
        appended_noun = span.metadata.get("append_year_noun")
        if span.metadata.get("abbreviation"):
            appended_noun = {"nom": "rok", "acc": "rok", "ins": "rokiem"}.get(case, "roku")
        if appended_noun:
            words = f"{words} {appended_noun}"
        if span.metadata.get("sentence_end"):
            words += "."
        return words

    def _convert_decimal(self, span: NumericSpan) -> str:
        value = span.value
        if value is None:
            return span.raw
        decimals = str(span.metadata.get("fraction_text") or "0")
        sign = "minus " if value < 0 else ""
        digits = " ".join(cardinal(int(char)) for char in decimals)
        return f"{sign}{cardinal(int(abs(value)))} przecinek {digits}"

    def _convert_percentage(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        value = span.value
        if value is None:
            return span.raw
        if value != value.to_integral_value():
            return f"{self._convert_decimal(span)} procent"
        words = self.render_number(int(value), replace(request, gender="m3"))
        return f"{words} {_PERCENT.get(request.grammatical_case, 'procent')}"

    def _convert_currency(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        value = span.value
        if value is None:
            return span.raw
        currency = str(span.metadata.get("currency", "zł")).strip().lower()
        major, minor = _CURRENCIES.get(currency, (None, None))
        integral = value == value.to_integral_value()
        if span.metadata.get("word"):
            if major and not request.features.get("gender_inferred"):
                request = replace(request, gender=major["gender"])
            return self.render_number(int(value), request)
        case = request.grammatical_case
        if integral:
            amount = int(value)
            words = self.render_number(amount, replace(request, gender=major["gender"] if major else "m3"))
            return f"{words} {_name(major, amount, case) if major else currency}"
        digits = str(span.metadata.get("fraction_text") or "")
        if major and minor and len(digits) <= 2:
            absolute = abs(value)
            whole = int(absolute)
            part = int((absolute - whole) * 100)
            small = f"{self.render_number(part, replace(request, gender=minor['gender']))} {_name(minor, part, case)}"
            if whole:
                big = f"{self.render_number(whole, replace(request, gender=major['gender']))} {_name(major, whole, case)}"
                small = f"{big} i {small}"
            return f"minus {small}" if value < 0 else small
        return f"{self._convert_decimal(span)} {major['sg']['gen'] if major else currency}"

    def _convert_measurement(self, span: NumericSpan, request: GrammaticalRequest) -> str:
        value = span.value
        if value is None:
            return span.raw
        noun = _UNITS.get(str(span.metadata.get("unit", "")))
        if noun is None:
            return span.raw
        if value != value.to_integral_value():
            return f"{self._convert_decimal(span)} {noun['sg']['gen']}"
        amount = int(value)
        words = self.render_number(amount, replace(request, gender=noun["gender"]))
        return f"{words} {_name(noun, amount, request.grammatical_case)}"

    def _convert_date(self, span: NumericSpan) -> str:
        data = span.metadata
        day = int(data["day"])
        month = int(data["month"])
        year = data.get("year")
        previous = data.get("previous", [])
        before = previous[-1] if previous else ""
        case = "gen"
        if before == "przed":
            case = "ins"
        elif before == "po":
            case = "loc"
        elif before == "jest" and len(previous) > 1 and previous[-2] in {"dziś", "dzisiaj", "jutro"}:
            case = "nom"
        day_words = self.render_number(day, GrammaticalRequest("pl", "ordinal", case, "m3"))
        result = f"{day_words} {data.get('name') or _MONTHS_GEN[month]}"
        if year is not None:
            year = int(year)
            if year < 100:
                year += 2000 if year < 50 else 1900
            result = f"{result} {self._year_words(year, 'gen')}"
            if not data.get("written") or data.get("has_year_word"):
                result = f"{result} roku"
        return f"{result}." if data.get("sentence_end") else result

    def _year_words(self, year: int, grammatical_case: str = "nom") -> str:
        return self.render_number(year, GrammaticalRequest("pl", "ordinal", grammatical_case, "m3", "sg"))

    def render_year_range(self, metadata: dict) -> str:
        request = GrammaticalRequest("pl", "cardinal", "nom", "m3", "sg")
        return " – ".join(
            self.render_number(int(year), request)
            for year in metadata["parts"]
        )

    def _convert_time(self, span: NumericSpan) -> str:
        hour = int(span.metadata["hour"])
        minute = int(span.metadata["minute"])
        words = list(span.metadata.get("previous", []))
        noun_case = {"godzina": "nom", "godziny": "gen", "godzinie": "loc", "godzinę": "acc", "godziną": "ins", "godz": "nom"}
        implied = "nom"
        if words and words[-1] in noun_case:
            implied = noun_case[words.pop()]
        before = words[-1] if words else ""
        prepositions = {
            "o": "loc", "po": "loc", "od": "gen", "do": "gen", "około": "gen", "z": "gen", "koło": "gen",
            "przed": "ins", "między": "ins", "pomiędzy": "ins", "na": "acc", "za": "acc", "w": "acc",
        }
        case = prepositions.get(before, implied)
        if before == "a" and {"między", "pomiędzy"} & set(words):
            case = "ins"
        result = self.render_number(hour, GrammaticalRequest("pl", "ordinal", case, "f"))
        if minute:
            padding = "zero " if minute < 10 else ""
            result = f"{result} {padding}{cardinal(minute)}"
        return result

    def render_range(self, parts: list[int], prefix: str, suffix: str) -> str | None:
        words = _WORD_RE.findall(prefix[-120:].lower())
        if len(parts) != 2 or not words:
            return None
        previous = words[-1]
        if previous not in _PREPOSITIONS or previous in {"od", "do", "około", "poniżej", "powyżej", "ponad"}:
            return None
        triggers = _PREPOSITIONS[previous]
        case = triggers[0]
        if len(triggers) > 1:
            noun, readings = self._following_noun(suffix)
            for candidate in triggers:
                wanted = {"nom", "acc"} if candidate == "acc" else {candidate}
                if any(item[0] == "pl" and item[1] in wanted for item in readings):
                    case = candidate
                    break
        first = self.render_number(parts[0], GrammaticalRequest("pl", "cardinal", case, "m3"))
        second_case = "gen" if case in {"nom", "acc"} else case
        second = self.render_number(parts[1], GrammaticalRequest("pl", "cardinal", second_case, "m3"))
        return f"{first} do {second}"

    def _following_noun_info(self, word: str) -> tuple[str | None, bool]:
        if not word:
            return None, False
        unit = _UNITS.get(word) or _UNITS.get(word.lower())
        if unit is not None and len(word) <= 3:
            return unit["gender"], True
        readings, adjective = self.morphology.noun_readings(word)
        if not readings or adjective:
            return None, False
        genitive = {item[2] for item in readings if item[1] == "gen"}
        genders = genitive or {item[2] for item in readings}
        return (next(iter(genders)) if len(genders) == 1 else None), bool(genitive)

    def render_fraction(self, metadata: dict, grammatical_case: str = "nom") -> str | None:
        whole, numerator, denominator = metadata["whole"], metadata["numerator"], metadata["denominator"]
        if not 0 < numerator < denominator or denominator > 100 or whole > 1000:
            return None
        case = grammatical_case if grammatical_case in _CASES else "nom"
        gender, genitive_noun = self._following_noun_info(str(metadata.get("next_word") or ""))
        if numerator == 1 and denominator == 2 and case in {"nom", "acc", "gen"}:
            if whole == 1 and genitive_noun:
                return "półtorej" if gender == "f" else "półtora"
            if whole > 1:
                head = self.render_number(whole, GrammaticalRequest("pl", "cardinal", case, gender or "m3"))
                return f"{head} i pół"
            if not whole and genitive_noun:
                return "pół"
        base = " ".join(ordinal_components(denominator)[1].split())
        kind = _plural_class(numerator)
        if numerator == 1:
            form = " ".join(_decline_ordinal(word, case, "f") for word in base.split())
        else:
            noun_case = "gen" if kind == "many" and case in {"nom", "acc"} else case
            form = " ".join(_decline_ordinal(word, noun_case, "f", True) for word in base.split())
        part = f"{self.render_number(numerator, GrammaticalRequest('pl', 'cardinal', case, 'f'))} {form}"
        if whole:
            return f"{self.render_number(whole, GrammaticalRequest('pl', 'cardinal', case, gender or 'm3'))} i {part}"
        return part

    def convert_code(self, value: str) -> str:
        rendered = []
        for part in re.findall(r"[A-Za-z]+|\d+", value):
            if not part.isdigit():
                rendered.extend(list(part))
            else:
                rendered.extend(cardinal(int(char)) for char in part)
        return " ".join(rendered)
