from __future__ import annotations

_EN = {2: ("half", "halves"), 3: ("third", "thirds"), 4: ("quarter", "quarters"), 5: ("fifth", "fifths"),
       6: ("sixth", "sixths"), 8: ("eighth", "eighths"), 10: ("tenth", "tenths")}
_EN_NUM = (None, "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_DE = {2: "Halb", 3: "Drittel", 4: "Viertel", 5: "Fünftel", 6: "Sechstel", 8: "Achtel", 10: "Zehntel"}
_DE_NUM = (None, "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn")


_DE_ONE_HALF = {
    "nom": {"Masc": "ein halber", "Fem": "eine halbe", "Neut": "ein halbes"},
    "acc": {"Masc": "einen halben", "Fem": "eine halbe", "Neut": "ein halbes"},
    "dat": {"Masc": "einem halben", "Fem": "einer halben", "Neut": "einem halben"},
    "gen": {"Masc": "eines halben", "Fem": "einer halben", "Neut": "eines halben"},
}
_DE_UNIT_GENDER = {
    "liter": "Masc", "meter": "Masc", "kilometer": "Masc", "zentimeter": "Masc", "milliliter": "Masc",
    "kilo": "Neut", "kilogramm": "Neut", "gramm": "Neut", "pfund": "Neut", "glas": "Neut", "stück": "Neut",
    "stunde": "Fem", "minute": "Fem", "tasse": "Fem", "flasche": "Fem", "portion": "Fem", "scheibe": "Fem",
    "tag": "Masc", "monat": "Masc", "jahr": "Neut", "löffel": "Masc", "becher": "Masc",
}


def _de_gender(word: str) -> str | None:
    value = word.lower()
    if value in _DE_UNIT_GENDER:
        return _DE_UNIT_GENDER[value]
    from NumNormalizer.engine.decision_engine import DecisionEngine
    return DecisionEngine._infer_german_surface_gender(word, "dat") if word[:1].isupper() else None


def render_fraction(language: str, metadata: dict, grammatical_case: str = "nom") -> str | None:
    whole, num, den = metadata["whole"], metadata["numerator"], metadata["denominator"]
    if not 0 < num < den or den > 10 or whole > 10:
        return None
    if language == "en":
        if den not in _EN:
            return None
        part = f"{_EN_NUM[num]} {_EN[den][num > 1]}"
        if metadata.get("of_a"):
            if whole:
                return None
            part += " of a"
        return f"{_EN_NUM[whole]} and {part}" if whole else part
    if language == "de" and den in _DE:
        if num == 1 and den == 2:
            if whole:
                return f"{_DE_NUM[whole]}einhalb"
            gender = _de_gender(str(metadata.get("next_word", "")))
            if gender:
                return _DE_ONE_HALF[grammatical_case if grammatical_case in _DE_ONE_HALF else "nom"][gender]
        part = f"{_DE_NUM[num]} {_DE[den]}"
        return f"{_DE_NUM[whole]} und {part}" if whole else part
    return None
