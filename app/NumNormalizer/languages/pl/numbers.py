from __future__ import annotations


_SMALL = {
    0: "zero", 1: "jeden", 2: "dwa", 3: "trzy", 4: "cztery", 5: "pięć",
    6: "sześć", 7: "siedem", 8: "osiem", 9: "dziewięć", 10: "dziesięć",
    11: "jedenaście", 12: "dwanaście", 13: "trzynaście", 14: "czternaście",
    15: "piętnaście", 16: "szesnaście", 17: "siedemnaście", 18: "osiemnaście", 19: "dziewiętnaście",
}
_TENS = {20: "dwadzieścia", 30: "trzydzieści", 40: "czterdzieści", 50: "pięćdziesiąt", 60: "sześćdziesiąt", 70: "siedemdziesiąt", 80: "osiemdziesiąt", 90: "dziewięćdziesiąt"}
_HUNDREDS = {100: "sto", 200: "dwieście", 300: "trzysta", 400: "czterysta", 500: "pięćset", 600: "sześćset", 700: "siedemset", 800: "osiemset", 900: "dziewięćset"}
_SCALES = ((1_000_000_000, "miliard", "miliardy", "miliardów"), (1_000_000, "milion", "miliony", "milionów"), (1_000, "tysiąc", "tysiące", "tysięcy"))

_GENITIVE = {
    "jeden": "jednego", "jedna": "jednej", "jedno": "jednego", "dwa": "dwóch", "dwie": "dwóch",
    "trzy": "trzech", "cztery": "czterech", "pięć": "pięciu", "sześć": "sześciu",
    "siedem": "siedmiu", "osiem": "ośmiu", "dziewięć": "dziewięciu", "dziesięć": "dziesięciu",
    "jedenaście": "jedenastu", "dwanaście": "dwunastu", "trzynaście": "trzynastu",
    "czternaście": "czternastu", "piętnaście": "piętnastu", "szesnaście": "szesnastu",
    "siedemnaście": "siedemnastu", "osiemnaście": "osiemnastu", "dziewiętnaście": "dziewiętnastu",
    "dwadzieścia": "dwudziestu", "trzydzieści": "trzydziestu", "czterdzieści": "czterdziestu",
    "pięćdziesiąt": "pięćdziesięciu", "sześćdziesiąt": "sześćdziesięciu",
    "siedemdziesiąt": "siedemdziesięciu", "osiemdziesiąt": "osiemdziesięciu", "dziewięćdziesiąt": "dziewięćdziesięciu",
    "sto": "stu", "dwieście": "dwustu", "trzysta": "trzystu", "czterysta": "czterystu",
    "pięćset": "pięciuset", "sześćset": "sześciuset", "siedemset": "siedmiuset",
    "osiemset": "ośmiuset", "dziewięćset": "dziewięciuset", "tysiąc": "tysiąca",
    "tysiące": "tysięcy", "milion": "miliona", "miliony": "milionów",
    "miliard": "miliarda", "miliardy": "miliardów",
}

_ORDINALS = {
    0: "zerowy", 1: "pierwszy", 2: "drugi", 3: "trzeci", 4: "czwarty", 5: "piąty",
    6: "szósty", 7: "siódmy", 8: "ósmy", 9: "dziewiąty", 10: "dziesiąty",
    11: "jedenasty", 12: "dwunasty", 13: "trzynasty", 14: "czternasty", 15: "piętnasty",
    16: "szesnasty", 17: "siedemnasty", 18: "osiemnasty", 19: "dziewiętnasty",
    20: "dwudziesty", 30: "trzydziesty", 40: "czterdziesty", 50: "pięćdziesiąty",
    60: "sześćdziesiąty", 70: "siedemdziesiąty", 80: "osiemdziesiąty", 90: "dziewięćdziesiąty",
    100: "setny", 200: "dwusetny", 300: "trzechsetny", 400: "czterechsetny", 500: "pięćsetny",
    600: "sześćsetny", 700: "siedemsetny", 800: "osiemsetny", 900: "dziewięćsetny",
}


def cardinal(value: int) -> str:
    if value < 0:
        return "minus " + cardinal(-value)
    if value < 20:
        return _SMALL[value]
    if value < 100:
        tens, unit = divmod(value, 10)
        return _TENS[tens * 10] + (" " + _SMALL[unit] if unit else "")
    if value < 1000:
        hundreds, remainder = divmod(value, 100)
        return _HUNDREDS[hundreds * 100] + (" " + cardinal(remainder) if remainder else "")
    for scale, singular, paucal, plural in _SCALES:
        if value >= scale:
            amount, remainder = divmod(value, scale)
            last_two, last = amount % 100, amount % 10
            form = singular if amount == 1 else paucal if last_two not in range(12, 15) and last in (2, 3, 4) else plural
            prefix = singular if amount == 1 else f"{cardinal(amount)} {form}"
            suffix = " " + cardinal(remainder) if remainder else ""
            return f"{prefix}{suffix}"
    return str(value)


def _ordinal_thousand(amount: int) -> str | None:
    forms = {
        1: "tysięczny", 2: "dwutysięczny", 3: "trzytysięczny", 4: "czterotysięczny",
        5: "pięciotysięczny", 6: "sześciotysięczny", 7: "siedmiotysięczny",
        8: "ośmiotysięczny", 9: "dziewięciotysięczny", 10: "dziesięciotysięczny",
        20: "dwudziestotysięczny", 30: "trzydziestotysięczny", 40: "czterdziestotysięczny",
        50: "pięćdziesięciotysięczny", 60: "sześćdziesięciotysięczny",
        70: "siedemdziesięciotysięczny", 80: "osiemdziesięciotysięczny",
        90: "dziewięćdziesięciotysięczny", 100: "stutysięczny",
    }
    return forms.get(amount)


def ordinal_components(value: int) -> tuple[str, str]:
    if value < 0:
        prefix, suffix = ordinal_components(-value)
        return ("minus " + prefix).strip(), suffix
    if value in _ORDINALS or value < 100:
        return "", ordinal(value)
    if value < 1000:
        hundreds, remainder = divmod(value, 100)
        if remainder == 0:
            return "", ordinal(value)
        return cardinal(hundreds * 100), ordinal(remainder)
    if value < 1_000_000:
        if value % 1000 == 0:
            generated = _ordinal_thousand(value // 1000)
            return ("", generated) if generated else ("", str(value))
        remainder = value % 100
        if remainder == 0:
            remainder = value % 1000
        if remainder == 0:
            return "", str(value)
        return cardinal(value - remainder), ordinal(remainder)
    return "", str(value)


def ordinal(value: int) -> str:
    if value < 0:
        return "minus " + ordinal(-value)
    if value in _ORDINALS:
        return _ORDINALS[value]
    if value < 100:
        tens, unit = divmod(value, 10)
        return _ORDINALS[tens * 10] + (" " + _ORDINALS[unit] if unit else "")
    if value < 1000:
        hundreds, remainder = divmod(value, 100)
        if remainder == 0:
            return _ORDINALS.get(hundreds * 100, cardinal(hundreds * 100) + "ny")
        return cardinal(hundreds * 100) + " " + ordinal(remainder)
    if value < 1_000_000:
        if value % 1000 == 0:
            return _ordinal_thousand(value // 1000) or str(value)
        remainder = value % 100
        if remainder == 0:
            remainder = value % 1000
        prefix = value - remainder
        if remainder == 0:
            return str(value)
        return cardinal(prefix) + " " + ordinal(remainder)
    return str(value)


def inflect_word(word: str, case: str, gender: str | None = None) -> str:
    normalized_gender = (gender or "m3").lower()
    if word in {"jeden", "jedna", "jedno"}:
        forms = {
            "nom": {"m1": "jeden", "m2": "jeden", "m3": "jeden", "f": "jedna", "n": "jedno"},
            "gen": {"m1": "jednego", "m2": "jednego", "m3": "jednego", "f": "jednej", "n": "jednego"},
            "dat": {"m1": "jednemu", "m2": "jednemu", "m3": "jednemu", "f": "jednej", "n": "jednemu"},
            "acc": {"m1": "jednego", "m2": "jednego", "m3": "jeden", "f": "jedną", "n": "jedno"},
            "ins": {"m1": "jednym", "m2": "jednym", "m3": "jednym", "f": "jedną", "n": "jednym"},
            "loc": {"m1": "jednym", "m2": "jednym", "m3": "jednym", "f": "jednej", "n": "jednym"},
        }
        return forms.get(case, forms["nom"]).get(normalized_gender, "jeden")

    if word in {"dwa", "dwie"}:
        if case == "nom":
            if normalized_gender == "f":
                return "dwie"
            if normalized_gender == "m1":
                return "dwaj"
            return "dwa"
        forms = {
            "gen": "dwóch", "dat": "dwóm", "acc": "dwie" if normalized_gender == "f" else "dwa",
            "ins": "dwiema" if normalized_gender == "f" else "dwoma", "loc": "dwóch", "voc": "dwa",
        }
        return forms.get(case, "dwa")

    if case == "nom":
        if gender == "f":
            special = {"pierwszy": "pierwsza", "drugi": "druga", "trzeci": "trzecia", "czwarty": "czwarta"}
            if word in special:
                return special[word]
            if word.endswith(("y", "i")):
                return word[:-1] + "a"
        if gender == "n":
            special = {"pierwszy": "pierwsze", "drugi": "drugie", "trzeci": "trzecie", "czwarty": "czwarte"}
            if word in special:
                return special[word]
            if word.endswith(("y", "i")):
                return word[:-1] + "e"
        return word

    case_forms = {
        "tysiąc": {"gen": "tysiąca", "dat": "tysiącowi", "acc": "tysiąc", "ins": "tysiącem", "loc": "tysiącu"},
        "tysiące": {"gen": "tysięcy", "dat": "tysiącom", "acc": "tysiące", "ins": "tysiącami", "loc": "tysiącach"},
        "milion": {"gen": "miliona", "dat": "milionowi", "acc": "milion", "ins": "milionem", "loc": "milionie"},
        "miliony": {"gen": "milionów", "dat": "milionom", "acc": "miliony", "ins": "milionami", "loc": "milionach"},
        "miliard": {"gen": "miliarda", "dat": "miliardowi", "acc": "miliard", "ins": "miliardem", "loc": "miliardzie"},
        "miliardy": {"gen": "miliardów", "dat": "miliardom", "acc": "miliardy", "ins": "miliardami", "loc": "miliardach"},
        "jeden": {"gen": "jednego", "dat": "jednemu", "acc": "jednego", "ins": "jednym", "loc": "jednym"},
        "dwaj": {"gen": "dwóch", "dat": "dwóm", "acc": "dwóch", "ins": "dwoma", "loc": "dwóch"},
        "trzej": {"gen": "trzech", "dat": "trzem", "acc": "trzech", "ins": "trzema", "loc": "trzech"},
        "czterej": {"gen": "czterech", "dat": "czterem", "acc": "czterech", "ins": "czterema", "loc": "czterech"},
        "jedna": {"gen": "jednej", "dat": "jednej", "acc": "jedną", "ins": "jedną", "loc": "jednej"},
        "jedno": {"gen": "jednego", "dat": "jednemu", "acc": "jedno", "ins": "jednym", "loc": "jednym"},
        "dwa": {"gen": "dwóch", "dat": "dwóm", "acc": "dwóch", "ins": "dwoma", "loc": "dwóch"},
        "dwie": {"gen": "dwóch", "dat": "dwóm", "acc": "dwie", "ins": "dwiema", "loc": "dwóch"},
        "trzy": {"gen": "trzech", "dat": "trzem", "acc": "trzy", "ins": "trzema", "loc": "trzech"},
        "cztery": {"gen": "czterech", "dat": "czterem", "acc": "cztery", "ins": "czterema", "loc": "czterech"},
    }
    if word in case_forms and case in case_forms[word]:
        return case_forms[word][case]
    if case == "gen" and word in _GENITIVE:
        return _GENITIVE[word]

    if word.endswith("szy") or word.endswith("czy") or word.endswith("ży"):
        stem = word[:-1]
        if gender == "f":
            return stem + ("ej" if case in {"gen", "dat", "loc"} else "ą")
        if case == "acc":
            if normalized_gender in {"m1", "m2"}:
                return stem + "ego"
            if normalized_gender == "n":
                return stem + "e"
            return word
        if case == "dat":
            return stem + "emu"
        if case in {"ins", "loc"}:
            return stem + "ym"
        return stem + "ego"

    if word == "trzeci":
        forms = {
            "gen": "trzeciego", "dat": "trzeciemu", "acc": "trzeciego" if normalized_gender in {"m1", "m2"} else "trzeci",
            "ins": "trzecim", "loc": "trzecim", "voc": "trzeci",
        }
        if normalized_gender == "f":
            forms.update({"gen": "trzeciej", "dat": "trzeciej", "acc": "trzecią", "ins": "trzecią", "loc": "trzeciej"})
        elif normalized_gender == "n":
            forms.update({"nom": "trzecie", "gen": "trzeciego", "dat": "trzeciemu", "acc": "trzecie", "ins": "trzecim", "loc": "trzecim"})
        return forms.get(case, "trzeci")

    if word.endswith("gi") or word.endswith("ci"):
        stem = word[:-1]
        if gender == "f":
            return stem + ("ej" if case in {"gen", "dat", "loc"} else "ą")
        if case == "acc":
            if normalized_gender in {"m1", "m2"}:
                return stem + "ego"
            if normalized_gender == "n":
                return stem + "ie"
            return word
        if case == "dat":
            return stem + "emu"
        if case in {"ins", "loc"}:
            return stem + "im"
        return stem + "ego"

    if word.endswith("y") or word.endswith("i"):
        stem = word[:-1]
        if gender == "f":
            return stem + ("ej" if case in {"gen", "dat", "loc"} else "ą")
        if case == "acc":
            if normalized_gender in {"m1", "m2"}:
                return stem + "ego"
            if normalized_gender == "n":
                return stem + ("e" if word.endswith("y") else "e")
            return word
        if case == "dat":
            return stem + "emu"
        if case in {"ins", "loc"}:
            return stem + ("im" if word.endswith("i") else "ym")
        return stem + "ego"
    return word


def fallback_number_to_words(value: int, number_type: str = "cardinal") -> str:
    return ordinal(value) if number_type == "ordinal" else cardinal(value)
