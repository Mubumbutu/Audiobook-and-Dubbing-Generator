from __future__ import annotations

_UNITS = ("", "jednego", "dwóch", "trzech", "czterech", "pięciu", "sześciu", "siedmiu", "ośmiu", "dziewięciu",
          "dziesięciu", "jedenastu", "dwunastu", "trzynastu", "czternastu", "piętnastu", "szesnastu",
          "siedemnastu", "osiemnastu", "dziewiętnastu")
_TENS = ("", "", "dwudziestu", "trzydziestu", "czterdziestu", "pięćdziesięciu", "sześćdziesięciu",
         "siedemdziesięciu", "osiemdziesięciu", "dziewięćdziesięciu")
_HUNDREDS = ("", "stu", "dwustu", "trzystu", "czterystu", "pięciuset", "sześciuset", "siedmiuset", "ośmiuset",
             "dziewięciuset")


_SMALL = {
    "dat": {1: "jednemu", 2: "dwóm", 3: "trzem", 4: "czterem"},
    "ins": {1: "jednym", 2: "dwoma", 3: "trzema", 4: "czterema"},
    "loc": {1: "jednym"},
}
_FEMININE = {"gen": {1: "jednej"}, "dat": {1: "jednej"}, "ins": {1: "jedną", 2: "dwiema"}, "loc": {1: "jednej"}}
_SCALES = (
    (1_000_000, {"gen": ("miliona", "milionów"), "dat": ("milionowi", "milionom"),
                 "ins": ("milionem", "milionami"), "loc": ("milionie", "milionach")}),
    (1_000, {"gen": ("tysiąca", "tysięcy"), "dat": ("tysiącowi", "tysiącom"),
             "ins": ("tysiącem", "tysiącami"), "loc": ("tysiącu", "tysiącach")}),
)
SCALE_WORDS = frozenset(word for _, forms in _SCALES for pair in forms.values() for word in pair)


def _oblique(word: str, case: str) -> str:
    if case == "ins" and word.endswith("u") and word != "pięciuset":
        return word[:-1] + "oma"
    return word


def _below_thousand(value: int, case: str, compound: bool, feminine: bool) -> list[str]:
    words = [_oblique(_HUNDREDS[value // 100], case)]
    rest = value % 100
    if rest >= 20:
        words.append(_oblique(_TENS[rest // 10], case))
        compound = True
        rest %= 10
    if rest == 1 and (compound or value > 1):
        words.append("jeden")
    else:
        word = (_FEMININE[case].get(rest) if feminine else None) or _SMALL.get(case, {}).get(rest)
        words.append(word or _oblique(_UNITS[rest], case))
    return [word for word in words if word]


def decline_cardinal(value: int, case: str, gender: str | None = None) -> str | None:
    if case not in _FEMININE or not 0 <= value < 1_000_000_000:
        return None
    if value == 0:
        return {"gen": "zera", "dat": "zeru", "ins": "zerem", "loc": "zerze"}[case]
    words: list[str] = []
    remainder = value
    for size, forms in _SCALES:
        count, remainder = divmod(remainder, size)
        if count == 1:
            words.append(forms[case][0])
        elif count:
            words += _below_thousand(count, case, False, False) + [forms[case][1]]
    if remainder:
        words += _below_thousand(remainder, case, value >= 1000, gender == "f")
    return " ".join(words)
