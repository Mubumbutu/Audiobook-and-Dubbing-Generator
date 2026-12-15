from __future__ import annotations

import re
from typing import Optional

from .models import GrammaticalRequest, NumericSpan, TokenInfo

_PL_PREPOSITION_CASES = {
    "powyżej": "gen", "poniżej": "gen", "około": "gen", "ponad": "gen",
    "do": "gen", "od": "gen", "bez": "gen", "dla": "gen", "wśród": "gen",
    "spośród": "gen", "wobec": "gen", "podczas": "gen", "u": "gen", "obok": "gen",
    "zamiast": "gen", "dzięki": "dat", "ku": "dat", "przeciwko": "dat",
    "wbrew": "dat", "przez": "acc", "przed": "ins", "nad": "ins", "pod": "ins",
    "między": "ins", "za": "ins", "z": "ins", "ze": "ins",
}
_PL_LOCATIVE_PREPOSITIONS = {"w", "we", "na", "po"}
PL_GENITIVE_PHRASES = frozenset({
    "z powodu", "w trakcie", "na skutek", "na podstawie", "w pobliżu", "w wieku", "w ciągu", "w czasie",
    "w okolicach", "w wysokości", "w kwocie", "w liczbie", "w ilości", "w odległości", "w promieniu",
    "w ramach", "w sprawie", "w przeciągu", "do czasu", "na przestrzeni",
})
_PL_ACCUSATIVE_VERBS = {
    "mam", "masz", "ma", "mamy", "macie", "mają", "miałem", "miałam", "miał",
    "miała", "mieli", "miały", "widzę", "widzisz", "widzi", "widzimy", "widzą",
    "znam", "znasz", "zna", "wybieram", "wybierasz", "wybiera", "wybieramy",
    "wybierają", "wybrałem", "wybrałam", "wybrał", "wybrała", "kupiłem", "kupiłam",
    "kupił", "kupiła", "kupuję", "czytam", "czytasz", "czyta", "otrzymałem",
    "otrzymałam", "dostałem", "dostałam", "dostał", "dostała", "osiągnąłem",
    "osiągnęłam", "osiągnął", "osiągnęła",
}
_PL_GENITIVE_VERBS = {
    "szukam", "szukasz", "szuka", "szukamy", "szukają", "potrzebuję", "potrzebujesz",
    "potrzebuje", "używam", "używasz", "używa", "unikam", "unikasz", "unika",
    "wymagam", "wymagasz", "wymaga", "oczekuję", "oczekujesz", "oczekuje",
}
_PL_DATIVE_VERBS = {"pomagam", "pomagasz", "pomaga", "dziękuję", "dziękujesz", "dziękuje"}
_PL_FUNCTION_WORDS = {
    "a", "ale", "albo", "ani", "aż", "bez", "bo", "by", "być", "czy", "dla", "do",
    "i", "jak", "jeśli", "lub", "na", "nad", "nie", "o", "obok", "od", "oraz", "po",
    "pod", "ponad", "poniżej", "powyżej", "przed", "przez", "się", "spośród", "w", "we",
    "więc", "z", "za", "ze", "że",
}
_PL_ORDINAL_NOUNS = {
    "poziom", "poziomie", "etap", "etapie", "rozdział", "rozdziale", "piętro", "piętrze",
    "runda", "rundzie", "klasa", "klasie", "ranga", "randze", "miejsce", "miejscu",
    "dzień", "dniu", "rok", "roku", "miesiąc", "miesiącu", "strona", "stronie",
}
_DE_PREPOSITION_CASES = {
    "wegen": "gen", "trotz": "gen", "während": "gen", "oberhalb": "gen", "unterhalb": "gen",
    "kraft": "gen", "anstatt": "gen", "statt": "gen", "außerhalb": "gen", "innerhalb": "gen",
    "mit": "dat", "nach": "dat", "bei": "dat", "von": "dat", "zu": "dat", "aus": "dat",
    "seit": "dat", "gegenüber": "dat", "ab": "dat", "im": "dat", "am": "dat",
    "zum": "dat", "zur": "dat", "vom": "dat", "beim": "dat", "durch": "acc", "für": "acc",
    "gegen": "acc", "ohne": "acc", "um": "acc", "bis": "acc", "entlang": "acc", "ins": "acc", "ans": "acc",
}
_DE_TWO_WAY_PREPOSITIONS = {"an", "auf", "hinter", "in", "neben", "über", "unter", "vor", "zwischen"}
_DE_ACCUSATIVE_VERBS = {
    "brauche", "brauchst", "braucht", "brauchen", "habe", "hast", "hat", "haben", "habt", "hatte", "möchte", "möchten",
    "kaufe", "kaufst", "kauft", "kaufen", "trinke", "trinkst", "trinkt", "trinken", "nehme", "nimmst", "nimmt", "nehmen",
    "esse", "isst", "essen", "suche", "suchst", "sucht", "suchen", "sehe", "siehst", "sieht", "sehen", "will", "willst",
    "wollen", "bestelle", "bestellt", "bestellen", "mag", "mögen", "nehme", "füge", "gib", "gebe", "gibt", "geben",
    "benötige", "benötigt", "benötigen", "verbrauche", "verbraucht", "wiegt", "wiegen", "dauert", "kostet", "kosten",
}
_DE_TIME_NOUNS = {
    "sekunde", "sekunden", "minute", "minuten", "stunde", "stunden", "tag", "tage", "tagen", "woche", "wochen",
    "monat", "monate", "monaten", "jahr", "jahre", "jahren", "jahrhundert", "jahrzehnt",
}
_DE_GENDER_EXCEPTIONS = {
    "name": "Masc", "käse": "Masc", "junge": "Masc", "kunde": "Masc", "löwe": "Masc", "hase": "Masc", "affe": "Masc",
    "franzose": "Masc", "experte": "Masc", "kollege": "Masc", "neffe": "Masc", "riese": "Masc", "zeuge": "Masc",
    "bote": "Masc", "gedanke": "Masc", "glaube": "Masc", "wille": "Masc", "buchstabe": "Masc", "friede": "Masc",
    "funke": "Masc", "russe": "Masc", "däne": "Masc", "schwede": "Masc", "pole": "Masc", "türke": "Masc",
    "chinese": "Masc", "liter": "Masc", "meter": "Masc", "kilometer": "Masc", "euro": "Masc", "dollar": "Masc", "cent": "Masc",
    "tag": "Masc", "monat": "Masc", "hund": "Masc", "kilo": "Neut", "kilogramm": "Neut", "gramm": "Neut", "pfund": "Neut",
    "glas": "Neut", "stück": "Neut", "jahr": "Neut", "mal": "Neut", "auto": "Neut", "kind": "Neut", "buch": "Neut", "auge": "Neut", "ende": "Neut", "interesse": "Neut", "gebäude": "Neut", "ergebnisse": "Neut",
}
_DE_FEMININE_SUFFIXES = ("ung", "heit", "keit", "schaft", "ion", "tät", "ik", "enz", "anz", "ur")
_DE_NEUTER_SUFFIXES = ("chen", "lein", "ment", "um", "tum", "ett")
_DE_DEFINITE = {"der", "die", "das", "den", "dem", "des", "ders", "denen"}
_DE_INDEFINITE = {"ein", "eine", "einen", "einem", "einer", "eines", "kein", "keine", "keinen", "keinem", "keiner", "keines"}
_DE_ARTICLE_GENDER = {
    "der": "Masc", "den": "Masc", "dem": "Masc", "des": "Masc",
    "die": "Fem", "einer": "Fem", "eine": "Fem", "eines": "Neut", "das": "Neut",
    "ein": "Neut", "einem": "Neut", "einen": "Masc", "einem": "Masc", "eines": "Neut",
}


_PL_AMBIGUOUS_PREPOSITIONS = {
    "z": {"gen", "ins"}, "ze": {"gen", "ins"}, "przed": {"ins", "acc"}, "pod": {"ins", "acc"},
    "nad": {"ins", "acc"}, "między": {"ins", "acc"}, "za": {"ins", "acc", "gen"},
}
_PL_VERB_LEMMAS = {
    "acc": {"mieć", "widzieć", "znać", "wybierać", "wybrać", "kupić", "kupować", "czytać", "otrzymać", "dostać", "osiągnąć"},
    "gen": {"szukać", "potrzebować", "używać", "unikać", "wymagać", "oczekiwać"},
    "dat": {"pomagać", "dziękować"},
}


class DecisionEngine:
    def decide(
        self,
        text: str,
        span: NumericSpan,
        language: str,
        tokens: list[TokenInfo] | None = None,
        morphology=None,
    ) -> GrammaticalRequest:
        tokens = tokens or []
        prefix = text[max(0, span.start - 120):span.start]
        suffix = text[span.end:min(len(text), span.end + 100)]
        context = f"{prefix[-60:]}{span.raw}{suffix[:60]}".strip()
        left, number_token, right = self._tokens_around(span, tokens)
        governor = self._nominal_governor(number_token, tokens) or right

        if language == "pl":
            return self._decide_polish(span, prefix, suffix, left, number_token, governor, morphology, context)
        if language == "de":
            return self._decide_german(span, prefix, suffix, left, number_token, governor, morphology, context)
        return self._decide_english(span, context)

    def _decide_polish(self, span, prefix, suffix, left, number_token, noun, morphology, context):
        words = re.findall(r"[^\W\d_]+", prefix.lower(), re.UNICODE)
        previous = words[-1] if words else ""
        previous_two = " ".join(words[-2:])
        case = _PL_PREPOSITION_CASES.get(previous, "nom")
        source = "polish_default"
        confidence = 0.72

        noun_feats = self._features(noun)
        number_feats = self._features(number_token)
        noun_word = noun.text if noun is not None else self._first_following_word(suffix)
        if noun is None and noun_word.lower() in _PL_FUNCTION_WORDS:
            noun_word = ""
        noun_morph = morphology.get_word_features(noun_word) if morphology is not None and noun_word else {}

        lemma_case = next(
            (key for key, lemmas in _PL_VERB_LEMMAS.items() if left is not None and left.lemma in lemmas and left.text.lower() == previous),
            None,
        )
        if previous in _PL_AMBIGUOUS_PREPOSITIONS:
            allowed = _PL_AMBIGUOUS_PREPOSITIONS[previous]
            parsed_case = self._map_case(noun_feats["Case"]) if noun_feats.get("Case") else None
            surface = noun_word.lower()
            if parsed_case in allowed:
                case, source, confidence = parsed_case, "polish_preposition_and_parser", 0.95
            elif surface.endswith(("ami", "ą", "em")):
                case, source, confidence = "ins", "polish_preposition_and_surface", 0.9
            elif previous in {"z", "ze"} and surface.endswith("ów"):
                case, source, confidence = "gen", "polish_preposition_and_surface", 0.85
            else:
                source, confidence = "ambiguous_polish_preposition", 0.4
        elif previous in _PL_PREPOSITION_CASES:
            source, confidence = "polish_preposition_government", 0.97
        elif lemma_case:
            case, source, confidence = lemma_case, "polish_verb_lemma", 0.85
        elif previous in _PL_ACCUSATIVE_VERBS:
            case, source, confidence = "acc", "polish_accusative_verb", 0.82
        elif previous in _PL_GENITIVE_VERBS:
            case, source, confidence = "gen", "polish_genitive_verb", 0.84
        elif previous in _PL_DATIVE_VERBS:
            case, source, confidence = "dat", "polish_dative_verb", 0.82
        elif previous_two in PL_GENITIVE_PHRASES:
            case, source, confidence = "gen", "polish_prepositional_phrase", 0.94
        elif previous in _PL_LOCATIVE_PREPOSITIONS:
            parsed_case = noun_feats.get("Case") or noun_morph.get("case")
            if parsed_case:
                case = self._map_case(parsed_case)
                source, confidence = "polish_locative_preposition_and_noun", 0.91
            else:
                case = self._resolve_locative_case(previous, suffix)
                source, confidence = "polish_locative_preposition", 0.66 if case == "loc" else 0.52
        elif noun_feats.get("Case"):
            case = self._map_case(noun_feats["Case"])
            source, confidence = "stanza_nominal_features", 0.88
        elif noun_morph.get("case"):
            case = self._map_case(noun_morph["case"])
            source, confidence = "morfeusz_nominal_features", 0.84

        gender = None
        grammatical_number = None
        gender_value = noun_morph.get("gender") or noun_feats.get("Gender") or number_feats.get("Gender")
        if gender_value:
            gender = self._map_gender(gender_value)
        elif noun_word:
            gender = self._infer_polish_surface_gender(noun_word, case)
            if gender:
                source, confidence = "polish_lexical_surface_fallback", min(confidence, 0.78)
        number_value = noun_feats.get("Number") or noun_morph.get("number")
        if number_value:
            grammatical_number = self._map_number(number_value)

        noun_word = noun_word.lower()
        explicit_ordinal = span.kind == "ordinal"
        inferred_ordinal = (
            not explicit_ordinal
            and previous in _PL_LOCATIVE_PREPOSITIONS
            and case == "loc"
            and (noun_word in _PL_ORDINAL_NOUNS or noun_feats.get("Case") == "Loc")
        )
        number_type = "ordinal" if explicit_ordinal or inferred_ordinal else "cardinal"
        if inferred_ordinal:
            source, confidence = "polish_ordinal_locative_construction", 0.86

        if number_type == "ordinal" and noun is not None:
            if not gender and noun_morph.get("gender"):
                gender = self._map_gender(noun_morph["gender"])
            if not grammatical_number and noun_morph.get("number"):
                grammatical_number = self._map_number(noun_morph["number"])

        return GrammaticalRequest(
            language="pl",
            number_type=number_type,
            grammatical_case=case,
            gender=gender or "m3",
            grammatical_number=grammatical_number,
            context=context,
            confidence=confidence,
            source=source,
            features={"governor": noun_word, "explicit_ordinal": explicit_ordinal, "gender_inferred": bool(gender)},
        )

    def _decide_german(self, span, prefix, suffix, left, number_token, noun, morphology, context):
        words = re.findall(r"[^\W\d_]+", prefix.lower(), re.UNICODE)
        previous = words[-1] if words else ""
        previous_two = " ".join(words[-2:])
        noun_feats = self._features(noun)
        number_feats = self._features(number_token)
        noun_word = noun.text if noun is not None else self._first_following_word(suffix)
        noun_morph = morphology.get_word_features(noun_word) if morphology is not None and noun_word else {}

        case = "nom"
        source = "german_default"
        confidence = 0.68
        if previous in _DE_PREPOSITION_CASES:
            case, source, confidence = _DE_PREPOSITION_CASES[previous], "german_preposition", 0.96
        elif len(words) > 1 and words[-2] in _DE_PREPOSITION_CASES and previous in (_DE_DEFINITE | _DE_INDEFINITE):
            case, source, confidence = _DE_PREPOSITION_CASES[words[-2]], "german_preposition_and_article", 0.96
        elif previous in _DE_TWO_WAY_PREPOSITIONS:
            parsed = noun_feats.get("Case") or noun_morph.get("case")
            first_word = self._first_following_word(suffix).lower()
            if parsed:
                case, source, confidence = self._map_case(parsed), "german_two_way_preposition_and_parser", 0.91
            elif span.kind == "number" and span.value is not None and abs(span.value) != 1:
                case, source, confidence = "dat", "german_two_way_preposition_cardinal", 0.9
            elif span.kind == "number" and first_word in _DE_TIME_NOUNS:
                case, source, confidence = "dat", "german_two_way_preposition_time_noun", 0.9
            else:
                return GrammaticalRequest("de", "ordinal" if span.kind == "ordinal" else "cardinal", "nom", None, None, context, 0.35, "ambiguous_german_two_way_preposition")
        elif previous in {"des", "dessen"}:
            case, source, confidence = "gen", "german_genitive_article", 0.97
        elif previous in {"dem", "einem"}:
            case, source, confidence = "dat", "german_dative_article", 0.96
        elif previous in {"den", "einen"}:
            case, source, confidence = "acc", "german_accusative_article", 0.96
        elif noun_feats.get("Case"):
            case, source, confidence = self._map_case(noun_feats["Case"]), "stanza_nominal_features", 0.88
        elif noun_morph.get("case"):
            case, source, confidence = self._map_case(noun_morph["case"]), "german_morphology_noun_features", 0.84

        if case == "nom" and previous in _DE_ACCUSATIVE_VERBS and source in {"german_default", "stanza_nominal_features", "german_morphology_noun_features"}:
            case, source, confidence = "acc", "german_accusative_verb", 0.85
        elif source == "german_default" and previous in {"und", "oder", "sowie"}:
            clause = re.split(r"[.;!?]", prefix)[-1]
            for word in reversed(re.findall(r"[^\W\d_]+", clause.lower(), re.UNICODE)[-6:-1]):
                if word in _DE_PREPOSITION_CASES:
                    case, source, confidence = _DE_PREPOSITION_CASES[word], "german_coordinated_preposition", 0.9
                    break
                if word in _DE_ACCUSATIVE_VERBS:
                    case, source, confidence = "acc", "german_coordinated_accusative_verb", 0.85
                    break
        gender_value = noun_feats.get("Gender") or noun_morph.get("gender") or number_feats.get("Gender")
        gender = self._map_german_gender(gender_value) if gender_value else None
        number_value = noun_feats.get("Number") or noun_morph.get("number")
        grammatical_number = self._map_number(number_value) if number_value else "Sing"

        determiner = previous if previous in (_DE_DEFINITE | _DE_INDEFINITE) else ""
        if not determiner and previous in {"im", "am", "zum", "zur", "vom", "beim", "ins", "ans"}:
            determiner = {"im": "dem", "am": "dem", "zum": "dem", "zur": "der", "vom": "dem", "beim": "dem", "ins": "das", "ans": "das"}[previous]
        elif not determiner and len(words) > 1 and words[-2] in (_DE_DEFINITE | _DE_INDEFINITE):
            determiner = words[-2]

        if not gender and determiner:
            gender = _DE_ARTICLE_GENDER.get(determiner)
        if (
            not gender and span.kind == "number" and span.value is not None and span.value == 1
            and noun_word[:1].isupper() and not determiner
        ):
            gender = self._infer_german_surface_gender(noun_word, case)
            if gender is None:
                confidence, source = min(confidence, 0.3), "ambiguous_german_noun_gender"
        if determiner in _DE_DEFINITE:
            declension = "weak"
        elif determiner in _DE_INDEFINITE:
            declension = "mixed"
        else:
            declension = "strong"

        return GrammaticalRequest(
            language="de",
            number_type="ordinal" if span.kind == "ordinal" else "cardinal",
            grammatical_case=case,
            gender=gender,
            grammatical_number=grammatical_number,
            context=context,
            confidence=confidence,
            source=source,
            features={"determiner": determiner, "declension": declension, "governor": noun_word},
        )

    @staticmethod
    def _decide_english(span, context):
        number_type = "ordinal" if span.kind == "ordinal" else "cardinal"
        return GrammaticalRequest("en", number_type, "nom", None, None, context, 0.99, "english_number_format")

    @staticmethod
    def _tokens_around(span: NumericSpan, tokens: list[TokenInfo]):
        overlapping = [
            token for token in tokens
            if token.start_char is not None and token.end_char is not None
            and token.start_char < span.end and token.end_char > span.start
        ]
        anchor = min(overlapping, key=lambda token: abs((token.start_char or 0) - span.start)) if overlapping else None
        same_sentence = [token for token in tokens if anchor is None or token.sentence_id == anchor.sentence_id]
        left_candidates = [token for token in same_sentence if token.end_char is not None and token.end_char <= span.start]
        right_candidates = [token for token in same_sentence if token.start_char is not None and token.start_char >= span.end]
        left = max(left_candidates, key=lambda token: token.end_char or -1) if left_candidates else None
        right = min(right_candidates, key=lambda token: token.start_char or 10**12) if right_candidates else None
        return left, anchor, right

    @staticmethod
    def _nominal_governor(anchor: Optional[TokenInfo], tokens: list[TokenInfo]) -> Optional[TokenInfo]:
        if anchor is None or anchor.head <= 0:
            return None
        if anchor.deprel not in {"nummod", "nummod:gov", "det:numgov", "amod"}:
            return None
        for token in tokens:
            if token.sentence_id == anchor.sentence_id and token.token_id == anchor.head:
                if token.upos in {"NOUN", "PROPN", "PRON"}:
                    return token
        return None

    @staticmethod
    def _features(token: Optional[TokenInfo]) -> dict[str, str]:
        if token is None:
            return {}
        return dict(item.split("=", 1) for item in (token.feats or "").split("|") if "=" in item)

    @staticmethod
    def _first_following_word(suffix: str) -> str:
        match = re.match(r"^\s*([^\W\d_]+)", suffix, re.UNICODE)
        return match.group(1) if match else ""

    @staticmethod
    def _resolve_locative_case(preposition: str, suffix: str) -> str:
        if re.match(r"\s*(?:tym|tej|tymże|poziomie|roku|miesiącu|dniu|wieku|etapie|rozdziale|miejscu|stronie|klasie|rundzie|randze)\b", suffix, re.I):
            return "loc"
        if preposition == "po":
            return "loc"
        return "acc"

    @staticmethod
    def _infer_german_surface_gender(word: str, grammatical_case: str) -> str | None:
        value = word.lower().strip(".,!?;:()[]{}\"'«»„“”")
        if not value:
            return None
        if value in _DE_GENDER_EXCEPTIONS:
            return _DE_GENDER_EXCEPTIONS[value]
        if value.endswith(_DE_NEUTER_SUFFIXES):
            return "Neut"
        if value.endswith("e") or value.endswith(_DE_FEMININE_SUFFIXES):
            return "Fem"
        if grammatical_case in {"dat", "gen"}:
            return "Masc"
        return None

    @staticmethod
    def _infer_polish_surface_gender(word: str, grammatical_case: str) -> str | None:
        value = word.lower().strip(".,!?;:()[]{}\"'«»„“”")
        lexical = {
            "poziom": "m3", "poziomu": "m3", "poziomie": "m3",
            "etap": "m3", "etapu": "m3", "etapie": "m3",
            "rozdział": "m3", "rozdziału": "m3", "rozdziale": "m3",
            "piętro": "n", "piętrze": "n", "miejsce": "n", "miejsca": "n", "miejscu": "n",
            "rok": "m3", "roku": "m3", "miesiąc": "m3", "miesiącu": "m3",
            "dzień": "m3", "dniu": "m3", "wiek": "m3", "wieku": "m3",
            "strona": "f", "strony": "f", "stronie": "f",
            "klasa": "f", "klasy": "f", "klasie": "f",
            "runda": "f", "rundy": "f", "rundzie": "f",
            "ranga": "f", "rangi": "f", "randze": "f",
            "osoba": "f", "osoby": "f", "osobie": "f", "osobę": "f", "osobą": "f",
            "osób": "f", "osobom": "f",
            "mag": "m1", "maga": "m1", "magowi": "m1", "magu": "m1", "magowie": "m1", "magów": "m1",
            "gracz": "m1", "gracza": "m1", "gracze": "m1", "graczy": "m1",
            "rycerz": "m1", "rycerza": "m1", "rycerze": "m1", "rycerzy": "m1",
            "wojownik": "m1", "wojownika": "m1", "wojownicy": "m1", "wojowników": "m1",
            "level": "m3", "levela": "m3", "levelowi": "m3", "levelu": "m3", "levelem": "m3",
        }
        if value in lexical:
            return lexical[value]
        if value.endswith(("a", "ą")):
            return "f"
        if value.endswith("ę"):
            return "f" if grammatical_case == "acc" else "n"
        if value.endswith(("o", "e", "um")):
            return "n"
        if value.endswith("u") and grammatical_case in {"gen", "loc"}:
            return "m3"
        return None

    @staticmethod
    def _map_case(value: str) -> str:
        normalized = str(value).lower()
        return {"nom": "nom", "gen": "gen", "dat": "dat", "acc": "acc", "ins": "ins", "loc": "loc", "voc": "voc"}.get(normalized, "nom")

    @staticmethod
    def _map_gender(value: str) -> str:
        normalized = str(value).lower()
        return {"masc": "m3", "masc1": "m1", "masc2": "m2", "neut": "n", "fem": "f"}.get(normalized, normalized)

    @staticmethod
    def _map_german_gender(value: str) -> str | None:
        normalized = str(value).lower()
        return {"masc": "Masc", "fem": "Fem", "neut": "Neut"}.get(normalized)

    @staticmethod
    def _map_number(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = str(value).lower()
        if normalized in {"plural", "plur", "pl"}:
            return "Plur"
        if normalized in {"singular", "sing", "sg"}:
            return "Sing"
        return None
