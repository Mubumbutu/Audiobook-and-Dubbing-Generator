from __future__ import annotations

from typing import Any

from NumNormalizer.engine.models import GrammaticalRequest


_CASES = {"nom", "gen", "dat", "acc", "ins", "loc", "voc"}
_GENDER_ORDER = {"m1": 0, "m2": 1, "m3": 2, "n": 3, "f": 4}
_ALLOWED_POS = {"num", "ordnum", "adj"}
_NOUN_POS = {"subst", "depr", "ger", "ppron12", "ppron3"}
_ARCHAIC_QUALIFIERS = {"daw.", "przest.", "reg."}


class MorfeuszAdapter:
    def __init__(self) -> None:
        self._morph = None
        self._error: str | None = None
        try:
            import morfeusz2
            self._morph = morfeusz2.Morfeusz(expand_tags=True)
        except Exception as exc:
            self._error = str(exc)

    @property
    def available(self) -> bool:
        return self._morph is not None

    @property
    def error(self) -> str | None:
        return self._error

    def inflect(self, lemma: str, request: GrammaticalRequest) -> str | None:
        if not self._morph or not lemma:
            return None
        requested_case = request.grammatical_case if request.grammatical_case in _CASES else "nom"
        gender = request.gender
        requested_number = request.grammatical_number
        try:
            results = self._morph.generate(lemma)
        except Exception as exc:
            self._error = str(exc)
            return None

        candidates = []
        for item in results:
            form, tag = self._extract_form_tag(item)
            if not form or not tag or not self._tag_has_case(tag, requested_case):
                continue
            parts = set(self._tag_parts(tag))
            found_genders = parts.intersection(_GENDER_ORDER)
            if gender and found_genders and gender.lower() not in found_genders:
                continue
            wanted_number = self._normalize_number(requested_number)
            found_numbers = parts.intersection({"sg", "pl"})
            if wanted_number and found_numbers and wanted_number not in found_numbers:
                continue
            pos_score = self._pos_score(tag, request.number_type)
            gender_score = self._gender_score(tag, gender)
            number_score = self._number_score(tag, requested_number)
            candidates.append((pos_score, gender_score, number_score, form))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return candidates[0][3]

    def validate_form(self, form: str, request: GrammaticalRequest) -> bool | None:
        if not self._morph or not form:
            return None
        try:
            analyses = self._morph.analyse(form)
        except Exception as exc:
            self._error = str(exc)
            return None
        wanted_case = request.grammatical_case if request.grammatical_case in _CASES else "nom"
        wanted_gender = request.gender
        for item in analyses:
            _, tag = self._extract_form_tag(item)
            if not tag or not self._tag_has_case(tag, wanted_case):
                continue
            parts = set(self._tag_parts(tag))
            if request.number_type == "ordinal" and not parts.intersection({"ordnum", "adj"}):
                continue
            if request.number_type == "cardinal" and not parts.intersection({"num", "numcol", "adj"}):
                continue
            found_genders = parts.intersection(_GENDER_ORDER)
            if wanted_gender and found_genders and wanted_gender.lower() not in found_genders:
                continue
            return True
        return False

    def get_word_features(self, word: str) -> dict[str, str]:
        if not self._morph or not word:
            return {}
        try:
            raw = self._morph.analyse(word)
        except Exception as exc:
            self._error = str(exc)
            return {}
        interpretations = []
        archaic_interpretations = []
        for item in raw:
            form, tag = self._extract_form_tag(item)
            if not tag:
                continue
            features = self._tag_features(tag)
            pos = features.get("pos", "")
            if pos in _NOUN_POS:
                (archaic_interpretations if self._is_archaic(item) else interpretations).append(features)
        interpretations = interpretations or archaic_interpretations
        if not interpretations:
            return {}
        result: dict[str, str] = {}
        pos_values = {item.get("pos") for item in interpretations if item.get("pos")}
        if len(pos_values) == 1:
            result["pos"] = pos_values.pop()
        for key in ("gender", "number", "case"):
            values = {item.get(key) for item in interpretations if item.get(key)}
            if len(values) == 1:
                result[key] = values.pop()
        return result

    def noun_readings(self, word: str) -> tuple[list[tuple[str, str, str, bool, bool]], bool]:
        if not self._morph or not word:
            return [], False
        try:
            analyses = self._morph.analyse(word.lower())
        except Exception as exc:
            self._error = str(exc)
            return [], False
        readings = []
        archaic_readings = []
        adjective = False
        for item in analyses:
            _, tag = self._extract_form_tag(item)
            if not tag:
                continue
            parts = self._tag_parts(tag)
            if parts[0] in {"adj", "ppas", "pact"}:
                adjective = True
            if parts[0] not in {"subst", "depr", "ger"}:
                continue
            found = set(parts)
            target = archaic_readings if self._is_archaic(item) else readings
            for number in found & {"sg", "pl"}:
                for case in found & _CASES:
                    for gender in found & set(_GENDER_ORDER):
                        target.append((number, case, gender, "pt" in found, "col" in found))
        return readings or archaic_readings, adjective

    @staticmethod
    def _is_archaic(item: Any) -> bool:
        interpretation = item[2] if isinstance(item, (tuple, list)) and len(item) >= 3 and isinstance(item[2], (tuple, list)) else item
        qualifiers = interpretation[4] if isinstance(interpretation, (tuple, list)) and len(interpretation) > 4 else ()
        return bool(set(qualifiers or ()) & _ARCHAIC_QUALIFIERS)

    @staticmethod
    def _extract_form_tag(item: Any) -> tuple[str | None, str | None]:
        if hasattr(item, "orth") and hasattr(item, "tag"):
            return str(item.orth), str(item.tag)
        if hasattr(item, "form") and hasattr(item, "tag"):
            return str(item.form), str(item.tag)
        if isinstance(item, (tuple, list)):
            if len(item) >= 5 and isinstance(item[0], str) and isinstance(item[2], str):
                return item[0], item[2]
            if len(item) >= 3 and isinstance(item[0], int):
                nested = item[2]
                if isinstance(nested, (tuple, list)) and len(nested) >= 3:
                    return str(nested[0]), str(nested[2])
            if len(item) >= 3 and isinstance(item[0], str) and isinstance(item[2], str):
                return item[0], item[2]
        return None, None

    @staticmethod
    def _tag_parts(tag: str) -> list[str]:
        parts = []
        for part in tag.lower().split(":"):
            parts.extend(part.split("."))
        return ["ins" if part == "inst" else part for part in parts]

    @classmethod
    def _tag_has_case(cls, tag: str, grammatical_case: str) -> bool:
        return grammatical_case in cls._tag_parts(tag)

    @classmethod
    def _pos_score(cls, tag: str, number_type: str = "cardinal") -> int:
        parts = cls._tag_parts(tag)
        pos = parts[0] if parts else ""
        if number_type == "ordinal":
            return 0 if pos == "ordnum" else 1 if pos == "adj" else 3
        return 0 if pos in {"num", "numcol"} else 1 if pos == "adj" else 3

    @classmethod
    def _gender_score(cls, tag: str, gender: str | None) -> int:
        if not gender:
            return 0
        wanted = gender.lower()
        found = set(cls._tag_parts(tag)).intersection(_GENDER_ORDER)
        if not found:
            return 2
        return 0 if wanted in found else 1

    @staticmethod
    def _normalize_number(number: str | None) -> str | None:
        if not number:
            return None
        return {"sing": "sg", "singular": "sg", "plur": "pl", "plural": "pl"}.get(number.lower(), number.lower())

    @classmethod
    def _number_score(cls, tag: str, number: str | None) -> int:
        if not number:
            return 0
        wanted = cls._normalize_number(number)
        found = set(cls._tag_parts(tag)).intersection({"sg", "pl"})
        if not found:
            return 2
        return 0 if wanted in found else 1

    @classmethod
    def _tag_features(cls, tag: str) -> dict[str, str]:
        parts = cls._tag_parts(tag)
        result: dict[str, str] = {}
        if parts:
            result["pos"] = parts[0]
        for key, candidates in (
            ("case", set(parts).intersection(_CASES)),
            ("number", set(parts).intersection({"sg", "pl"})),
            ("gender", set(parts).intersection(_GENDER_ORDER)),
        ):
            if len(candidates) == 1:
                result[key] = candidates.pop()
        return result
