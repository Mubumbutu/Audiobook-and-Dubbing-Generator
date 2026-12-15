from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from NumNormalizer.engine.models import GrammaticalRequest
from .derbi_backend import DerbiGermanInflector


class UralicGermanMorphology:
    def __init__(self, model_home: str | Path | None = None) -> None:
        self.model_home = Path(model_home).resolve() if model_home else None
        self._api = None
        self._error: str | None = None
        self._model_installed = False
        self._initialize()

    def _initialize(self) -> None:
        if self.model_home is not None:
            self.model_home.mkdir(parents=True, exist_ok=True)
        try:
            from uralicNLP import uralicApi
            self._api = uralicApi
            self._model_installed = self._check_model()
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"

    def _model_directories(self) -> list[Path]:
        paths: list[Path] = []
        if self.model_home:
            paths.extend((self.model_home / ".uralicnlp" / "deu", self.model_home / "deu"))
        try:
            folders = getattr(self._api, "__model_base_folders")() if self._api else []
            paths.extend(Path(folder) / "deu" for folder in folders)
        except Exception:
            pass
        paths.append(Path.home() / ".uralicnlp" / "deu")
        unique: list[Path] = []
        seen: set[str] = set()
        for path in paths:
            key = str(path.resolve())
            if key not in seen:
                seen.add(key)
                unique.append(path)
        return unique

    def _check_model(self) -> bool:
        if self._api is None:
            return False
        for path in self._model_directories():
            descriptive_pair = (path / "analyser-gt-desc.hfstol", path / "generator-gt-desc.hfstol")
            normative_pair = (path / "analyser-gt-norm.hfstol", path / "generator-gt-norm.hfstol")
            downloaded_pairs = ((path / "analyser", path / "generator-desc"), (path / "analyser-norm", path / "generator-norm"))
            if any(all(item.is_file() for item in pair) for pair in (descriptive_pair, normative_pair, *downloaded_pairs)):
                return True
        return False

    @property
    def library_available(self) -> bool:
        return self._api is not None

    @property
    def available(self) -> bool:
        return self.library_available and self._model_installed

    @property
    def error(self) -> str | None:
        return self._error

    def refresh(self) -> bool:
        self._model_installed = self._check_model()
        return self._model_installed

    @staticmethod
    def _analysis_values(results: Any) -> list[str]:
        values: list[str] = []
        if not isinstance(results, (list, tuple)):
            return values
        for item in results:
            if isinstance(item, str):
                values.append(item)
            elif isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
                values.append(item[0])
        return values

    def analyze(self, word: str) -> list[str]:
        if not self.available or not word:
            return []
        try:
            return self._analysis_values(self._api.analyze(word, "deu"))
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            return []

    def generate(self, analysis: str) -> list[str]:
        if not self.available or not analysis:
            return []
        try:
            return self._analysis_values(self._api.generate(analysis, "deu", descriptive=True))
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            return []

    def generate_from_tagged_lemma(self, lemma: str, tags: list[str]) -> list[str]:
        if not lemma or not tags:
            return []
        analysis = lemma + "".join(f"+{tag}" for tag in tags)
        return self.generate(analysis)

    @staticmethod
    def _tag_features(analysis: str) -> dict[str, str]:
        parts = [part for part in str(analysis).split("+") if part]
        lower = {part.lower(): part for part in parts}
        result: dict[str, str] = {}
        aliases = {
            "case": {"nom": "nom", "nominative": "nom", "gen": "gen", "genitive": "gen", "dat": "dat", "dative": "dat", "acc": "acc", "accusative": "acc"},
            "gender": {"masc": "Masc", "masculine": "Masc", "fem": "Fem", "feminine": "Fem", "neut": "Neut", "neuter": "Neut"},
            "number": {"sg": "Sing", "sing": "Sing", "singular": "Sing", "pl": "Plur", "plur": "Plur", "plural": "Plur"},
            "declension": {"strong": "strong", "weak": "weak", "mixed": "mixed"},
        }
        for category, mapping in aliases.items():
            for key, normalized in mapping.items():
                if key in lower:
                    result[category] = normalized
                    break
        result["ordinal"] = "ord" in lower or "ordinal" in lower
        return result

    def inflect_ordinal(self, lemma: str, request: GrammaticalRequest) -> str | None:
        if not self.available or not lemma:
            return None
        wanted_case = {"nom": "nom", "gen": "gen", "dat": "dat", "acc": "acc"}.get(request.grammatical_case, "nom")
        wanted_gender = {"Masc": "Masc", "Fem": "Fem", "Neut": "Neut"}.get(request.gender or "")
        wanted_number = "Plur" if str(request.grammatical_number or "Sing").lower() in {"pl", "plur", "plural"} else "Sing"
        wanted_declension = str(request.features.get("declension", "")).lower()
        best: tuple[int, str] | None = None
        seed_forms = ("erste", "erster", "erstes", "ersten", "erstem", "erster", "ersten", "ersten")
        for seed in seed_forms:
            for analysis in self.analyze(seed):
                features = self._tag_features(analysis)
                if not features.get("ordinal") or not features.get("case"):
                    continue
                if features.get("case") != wanted_case:
                    continue
                if features.get("number") != wanted_number:
                    continue
                if wanted_gender and features.get("gender") != wanted_gender:
                    continue
                if wanted_declension and features.get("declension") != wanted_declension:
                    continue
                tags = "+".join(str(analysis).split("+")[1:])
                candidate = f"{lemma}+{tags}"
                score = 0
                if features.get("gender") == wanted_gender:
                    score -= 2
                if features.get("declension") == wanted_declension:
                    score -= 1
                if best is None or score < best[0]:
                    best = (score, candidate)
        if best is None:
            return None
        forms = self.generate(best[1])
        for form in forms:
            candidate = str(form).strip()
            if candidate and " " not in candidate and any(char.isalpha() for char in candidate):
                return candidate
        return None

    def probe(self, forms: tuple[str, ...] = ("erste", "ersten", "erstem", "erster", "erstes")) -> dict[str, Any]:
        if not self.available:
            return {"available": False, "error": self._error, "forms": {}}
        output: dict[str, Any] = {}
        for form in forms:
            analyses = self.analyze(form)
            generated = {analysis: self.generate(analysis) for analysis in analyses}
            output[form] = {"analyses": analyses, "generated": generated}
        return {"available": True, "forms": output}

    def diagnostics(self) -> dict[str, Any]:
        self.refresh()
        return {
            "backend": "UralicNLP/GiellaLT-HFST",
            "library_available": self.library_available,
            "model_installed": self._model_installed,
            "language": "deu",
            "model_home": str(self.model_home) if self.model_home else None,
            "error": self._error,
            "role": "optional_fst_analysis_and_tagged_generation",
        }


class GermanMorphology:
    def __init__(self, uralic_home: str | Path | None = None) -> None:
        self.derbi = DerbiGermanInflector()
        self.uralic = UralicGermanMorphology(uralic_home)

    def get_word_features(self, word: str) -> dict[str, str]:
        if not word or not self.uralic.available:
            return {}
        for analysis in self.uralic.analyze(word):
            features = self.uralic._tag_features(analysis)
            if features:
                return features
        return {}

    @property
    def available(self) -> bool:
        return self.uralic.available or self.derbi.available

    def inflect(self, lemma: str, request: GrammaticalRequest) -> str | None:
        generated = self.derbi.inflect_ordinal(lemma, request)
        stem = lemma[:-1] if lemma.endswith("e") else lemma
        if generated not in {stem + ending for ending in ("e", "en", "er", "es", "em")}:
            generated = None
        if generated:
            return generated
        return self.uralic.inflect_ordinal(lemma, request)

    def diagnostics(self) -> dict[str, Any]:
        derbi_status = self.derbi.diagnostics()
        uralic_status = self.uralic.diagnostics()
        selected = (
            "DERBI" if derbi_status.get("configured")
            else "UralicNLP/GiellaLT-HFST" if uralic_status.get("model_installed")
            else "rule_based_fallback"
        )
        return {
            "backend": selected,
            "derbi": derbi_status,
            "uralic": uralic_status,
            "primary_backend": "DERBI",
            "secondary_backend": "UralicNLP/GiellaLT-HFST",
            "fallback": "German ordinal inflection tables" if selected == "rule_based_fallback" else None,
        }
