from __future__ import annotations

import importlib
import importlib.util
import os
import threading
import sys
from pathlib import Path
from typing import Any

from NumNormalizer.engine.models import GrammaticalRequest


_DERBI_LOCK = threading.RLock()
_CASES = {"nom": "Nom", "gen": "Gen", "dat": "Dat", "acc": "Acc"}
_GENDERS = {"Masc": "Masc", "Fem": "Fem", "Neut": "Neut"}
_NUMBERS = {"sing": "Sing", "sg": "Sing", "singular": "Sing", "pl": "Plur", "plur": "Plur", "plural": "Plur"}
_DECLENSIONS = {"strong": "Strong", "weak": "Weak", "mixed": "Mixed"}


class DerbiGermanInflector:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.environ.get("NUMBER_NORMALIZER_SPACY_DE_MODEL", "de_core_news_sm")
        self._nlp = None
        self._derbi = None
        self._error: str | None = None
        self._load_attempted = False

    @property
    def available(self) -> bool:
        return self._derbi is not None

    def _load(self) -> bool:
        if self._load_attempted:
            return self.available
        self._load_attempted = True
        try:
            import spacy
            from spacy.lang.de import German

            source_home = os.environ.get("NUMBER_NORMALIZER_DERBI_HOME")
            source_dirs = [Path(source_home).resolve()] if source_home else []
            for source_dir in source_dirs:
                if str(source_dir) not in sys.path:
                    sys.path.insert(0, str(source_dir))
            package_spec = importlib.util.find_spec("DERBI")
            if package_spec is None or not package_spec.submodule_search_locations:
                raise RuntimeError("The DERBI source package is not installed. Run the German backend installer.")
            package_dirs = [Path(item).resolve() for item in package_spec.submodule_search_locations]
            for package_dir in package_dirs:
                if str(package_dir) not in sys.path:
                    sys.path.insert(0, str(package_dir))
            with _DERBI_LOCK:
                previous_directory = Path.cwd()
                try:
                    os.chdir(package_dirs[0])
                    module = importlib.import_module("DERBI.derbi")
                finally:
                    os.chdir(previous_directory)
            derbi_class = getattr(module, "DERBI")
            model = spacy.load(self.model_name)
            if not isinstance(model, German):
                raise RuntimeError("The configured spaCy model is not a German pipeline.")

            module_dir = Path(module.__file__).resolve().parent
            search_dirs = [module_dir, *package_dirs, *(item.parent for item in package_dirs), *source_dirs]
            router_file = None
            searched = set()
            for directory in search_dirs:
                resolved = directory.resolve()
                if resolved in searched or not resolved.is_dir():
                    continue
                searched.add(resolved)
                direct = [item for item in resolved.iterdir() if item.is_file() and item.name.casefold() == "router.json"]
                if direct:
                    router_file = direct[0]
                    break
                nested = next((item for item in resolved.rglob("*") if item.is_file() and item.name.casefold() == "router.json"), None)
                if nested is not None:
                    router_file = nested
                    break
            if router_file is None:
                raise RuntimeError("DERBI Router.json was not found in the downloaded source tree.")

            with _DERBI_LOCK:
                previous_directory = Path.cwd()
                try:
                    os.chdir(router_file.parent)
                    self._derbi = derbi_class(model)
                finally:
                    os.chdir(previous_directory)
            self._nlp = model
            return True
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._derbi = None
            self._nlp = None
            return False

    @staticmethod
    def _target_tags(request: GrammaticalRequest) -> dict[str, str] | None:
        case = _CASES.get(str(request.grammatical_case or "").lower())
        declension_key = str(request.features.get("declension", "strong")).lower()
        declension = _DECLENSIONS.get(declension_key)
        number = _NUMBERS.get(str(request.grammatical_number or "sing").lower())
        gender = _GENDERS.get(str(request.gender or ""))
        if gender is None and number == "Plur":
            gender = "Neut"
        if gender is None and declension_key == "weak" and case in {"Nom", "Gen", "Dat"}:
            gender = "Neut"
        if not all((case, gender, number, declension)):
            return None
        return {
            "Case": case,
            "Gender": gender,
            "Number": number,
            "Declination": declension,
            "Degree": "Pos",
        }

    def inflect_ordinal(self, lemma: str, request: GrammaticalRequest) -> str | None:
        if not lemma or not self._load():
            return None
        tags = self._target_tags(request)
        if tags is None:
            return None
        context = f"der {lemma} Gegenstand"
        try:
            with _DERBI_LOCK:
                rendered = self._derbi(context, [tags], [1])
            document = self._nlp.make_doc(rendered)
            if len(document) < 2:
                self._error = "DERBI returned an unexpected token sequence."
                return None
            result = document[1].text
            if not result or not any(character.isalpha() for character in result):
                self._error = "DERBI returned an invalid inflected form."
                return None
            return result
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            return None

    def diagnostics(self) -> dict[str, Any]:
        source_home = os.environ.get("NUMBER_NORMALIZER_DERBI_HOME")
        if source_home and Path(source_home).is_dir() and str(Path(source_home).resolve()) not in sys.path:
            sys.path.insert(0, str(Path(source_home).resolve()))
        installed = importlib.util.find_spec("DERBI") is not None and importlib.util.find_spec("spacy") is not None
        model_installed = False
        if installed:
            try:
                import spacy
                model_installed = spacy.util.is_package(self.model_name) or Path(self.model_name).is_dir()
            except Exception:
                pass
        return {
            "backend": "DERBI",
            "packages_installed": installed,
            "model_installed": model_installed,
            "configured": installed and model_installed,
            "model_name": self.model_name,
            "loaded": self.available,
            "error": self._error,
        }
