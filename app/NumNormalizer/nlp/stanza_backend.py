from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

from NumNormalizer.engine.models import TokenInfo


class StanzaBackend:
    def __init__(self, model_dir: str | Path | None = None, enabled: bool = True) -> None:
        self.model_dir = Path(model_dir).resolve() if model_dir else None
        self.enabled = enabled
        self._pipelines: dict[str, object] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.RLock()
        self._cache: dict[tuple[str, str], list[TokenInfo]] = {}

    def analyze(self, text: str, language: str) -> list[TokenInfo]:
        if not self.enabled or not text.strip():
            return []
        cached = self._cache.get((language, text))
        if cached is not None:
            return list(cached)
        pipeline = self._get_pipeline(language)
        if pipeline is None:
            return []
        try:
            document = pipeline(text)
        except Exception as exc:
            self._errors[language] = str(exc)
            return []

        result: list[TokenInfo] = []
        search_from = 0
        for sentence_index, sentence in enumerate(getattr(document, "sentences", [])):
            for word in getattr(sentence, "words", []):
                word_text = str(getattr(word, "text", "") or "")
                start_char = getattr(word, "start_char", None)
                end_char = getattr(word, "end_char", None)
                if start_char is None and word_text:
                    found = text.find(word_text, search_from)
                    start_char = found if found >= 0 else None
                if end_char is None and start_char is not None:
                    end_char = int(start_char) + len(word_text)
                if end_char is not None:
                    search_from = max(search_from, int(end_char))
                raw_id = getattr(word, "id", 0)
                token_id = raw_id if isinstance(raw_id, int) else 0
                result.append(
                    TokenInfo(
                        text=word_text,
                        lemma=str(getattr(word, "lemma", "") or ""),
                        upos=str(getattr(word, "upos", "") or ""),
                        xpos=str(getattr(word, "xpos", "") or ""),
                        feats=str(getattr(word, "feats", "") or ""),
                        head=int(getattr(word, "head", 0) or 0),
                        deprel=str(getattr(word, "deprel", "") or ""),
                        start_char=int(start_char) if start_char is not None else None,
                        end_char=int(end_char) if end_char is not None else None,
                        sentence_id=sentence_index,
                        token_id=int(token_id),
                    )
                )
        with self._lock:
            if len(self._cache) >= 512:
                self._cache.pop(next(iter(self._cache)))
            self._cache[(language, text)] = list(result)
        return result

    def _get_pipeline(self, language: str) -> Optional[object]:
        with self._lock:
            if language in self._pipelines:
                return self._pipelines[language]
            if language in self._errors:
                return None
            try:
                import stanza

                if self.model_dir:
                    os.environ["STANZA_RESOURCES_DIR"] = str(self.model_dir)
                pipeline = stanza.Pipeline(
                    lang=language,
                    processors="tokenize,pos,lemma,depparse",
                    dir=str(self.model_dir) if self.model_dir else None,
                    use_gpu=False,
                    download_method=None,
                    logging_level="ERROR",
                    verbose=False,
                )
                self._pipelines[language] = pipeline
                return pipeline
            except Exception as exc:
                self._errors[language] = str(exc)
                return None

    def model_status(self, language: str) -> dict[str, object]:
        code = str(language or "").lower().replace("_", "-").split("-")[0]
        if self.model_dir is None:
            return {"present": False, "loaded": code in self._pipelines, "error": self._errors.get(code)}
        language_dir = self.model_dir / code
        resources_file = self.model_dir / "resources.json"
        processors = {
            name: any(language_dir.glob(f"{name}/*.pt"))
            for name in ("tokenize", "pos", "lemma", "depparse")
        }
        return {
            "present": resources_file.is_file() and language_dir.is_dir() and all(processors.values()),
            "loaded": code in self._pipelines,
            "processors": processors,
            "error": self._errors.get(code),
        }

    def diagnostics(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "pipelines_loaded": sorted(self._pipelines),
            "errors": dict(self._errors),
        }

    def is_available(self, language: str) -> bool:
        return self._get_pipeline(language) is not None

    def error(self, language: str) -> str | None:
        return self._errors.get(language)

    def clear(self) -> None:
        with self._lock:
            self._pipelines.clear()
            self._cache.clear()
            self._errors.clear()
