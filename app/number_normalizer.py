from __future__ import annotations

import atexit
import json
import os
import subprocess
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

_APP_DIR = Path(__file__).resolve().parent
_APP_ROOT = _APP_DIR.parent
_VENV_PY = _APP_ROOT / "venvs" / "venv_number_normalizer" / "Scripts" / "python.exe"
_MODEL_DIR = _APP_ROOT / "models" / "number_normalizer" / "stanza_resources"
_URALIC_HOME = _APP_ROOT / "models" / "number_normalizer" / "uralic_home"
_DERBI_HOME = _APP_ROOT / "repo" / "number_normalizer" / "DERBI"
_WORKER_LOG = _APP_ROOT / "logs" / "number_normalizer_worker.log"
_LANGUAGE_MANIFEST = _APP_DIR / "NumNormalizer" / "languages" / "manifest.json"
_DEFAULT_CAPABILITIES = frozenset({"numbers", "decimals", "dates", "years", "times", "currencies", "percentages", "measurements", "alphanumeric_codes"})


def _language_manifest() -> dict[str, dict[str, Any]]:
    try:
        with _LANGUAGE_MANIFEST.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return {str(code).lower(): entry for code, entry in data.items()}
    except Exception:
        return {
            "pl": {"name": "Polski", "capabilities": list(_DEFAULT_CAPABILITIES)},
            "en": {"name": "English", "capabilities": list(_DEFAULT_CAPABILITIES)},
            "de": {"name": "Deutsch", "capabilities": list(_DEFAULT_CAPABILITIES)},
        }


_TIMEOUT = float(os.environ.get("NUMBER_NORMALIZER_TIMEOUT", "180"))
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="number_normalizer")


def _read_line(stream, timeout: float) -> str:
    result: list[str] = []
    reader = threading.Thread(target=lambda: result.append(stream.readline()), daemon=True)
    reader.start()
    reader.join(timeout)
    if reader.is_alive():
        raise TimeoutError(f"Number Normalizer worker did not respond within {timeout:g} s.")
    return result[0] if result else ""


class _WorkerClient:
    def __init__(self) -> None:
        self._process: subprocess.Popen | None = None
        self._lock = threading.RLock()
        self._last_error: str | None = None

    def _start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        self.close()
        if not _VENV_PY.exists():
            raise RuntimeError(f"Number Normalizer environment is missing: {_VENV_PY}")
        _WORKER_LOG.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["STANZA_RESOURCES_DIR"] = str(_MODEL_DIR)
        env["NUMBER_NORMALIZER_URALIC_HOME"] = str(_URALIC_HOME)
        env["NUMBER_NORMALIZER_DERBI_HOME"] = str(_DERBI_HOME)
        env["HOME"] = str(_URALIC_HOME)
        env["USERPROFILE"] = str(_URALIC_HOME)
        extra_paths = [str(_APP_DIR)]
        if _DERBI_HOME.exists():
            extra_paths.append(str(_DERBI_HOME))
        existing_paths = env.get("PYTHONPATH")
        if existing_paths:
            extra_paths.append(existing_paths)
        env["PYTHONPATH"] = os.pathsep.join(extra_paths)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with _WORKER_LOG.open("a", encoding="utf-8") as log_file:
            self._process = subprocess.Popen(
                [str(_VENV_PY), "-m", "NumNormalizer.bridge", "--worker"],
                cwd=str(_APP_ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_file,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )

    def request(self, action: str, **payload: Any) -> Any:
        with self._lock:
            last_error = None
            for _ in range(2):
                try:
                    self._start()
                    process = self._process
                    if process is None or process.stdin is None or process.stdout is None:
                        raise RuntimeError("Number Normalizer worker could not be started.")
                    request = {"action": action, **payload}
                    process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                    process.stdin.flush()
                    line = _read_line(process.stdout, _TIMEOUT)
                    if not line:
                        raise RuntimeError("Number Normalizer worker stopped unexpectedly. Check logs/number_normalizer_worker.log.")
                    response = json.loads(line)
                    if "error" in response:
                        raise RuntimeError(response["error"])
                    self._last_error = None
                    return response.get("result")
                except TimeoutError as exc:
                    self._last_error = str(exc)
                    if self._process is not None:
                        self._process.kill()
                    self.close()
                    raise RuntimeError(str(exc)) from exc
                except Exception as exc:
                    last_error = exc
                    self._last_error = str(exc)
                    self.close()
            raise RuntimeError(str(last_error or "Number Normalizer worker failed."))

    def close(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            if process.poll() is None and process.stdin is not None:
                process.stdin.write(json.dumps({"action": "shutdown"}) + "\n")
                process.stdin.flush()
                process.wait(timeout=2)
        except Exception:
            try:
                process.terminate()
                process.wait(timeout=2)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
        for stream in (process.stdin, process.stdout):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass


_WORKER = _WorkerClient()
atexit.register(_WORKER.close)


def _configured_language(settings: Any) -> str | None:
    aliases = {
        "polish": "pl", "polski": "pl", "english": "en", "angielski": "en",
        "german": "de", "deutsch": "de", "niemiecki": "de",
    }
    manifest = _language_manifest()
    keys = ("language", "lang", "language_code", "target_language", "tts_language")

    def normalize(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        raw = value.strip().lower().replace("_", "-")
        code = aliases.get(raw, raw.split("-")[0])
        return code if code in manifest else None

    if isinstance(settings, str):
        return normalize(settings)
    if isinstance(settings, dict):
        for key in keys:
            result = normalize(settings.get(key))
            if result:
                return result
        for value in settings.values():
            result = _configured_language(value)
            if result:
                return result
    elif isinstance(settings, (list, tuple)):
        for value in settings:
            result = _configured_language(value)
            if result:
                return result
    else:
        for key in keys:
            try:
                result = normalize(getattr(settings, key, None))
            except Exception:
                result = None
            if result:
                return result
    return None


def detect_language(text: str, settings: Any = None) -> str:
    configured = _configured_language(settings)
    if configured:
        return configured
    try:
        return str(_WORKER.request("detect_language", text=text) or "unknown")
    except Exception:
        return "unknown"


def supported_languages() -> list[tuple[str, str]]:
    return [(entry.get("name", code), code) for code, entry in _language_manifest().items()]


def language_capabilities(code: str) -> frozenset[str]:
    normalized = str(code or "").lower().replace("_", "-").split("-")[0]
    entry = _language_manifest().get(normalized)
    return frozenset(entry.get("capabilities", ())) if entry else frozenset()

def number_words_supported(language: str) -> bool:
    return "numbers" in language_capabilities(language)


def number_to_words(value: int, language: str) -> str | None:
    if isinstance(value, bool):
        return None

    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not number_words_supported(language):
        return None

    source = str(number)

    result = convert_numbers_in_text(
        source,
        language,
        options={"numbers": True},
    )

    if not isinstance(result, str):
        return None

    result = result.strip()

    if not result or result == source:
        return None

    return result

def convert_numbers_in_text(text: str, language: str, options: dict[str, Any] | None = None) -> str:
    if not isinstance(text, str) or not text:
        return text
    result = _WORKER.request("normalize", text=text, language=language, options=options)
    return str(result) if result is not None else text


def convert_numbers_in_text_async(text: str, language: str, options: dict[str, Any] | None = None) -> Future:
    return _EXECUTOR.submit(convert_numbers_in_text, text, language, options)


def _convert_numbers_in_text(text: str, language: str, options: dict[str, Any] | None = None) -> str:
    return convert_numbers_in_text(text, language, options)


def normalize_text(text: str, language: str, options: dict[str, Any] | None = None) -> str:
    return convert_numbers_in_text(text, language, options)


def diagnostics() -> dict[str, Any]:
    try:
        return dict(_WORKER.request("diagnostics") or {})
    except Exception as exc:
        return {
            "installed": _VENV_PY.exists(),
            "error": str(exc),
            "last_worker_error": _WORKER._last_error,
            "venv_python": str(_VENV_PY),
            "worker_log": str(_WORKER_LOG),
        }


class _RemoteNormalizer:
    def normalize(self, text: str, language: str, options: dict[str, Any] | None = None) -> str:
        return convert_numbers_in_text(text, language, options)

    def diagnostics(self) -> dict[str, Any]:
        return diagnostics()


def get_normalizer() -> _RemoteNormalizer:
    return _RemoteNormalizer()


__all__ = [
    "detect_language",
    "supported_languages",
    "language_capabilities",
    "convert_numbers_in_text",
    "convert_numbers_in_text_async",
    "_convert_numbers_in_text",
    "normalize_text",
    "get_normalizer",
    "diagnostics",
    "number_to_words",
    "number_words_supported",
]
