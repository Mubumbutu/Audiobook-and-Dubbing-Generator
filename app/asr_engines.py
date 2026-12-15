# asr_engines.py
import importlib
import logging
import os
import tempfile
import threading
import traceback
from typing import Callable, Dict, List, Optional, Tuple

from PyQt6.QtCore import pyqtSignal

from tts_backends import InferenceError
from workers import BaseWorker

logger = logging.getLogger(__name__)


class ASREngine:
    engine_id = ""
    display_name = ""
    venv_name = ""
    installer_script = ""
    runtime = "Windows"
    shares_env_with = ""
    supports_download = False

    def models(self) -> List[Tuple[str, str]]:
        return []

    def default_model(self) -> str:
        items = self.models()
        return items[0][0] if items else ""

    def is_ready(self) -> Tuple[bool, str]:
        raise NotImplementedError

    def is_model_downloaded(self, model: str) -> bool:
        # Engines that do not require model downloads manage
        # their availability through is_ready().
        return not self.supports_download

    def download_model(
        self,
        model: str,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        raise InferenceError(
            f"ASR engine '{self.engine_id}' does not support model downloads."
        )

    def transcribe(
        self,
        items: List[Dict],
        model: str,
        status_cb,
        item_cb,
        cancel_flag: str,
    ) -> Dict:
        raise NotImplementedError


_ENGINES: Dict[str, ASREngine] = {}
_ENGINE_LOCK = threading.RLock()
_BUILTINS_LOADED = False

_BUILTIN_ENGINE_MODULES = (
    "asr_backends.whisperx_backend",
    "asr_backends.omni_asr_backend",
    "asr_backends.moss_asr_backend",
    "asr_backends.parakeet_tdt_0_6b_v3_asr_backend",
    "asr_backends.vibevoice_asr",
    "asr_backends.crisperwhisper_2_0_asr_backend",
    "asr_backends.granite_speech_4_1_2b_plus_asr_backend",
    "asr_backends.canary_1b_v2_asr_backend",
    "asr_backends.cohere_transcribe_2_asr_backend",
)


def register_engine(engine: ASREngine) -> None:
    engine_id = getattr(engine, "engine_id", "")

    if not isinstance(engine_id, str) or not engine_id.strip():
        raise ValueError("An ASR engine must define a non-empty engine_id.")

    required_methods = (
        "models",
        "default_model",
        "is_ready",
        "transcribe",
    )

    missing = [
        name for name in required_methods
        if not callable(getattr(engine, name, None))
    ]

    if missing:
        raise TypeError(
            f"ASR engine '{engine_id}' is missing required methods: "
            f"{', '.join(missing)}"
        )

    with _ENGINE_LOCK:
        _ENGINES[engine_id] = engine


def _load_builtin_engines() -> None:
    global _BUILTINS_LOADED

    with _ENGINE_LOCK:
        if _BUILTINS_LOADED:
            return

        for module_name in _BUILTIN_ENGINE_MODULES:
            try:
                module = importlib.import_module(module_name)
                engine_class = getattr(module, "ENGINE_CLASS", None)
                if engine_class is None:
                    raise ImportError(
                        f"ASR backend module '{module_name}' does not define ENGINE_CLASS."
                    )
                engine = engine_class()
                if engine.engine_id not in _ENGINES:
                    register_engine(engine)
            except Exception as exc:
                logger.warning(
                    "ASR backend '%s' could not be loaded: %s",
                    module_name,
                    exc,
                    exc_info=True,
                )
        _BUILTINS_LOADED = True


def get_engine(engine_id: str) -> Optional[ASREngine]:
    _load_builtin_engines()

    with _ENGINE_LOCK:
        return _ENGINES.get(engine_id)


def registered_engines() -> List[ASREngine]:
    _load_builtin_engines()

    with _ENGINE_LOCK:
        return list(_ENGINES.values())


class ReferenceASRWorker(BaseWorker):
    """Transcribes one reference audio file."""

    finished = pyqtSignal(str)

    def __init__(
        self,
        engine_id: str,
        audio_path: str,
        model: str,
        language: Optional[str] = None,
    ):
        super().__init__()

        self.engine_id = engine_id
        self.audio_path = audio_path
        self.model = model
        self.language = language or ""

        self._cancelled = False
        self._cancel_flag = ""

    def request_cancel(self) -> None:
        self._cancelled = True

        if self._cancel_flag:
            try:
                with open(self._cancel_flag, "w", encoding="utf-8"):
                    pass
            except OSError:
                pass

    def run(self) -> None:
        flag_path = ""

        try:
            flag_fd, flag_path = tempfile.mkstemp(
                suffix=".flag",
                prefix="asr_reference_cancel_",
            )
            os.close(flag_fd)
            os.unlink(flag_path)

            self._cancel_flag = flag_path

            if self._cancelled:
                with open(flag_path, "w", encoding="utf-8"):
                    pass

            engine = get_engine(self.engine_id)

            if engine is None:
                raise InferenceError(
                    f"Unknown ASR engine: {self.engine_id}"
                )

            self.status.emit(
                f"Starting {engine.display_name} transcription..."
            )

            captured_items: Dict[int, Dict] = {}

            def on_item(key: int, obj: Dict) -> None:
                try:
                    captured_items[int(key)] = obj
                except (TypeError, ValueError):
                    pass

            result = engine.transcribe(
                [
                    {
                        "key": 0,
                        "audio_path": self.audio_path,
                        "language": self.language,
                    }
                ],
                self.model,
                lambda message: self.status.emit(str(message)),
                on_item,
                flag_path,
            )

            if self._cancelled or result.get("cancelled", False):
                raise InferenceError("Reference transcription was cancelled.")

            entries = result.get("results") or []

            if isinstance(entries, dict):
                entries = [entries]

            entry = None

            for candidate in entries:
                if not isinstance(candidate, dict):
                    continue

                try:
                    if int(candidate.get("key", 0)) == 0:
                        entry = candidate
                        break
                except (TypeError, ValueError):
                    continue

            if entry is None:
                entry = captured_items.get(0)

            if entry is None and len(entries) == 1:
                if isinstance(entries[0], dict):
                    entry = entries[0]

            if entry is not None:
                if entry.get("ok") is False:
                    raise InferenceError(
                        str(entry.get("error") or "ASR transcription failed.")
                    )

                text = str(entry.get("text") or "").strip()

            elif isinstance(result.get("text"), str):
                text = result["text"].strip()

            else:
                error_message = result.get("error") or (
                    "ASR engine returned no transcription result."
                )
                raise InferenceError(str(error_message))

            self.finished.emit(text)

        except Exception:
            self.error.emit(traceback.format_exc())

        finally:
            if flag_path:
                try:
                    if os.path.exists(flag_path):
                        os.remove(flag_path)
                except OSError:
                    pass

            self._cancel_flag = ""


class ASRModelDownloadWorker(BaseWorker):
    """Downloads a model using the selected ASR engine."""

    finished = pyqtSignal()

    def __init__(self, engine_id: str, model: str):
        super().__init__()

        self.engine_id = engine_id
        self.model = model

    def run(self) -> None:
        try:
            engine = get_engine(self.engine_id)

            if engine is None:
                raise InferenceError(
                    f"Unknown ASR engine: {self.engine_id}"
                )

            if not engine.supports_download:
                raise InferenceError(
                    f"{engine.display_name} does not support model downloads."
                )

            def progress_callback(message: str, *args) -> None:
                self.status.emit(str(message))

            self.status.emit(
                f"Downloading {engine.display_name} model {self.model}..."
            )

            engine.download_model(
                self.model,
                progress_callback,
            )

            self.finished.emit()

        except Exception:
            self.error.emit(traceback.format_exc())


class ExtraASRWorker(BaseWorker):
    """Transcribes multiple audio fragments."""

    item_done = pyqtSignal(int, dict)
    finished = pyqtSignal(dict)

    def __init__(
        self,
        engine_id: str,
        items: List[Dict],
        model: str,
    ):
        super().__init__()

        self.engine_id = engine_id
        self.items = list(items)
        self.model = model

        self._cancelled = False
        self._cancel_flag = ""

    def request_cancel(self) -> None:
        self._cancelled = True

        if self._cancel_flag:
            try:
                with open(self._cancel_flag, "w", encoding="utf-8"):
                    pass
            except OSError:
                pass

    def run(self) -> None:
        flag_path = ""

        try:
            flag_fd, flag_path = tempfile.mkstemp(
                suffix=".flag",
                prefix="asr_cancel_",
            )

            os.close(flag_fd)
            os.unlink(flag_path)

            self._cancel_flag = flag_path

            if self._cancelled:
                with open(flag_path, "w", encoding="utf-8"):
                    pass

            engine = get_engine(self.engine_id)

            if engine is None:
                raise InferenceError(
                    f"Unknown ASR engine: {self.engine_id}"
                )

            result = engine.transcribe(
                self.items,
                self.model,
                lambda message: self.status.emit(str(message)),
                lambda key, obj: self.item_done.emit(int(key), obj),
                flag_path,
            )

            if self._cancelled:
                result["cancelled"] = True

            result["engine"] = self.engine_id

            self.finished.emit(result)

        except Exception:
            self.error.emit(traceback.format_exc())

        finally:
            try:
                if flag_path and os.path.exists(flag_path):
                    os.remove(flag_path)
            except OSError:
                pass

            self._cancel_flag = ""
