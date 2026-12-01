# diarize_engines.py
import importlib
import logging
import threading
import traceback
from typing import Callable, Dict, List, Optional, Tuple, Union

from PyQt6.QtCore import pyqtSignal

from tts_backends import InferenceError
from workers import BaseWorker

logger = logging.getLogger(__name__)


class DiarizeEngine:
    engine_id = ""
    display_name = ""
    venv_name = ""
    installer_script = "install_diarize.bat"
    runtime = "Windows"
    shares_env_with = ""
    supports_download = False
    requires_hf_token = False

    def models(self) -> List[Tuple[str, str]]:
        return []

    def default_model(self) -> str:
        items = self.models()
        return items[0][0] if items else ""

    def is_ready(self) -> Tuple[bool, str]:
        raise NotImplementedError

    def is_model_downloaded(self, model: str) -> bool:
        return not self.supports_download

    def download_model(
        self,
        model: str,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        raise InferenceError(
            f"Diarization engine '{self.engine_id}' does not support model downloads."
        )

    def diarize(
        self,
        audio_path: str,
        model: str,
        status_cb: Callable[[str], None],
        hf_token: Optional[str] = None,
        language: str = "",
    ) -> Dict:
        raise NotImplementedError


def build_speaker_map(segments: List[Dict]) -> Dict[str, str]:
    durations: Dict[str, float] = {}
    for seg in segments:
        label = str(seg.get("speaker", "")).strip()
        if not label:
            continue
        span = float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))
        durations[label] = durations.get(label, 0.0) + max(span, 0.0)
    ordered = sorted(durations.items(), key=lambda item: item[1], reverse=True)
    return {label: f"Person {index + 1}" for index, (label, _) in enumerate(ordered)}


_ENGINES: Dict[str, DiarizeEngine] = {}
_ENGINE_LOCK = threading.RLock()
_BUILTINS_LOADED = False

_BUILTIN_ENGINE_MODULES = (
    "diarize_backends.whisper_diarize_backend",
    "diarize_backends.moss_diarize_backend",
    "diarize_backends.vibevoice_diarize",
    "diarize_backends.granite_speech_4_1_2b_plus_diarize_backend",
)


def register_engine(engine: DiarizeEngine) -> None:
    engine_id = getattr(engine, "engine_id", "")

    if not isinstance(engine_id, str) or not engine_id.strip():
        raise ValueError("A diarization engine must define a non-empty engine_id.")

    required_methods = ("models", "default_model", "is_ready", "diarize")
    missing = [
        name for name in required_methods
        if not callable(getattr(engine, name, None))
    ]
    if missing:
        raise TypeError(
            f"Diarization engine '{engine_id}' is missing required methods: "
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
                        f"Diarization backend module '{module_name}' does not define ENGINE_CLASS."
                    )
                engine = engine_class()
                if engine.engine_id not in _ENGINES:
                    register_engine(engine)
            except Exception as exc:
                logger.warning(
                    "Diarization backend '%s' could not be loaded: %s",
                    module_name,
                    exc,
                    exc_info=True,
                )
        _BUILTINS_LOADED = True


def get_engine(engine_id: str) -> Optional[DiarizeEngine]:
    _load_builtin_engines()

    with _ENGINE_LOCK:
        return _ENGINES.get(engine_id)


def registered_engines() -> List[DiarizeEngine]:
    _load_builtin_engines()

    with _ENGINE_LOCK:
        return list(_ENGINES.values())


class DiarizationWorker(BaseWorker):
    finished = pyqtSignal(dict)

    def __init__(
        self,
        engine_id: str,
        audio_path: str,
        model: str = "",
        hf_token: Union[str, Callable[[], Optional[str]], None] = None,
        language: str = "",
    ):
        super().__init__()

        self.engine_id = engine_id
        self.audio_path = audio_path
        self.model = model
        self.hf_token = hf_token
        self.language = language or ""

    def run(self) -> None:
        try:
            engine = get_engine(self.engine_id)

            if engine is None:
                raise InferenceError(
                    f"Unknown diarization engine: {self.engine_id}"
                )

            token = self.hf_token() if callable(self.hf_token) else self.hf_token

            if engine.requires_hf_token and not token:
                raise InferenceError(
                    f"{engine.display_name} requires a HuggingFace token."
                )

            self.status.emit(f"Starting {engine.display_name} diarization...")

            result = engine.diarize(
                self.audio_path,
                self.model or engine.default_model(),
                lambda message: self.status.emit(str(message)),
                token,
                self.language,
            )

            if not isinstance(result, dict):
                raise InferenceError(
                    f"{engine.display_name} returned an invalid diarization result."
                )

            result.setdefault("segments", [])
            result.setdefault("speaker_map", {})
            result["engine"] = self.engine_id

            self.finished.emit(result)

        except Exception:
            self.error.emit(traceback.format_exc())


class DiarizationModelDownloadWorker(BaseWorker):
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
                    f"Unknown diarization engine: {self.engine_id}"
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

            engine.download_model(self.model, progress_callback)

            self.finished.emit()

        except Exception:
            self.error.emit(traceback.format_exc())
