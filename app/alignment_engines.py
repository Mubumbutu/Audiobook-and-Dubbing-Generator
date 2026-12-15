# alignment_engines.py
import importlib
import logging
import os
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PyQt6.QtCore import pyqtSignal

from config import APP_DIR
from tts_backends import InferenceError
from workers import BaseWorker

logger = logging.getLogger(__name__)


class AlignmentBackend:
    device_used = "cpu"
    note = ""

    def load(self, model_id: str, device: str, model_dir: str) -> None:
        raise NotImplementedError

    def align_batch(self, items: List[Dict]) -> List[Dict]:
        raise NotImplementedError

    def release(self) -> None:
        pass


class AlignmentEngine:
    engine_id = ""
    display_name = ""
    module_name = ""
    venv_name = ""
    installer_script = ""
    shares_env_with = ""

    def models(self) -> List[Tuple[str, str]]:
        return []

    def default_model(self) -> str:
        available = self.models()
        return available[0][0] if available else ""

    def model_dir(self, model_id: str = "") -> Path:
        raise NotImplementedError

    def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
        raise NotImplementedError

    def module_file(self) -> Path:
        return APP_DIR / "alignment_backends" / f"{self.module_name}.py"

    def venv_python(self) -> Path:
        raise NotImplementedError

    def align(
        self,
        items: List[Dict],
        model: str = "",
        language: str = "",
        device: str = "cpu",
        status_cb: Optional[Callable[[str], None]] = None,
        item_cb: Optional[Callable[[int, Dict], None]] = None,
        cancel_flag: str = "",
        options: Optional[Dict] = None,
    ) -> Dict:
        raise NotImplementedError


_ENGINES: Dict[str, AlignmentEngine] = {}
_ENGINE_LOCK = threading.RLock()
_BUILTINS_LOADED = False
_BUILTIN_ENGINE_MODULES = (
    "alignment_backends.whisperx_backend",
    "alignment_backends.stable_ts_backend",
    "alignment_backends.parakeet_tdt_0_6b_v3_align_backend",
    "alignment_backends.crisperwhisper_2_0_align_backend",
    "alignment_backends.granite_speech_4_1_2b_plus_align_backend",
    "alignment_backends.canary_1b_v2_align_backend",
    "alignment_backends.cohere_transcribe_2_align_backend",
)


def register_engine(engine: AlignmentEngine) -> None:
    engine_id = getattr(engine, "engine_id", "")
    if not isinstance(engine_id, str) or not engine_id.strip():
        raise ValueError("An alignment engine must define a non-empty engine_id.")

    required_methods = (
        "models",
        "default_model",
        "model_dir",
        "is_ready",
        "module_file",
        "venv_python",
        "align",
    )
    missing = [
        name for name in required_methods
        if not callable(getattr(engine, name, None))
    ]
    if missing:
        raise TypeError(
            f"Alignment engine '{engine_id}' is missing required methods: "
            + ", ".join(missing)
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
                        f"Alignment backend module '{module_name}' "
                        "does not define ENGINE_CLASS."
                    )
                engine_id = str(getattr(engine_class, "engine_id", "") or "")
                if engine_id not in _ENGINES:
                    register_engine(engine_class())
            except Exception as exc:
                logger.warning(
                    "Alignment backend '%s' could not be loaded: %s",
                    module_name,
                    exc,
                    exc_info=True,
                )

        _BUILTINS_LOADED = True


def get_engine(engine_id: str) -> Optional[AlignmentEngine]:
    _load_builtin_engines()
    with _ENGINE_LOCK:
        return _ENGINES.get(str(engine_id or ""))


def registered_engines() -> List[AlignmentEngine]:
    _load_builtin_engines()
    with _ENGINE_LOCK:
        return list(_ENGINES.values())


class AlignmentWorker(BaseWorker):
    item_done = pyqtSignal(int, dict)
    finished = pyqtSignal(dict)

    def __init__(
        self,
        engine_id: str,
        items: List[Dict],
        model: str = "",
        language: str = "",
        device: str = "cpu",
        options: Optional[Dict] = None,
    ):
        super().__init__()
        self.engine_id = str(engine_id or "")
        self.items = list(items)
        self.model = str(model or "")
        self.language = str(language or "")
        self.device = str(device or "cpu")
        self.options = dict(options or {})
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
        flag_fd, flag_path = tempfile.mkstemp(
            suffix=".flag",
            prefix="alignment_cancel_",
        )
        os.close(flag_fd)
        os.unlink(flag_path)
        self._cancel_flag = flag_path

        if self._cancelled:
            with open(flag_path, "w", encoding="utf-8"):
                pass

        try:
            engine = get_engine(self.engine_id)
            if engine is None:
                raise InferenceError(
                    f"Unknown alignment engine: {self.engine_id}"
                )

            result = engine.align(
                self.items,
                self.model,
                self.language,
                self.device,
                lambda message: self.status.emit(message),
                lambda key, item: self.item_done.emit(int(key), item),
                flag_path,
                self.options,
            )

            if self._cancelled:
                result["cancelled"] = True
            result["engine"] = self.engine_id
            self.finished.emit(result)
        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            try:
                if os.path.exists(flag_path):
                    os.remove(flag_path)
            except OSError:
                pass
            self._cancel_flag = ""
