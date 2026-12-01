import importlib
import json
import logging
import os
import pkgutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QVBoxLayout,
)

from config import C, ROOT_DIR
from tts_backends import InferenceError

logger = logging.getLogger(__name__)

BACKENDS_PACKAGE = "speech_extractor_backends"
DEFAULT_ENGINE_ID = "dbs_tiger_dnr"
DEFAULT_MODEL_ID = "dbs_tiger_dnr"
SPEECH_EXTRACTOR_TIMEOUT_S = 7200


class SpeechExtractorEngine:
    engine_id = ""
    display_name = ""
    module_name = ""
    venv_name = ""
    installer_script = ""

    def models(self) -> List[Tuple[str, str]]:
        return []

    def default_model(self) -> str:
        values = self.models()
        return values[0][0] if values else ""

    def model_dir(self, model_id: str = "") -> Path:
        raise NotImplementedError

    def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
        raise NotImplementedError

    def extract(
        self,
        input_path: str,
        output_dir: str,
        model_id: str = "",
        device: str = "auto",
        status_cb: Optional[Callable[[str], None]] = None,
        want_no_speech: bool = True,
    ) -> Dict:
        raise NotImplementedError


_ENGINES: Dict[str, SpeechExtractorEngine] = {}
_ENGINE_LOCK = threading.RLock()
_BUILTINS_LOADED = False


def register_engine(engine: SpeechExtractorEngine) -> None:
    engine_id = getattr(engine, "engine_id", "")
    if not isinstance(engine_id, str) or not engine_id.strip():
        raise ValueError("A speech extractor engine must define a non-empty engine_id.")
    required = ("models", "default_model", "model_dir", "is_ready", "extract")
    missing = [name for name in required if not callable(getattr(engine, name, None))]
    if missing:
        raise TypeError(
            f"Speech extractor '{engine_id}' is missing methods: " + ", ".join(missing)
        )
    with _ENGINE_LOCK:
        _ENGINES[engine_id] = engine


def _discover_backend_modules() -> List[str]:
    package = importlib.import_module(BACKENDS_PACKAGE)
    return sorted(
        f"{BACKENDS_PACKAGE}.{info.name}"
        for info in pkgutil.iter_modules(package.__path__)
        if not info.name.startswith("_")
    )


def _load_builtin_engines() -> None:
    global _BUILTINS_LOADED
    with _ENGINE_LOCK:
        if _BUILTINS_LOADED:
            return
        try:
            module_names = _discover_backend_modules()
        except Exception as exc:
            logger.warning(
                "Speech extractor backends could not be discovered: %s", exc, exc_info=True
            )
            module_names = []
        for module_name in module_names:
            try:
                module = importlib.import_module(module_name)
                engine_classes = getattr(module, "ENGINE_CLASS", None)
                if engine_classes is None:
                    raise ImportError(f"{module_name} does not define ENGINE_CLASS")
                if not isinstance(engine_classes, (list, tuple)):
                    engine_classes = (engine_classes,)
                for engine_class in engine_classes:
                    engine = engine_class()
                    if engine.engine_id not in _ENGINES:
                        register_engine(engine)
            except Exception as exc:
                logger.warning(
                    "Speech extractor backend '%s' could not be loaded: %s",
                    module_name,
                    exc,
                    exc_info=True,
                )
        _BUILTINS_LOADED = True


def get_engine(engine_id: str) -> Optional[SpeechExtractorEngine]:
    _load_builtin_engines()
    with _ENGINE_LOCK:
        return _ENGINES.get(str(engine_id or ""))


def registered_engines() -> List[SpeechExtractorEngine]:
    _load_builtin_engines()
    with _ENGINE_LOCK:
        return list(_ENGINES.values())


def run_backend_script(
    python_path: Path,
    script_source: str,
    payload: Dict,
    timeout_s: int = SPEECH_EXTRACTOR_TIMEOUT_S,
    status_cb: Optional[Callable[[str], None]] = None,
    label: str = "Speech extraction",
) -> Dict:
    python_path = Path(python_path)
    if not python_path.is_file():
        raise InferenceError(
            f"{label} environment not found:\n{python_path}\n\n"
            "Run the installer assigned to this model from the install folder."
        )

    script_fd, script_path = tempfile.mkstemp(suffix=".py", prefix="speech_backend_")
    input_fd, input_path = tempfile.mkstemp(suffix=".json", prefix="speech_backend_in_")
    output_fd, output_path = tempfile.mkstemp(suffix=".json", prefix="speech_backend_out_")
    os.close(output_fd)
    proc = None
    timer = None
    timeout_event = threading.Event()
    stderr_tail: List[str] = []

    def kill_process() -> None:
        timeout_event.set()
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass

    try:
        with os.fdopen(script_fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(script_source)
        with os.fdopen(input_fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False)

        model_root = ROOT_DIR / "models"
        hf_home = model_root / "hf_cache"
        hf_hub_cache = hf_home / "hub"
        torch_home = model_root / "torch_cache"
        xdg_cache = model_root / "cache"
        for directory in (hf_home, hf_hub_cache, torch_home, xdg_cache):
            directory.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HOME"] = str(hf_home)
        env["HF_HUB_CACHE"] = str(hf_hub_cache)
        env["HUGGINGFACE_HUB_CACHE"] = str(hf_hub_cache)
        env["TORCH_HOME"] = str(torch_home)
        env["XDG_CACHE_HOME"] = str(xdg_cache)

        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        proc = subprocess.Popen(
            [str(python_path), script_path, input_path, output_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            **kwargs,
        )
        timer = threading.Timer(max(1, int(timeout_s)), kill_process)
        timer.daemon = True
        timer.start()

        assert proc.stderr is not None
        for raw_line in proc.stderr:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            logger.info("%s: %s", label, line)
            stderr_tail.append(line)
            if len(stderr_tail) > 30:
                stderr_tail.pop(0)
            if status_cb and line.startswith("[status] "):
                status_cb(line[len("[status] "):])
        proc.wait()

        if timeout_event.is_set():
            raise InferenceError(f"{label} exceeded the {timeout_s}s time limit and was stopped.")
        if proc.returncode != 0:
            details = "\n".join(stderr_tail) or "(no subprocess log)"
            raise InferenceError(f"{label} subprocess failed (code {proc.returncode}).\n\n{details}")
        if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
            details = "\n".join(stderr_tail) or "(no subprocess log)"
            raise InferenceError(f"{label} returned no result file.\n\n{details}")
        with open(output_path, "r", encoding="utf-8") as handle:
            result = json.load(handle)
        if not isinstance(result, dict):
            raise InferenceError(f"{label} returned an invalid result object.")
        return result
    finally:
        if timer is not None:
            timer.cancel()
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass
        for path in (script_path, input_path, output_path):
            try:
                os.unlink(path)
            except OSError:
                pass


def _engine_ready(engine: SpeechExtractorEngine, model_id: str) -> Tuple[bool, str]:
    try:
        return engine.is_ready(model_id)
    except Exception as exc:
        return False, str(exc)


def choose_engine_dialog(
    parent,
    current_engine_id: str = DEFAULT_ENGINE_ID,
    current_model_id: str = DEFAULT_MODEL_ID,
) -> Optional[Tuple[str, str]]:
    engines = registered_engines()
    if not engines:
        QMessageBox.critical(parent, "Speech extractor unavailable", "No speech extraction engines are registered.")
        return None

    if len(engines) == 1 and len(engines[0].models()) == 1:
        engine = engines[0]
        model_id = engine.default_model()
        ready, reason = _engine_ready(engine, model_id)
        if not ready:
            QMessageBox.warning(
                parent,
                "Speech extractor not installed",
                reason or f"Run install\\{engine.installer_script}.",
            )
            return None
        return engine.engine_id, model_id

    dialog = QDialog(parent)
    dialog.setWindowTitle("Speech extraction engine")
    dialog.setMinimumWidth(470)
    try:
        dialog.setStyleSheet(parent.styleSheet())
    except Exception:
        pass
    layout = QVBoxLayout(dialog)
    layout.setSpacing(8)
    intro = QLabel("Choose the model used to isolate speech from the audio:")
    intro.setWordWrap(True)
    layout.addWidget(intro)
    engine_combo = QComboBox(dialog)
    model_combo = QComboBox(dialog)
    status_label = QLabel("")
    status_label.setWordWrap(True)
    layout.addWidget(QLabel("Engine:"))
    layout.addWidget(engine_combo)
    layout.addWidget(QLabel("Model:"))
    layout.addWidget(model_combo)
    layout.addWidget(status_label)
    for engine in engines:
        engine_combo.addItem(engine.display_name, engine.engine_id)
    initial_index = engine_combo.findData(current_engine_id)
    if initial_index >= 0:
        engine_combo.setCurrentIndex(initial_index)

    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
        parent=dialog,
    )
    start_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
    start_button.setText("Use engine")
    layout.addWidget(buttons)

    def current_engine() -> Optional[SpeechExtractorEngine]:
        return get_engine(str(engine_combo.currentData() or ""))

    def refresh_models(*_args) -> None:
        engine = current_engine()
        model_combo.blockSignals(True)
        model_combo.clear()
        if engine is not None:
            for model_id, model_label in engine.models():
                model_combo.addItem(model_label, model_id)
            wanted = current_model_id if engine.engine_id == current_engine_id else engine.default_model()
            model_index = model_combo.findData(wanted)
            if model_index < 0 and model_combo.count():
                model_index = 0
            if model_index >= 0:
                model_combo.setCurrentIndex(model_index)
        model_combo.blockSignals(False)
        refresh_status()

    def refresh_status(*_args) -> None:
        engine = current_engine()
        model_id = str(model_combo.currentData() or "")
        if engine is None or not model_id:
            status_label.setText("No model is available.")
            status_label.setStyleSheet(f"color:{C['error']};")
            start_button.setEnabled(False)
            return
        ready, reason = _engine_ready(engine, model_id)
        if ready:
            status_label.setText("Ready")
            status_label.setStyleSheet(f"color:{C['success']};")
        else:
            status_label.setText(reason or f"Run install\\{engine.installer_script}.")
            status_label.setStyleSheet(f"color:{C['warning']};")
        start_button.setEnabled(bool(ready))

    engine_combo.currentIndexChanged.connect(refresh_models)
    model_combo.currentIndexChanged.connect(refresh_status)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    refresh_models()
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    selected_engine = str(engine_combo.currentData() or "")
    selected_model = str(model_combo.currentData() or "")
    if not selected_engine or not selected_model:
        return None
    return selected_engine, selected_model


def extract_with_engine(
    engine_id: str,
    model_id: str,
    input_path: str,
    output_dir: str,
    device: str = "auto",
    status_cb: Optional[Callable[[str], None]] = None,
    want_no_speech: bool = True,
) -> Dict:
    engine = get_engine(engine_id or DEFAULT_ENGINE_ID)
    if engine is None:
        raise InferenceError(f"Unknown speech extraction engine: {engine_id}")
    model_id = model_id or engine.default_model()
    ready, reason = engine.is_ready(model_id)
    if not ready:
        raise InferenceError(reason or f"Speech extraction engine '{engine_id}' is not ready.")
    result = engine.extract(
        input_path=input_path,
        output_dir=output_dir,
        model_id=model_id,
        device=device,
        status_cb=status_cb,
        want_no_speech=want_no_speech,
    )
    speech = result.get("speech")
    if not speech or not os.path.isfile(str(speech)):
        raise InferenceError(f"Speech extractor '{engine.display_name}' did not produce a speech file.")
    if want_no_speech:
        no_speech = result.get("no_speech")
        if not no_speech or not os.path.isfile(str(no_speech)):
            raise InferenceError(f"Speech extractor '{engine.display_name}' did not produce a background (music + effects) file.")
    return result
