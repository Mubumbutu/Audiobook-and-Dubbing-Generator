# granite_speech_4_1_2b_plus_align_backend.py
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from alignment_engines import AlignmentEngine
from asr_backends._granite_speech_4_1_2b_plus_common import run_alignment
from config import GRANITE_SPEECH_4_1_2B_PLUS_DIR, GRANITE_SPEECH_4_1_2B_PLUS_MODEL_ID, GRANITE_SPEECH_4_1_2B_PLUS_PYTHON, STATE_DIR


class GraniteSpeech41_2BPlusAlignmentEngine(AlignmentEngine):
    engine_id = "granite_speech_4_1_2b_plus"
    display_name = "Granite Speech 4.1 2B Plus (word timestamps)"
    module_name = "granite_speech_4_1_2b_plus_align_backend"
    venv_name = "venv_granite_speech_4_1_2b_plus"
    installer_script = "install_alignment.bat"
    shares_env_with = "granite_speech_4_1_2b_plus"

    def models(self) -> List[Tuple[str, str]]:
        return [(GRANITE_SPEECH_4_1_2B_PLUS_MODEL_ID, "Granite Speech 4.1 2B Plus")]

    def model_dir(self, model_id: str = "") -> Path:
        return Path(GRANITE_SPEECH_4_1_2B_PLUS_DIR)

    def venv_python(self) -> Path:
        return Path(GRANITE_SPEECH_4_1_2B_PLUS_PYTHON)

    def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
        marker = Path(STATE_DIR) / "granite_speech_4_1_2b_plus.ok"
        if not self.venv_python().is_file():
            return False, f"Granite environment not found: {self.venv_python()}\nRun install\\granite_speech_4_1_2b_plus.bat."
        if not marker.is_file() or not (self.model_dir() / "config.json").is_file():
            return False, "Granite environment/model is incomplete. Run install\\granite_speech_4_1_2b_plus.bat."
        return True, ""

    def align(self, items: List[Dict], model: str = "", language: str = "", device: str = "cpu", status_cb: Optional[Callable[[str], None]] = None, item_cb: Optional[Callable[[int, Dict], None]] = None, cancel_flag: str = "", options: Optional[Dict] = None) -> Dict:
        ready, reason = self.is_ready(model)
        if not ready:
            raise RuntimeError(reason)
        return run_alignment(items, model, language, device, status_cb, item_cb, cancel_flag, options)


ENGINE_CLASS = GraniteSpeech41_2BPlusAlignmentEngine
