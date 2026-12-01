from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from alignment_engines import AlignmentEngine
from asr_backends._crisperwhisper_2_0_common import run_alignment
from config import CRISPERWHISPER_2_0_DIR, CRISPERWHISPER_2_0_MODEL_ID, CRISPERWHISPER_2_0_PYTHON, STATE_DIR


class CrisperWhisper20AlignmentEngine(AlignmentEngine):
    engine_id = "crisperwhisper_2_0"
    display_name = "CrisperWhisper 2.0 Large Forced Alignment"
    module_name = "crisperwhisper_2_0_align_backend"
    venv_name = "venv_crisperwhisper_2_0"
    installer_script = "install_alignment.bat"
    shares_env_with = "crisperwhisper_2_0"

    def models(self) -> List[Tuple[str, str]]:
        return [(CRISPERWHISPER_2_0_MODEL_ID, "CrisperWhisper 2.0 Large")]

    def model_dir(self, model_id: str = "") -> Path:
        return Path(CRISPERWHISPER_2_0_DIR)

    def venv_python(self) -> Path:
        return Path(CRISPERWHISPER_2_0_PYTHON)

    def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
        marker = Path(STATE_DIR) / "crisperwhisper_2_0.ok"
        if not self.venv_python().is_file():
            return False, f"CrisperWhisper environment not found: {self.venv_python()}\nRun install\\crisperwhisper_2_0.bat."
        if not marker.is_file() or not (self.model_dir() / "config.json").is_file():
            return False, "CrisperWhisper environment/model is incomplete. Run install\\crisperwhisper_2_0.bat."
        return True, ""

    def align(self, items: List[Dict], model: str = "", language: str = "", device: str = "cpu", status_cb: Optional[Callable[[str], None]] = None, item_cb: Optional[Callable[[int, Dict], None]] = None, cancel_flag: str = "", options: Optional[Dict] = None) -> Dict:
        ready, reason = self.is_ready(model)
        if not ready:
            raise RuntimeError(reason)
        return run_alignment(items, model, language, device, status_cb, item_cb, cancel_flag, options)


ENGINE_CLASS = CrisperWhisper20AlignmentEngine
