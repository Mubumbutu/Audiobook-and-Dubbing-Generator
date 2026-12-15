# canary_1b_v2_align_backend.py
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from alignment_engines import AlignmentEngine
from asr_backends._canary_1b_v2_common import is_alignment_ready, models, run_alignment
from config import CANARY_1B_V2_DIR, CANARY_1B_V2_PYTHON, STATE_DIR


class Canary1BV2AlignmentEngine(AlignmentEngine):
    engine_id = "canary_1b_v2"
    display_name = "NVIDIA Canary-1B-v2 (ASR timestamp projection)"
    module_name = "canary_1b_v2_align_backend"
    venv_name = "venv_canary_1b_v2"
    installer_script = "canary_1b_v2.bat"
    shares_env_with = "canary_1b_v2"

    def models(self) -> List[Tuple[str, str]]:
        return models()

    def model_dir(self, model_id: str = "") -> Path:
        return Path(CANARY_1B_V2_DIR)

    def venv_python(self) -> Path:
        return Path(CANARY_1B_V2_PYTHON)

    def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
        return is_alignment_ready()

    def align(self, items: List[Dict], model: str = "", language: str = "", device: str = "cpu", status_cb: Optional[Callable[[str], None]] = None, item_cb: Optional[Callable[[int, Dict], None]] = None, cancel_flag: str = "", options: Optional[Dict] = None) -> Dict:
        return run_alignment(items, model, language, device, status_cb, item_cb, cancel_flag, options)


ENGINE_CLASS = Canary1BV2AlignmentEngine
