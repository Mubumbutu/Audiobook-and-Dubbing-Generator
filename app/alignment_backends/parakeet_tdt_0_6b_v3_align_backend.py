# parakeet_tdt_0_6b_v3_align_backend.py
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from alignment_engines import AlignmentEngine
from asr_backends import _parakeet_tdt_0_6b_v3_common as common
from config import PARAKEET_DIR, PARAKEET_MODEL_ID, PARAKEET_PYTHON


class ParakeetTDTAlignmentEngine(AlignmentEngine):
    engine_id = "parakeet_tdt"
    display_name = "Parakeet TDT 0.6B v3 (ASR timestamps)"
    module_name = "parakeet_tdt_0_6b_v3_align_backend"
    venv_name = "venv_parakeet"
    installer_script = "install_alignment.bat"
    shares_env_with = "parakeet"

    def models(self) -> List[Tuple[str, str]]:
        return [(PARAKEET_MODEL_ID, "Parakeet TDT 0.6B v3")]

    def model_dir(self, model_id: str = "") -> Path:
        return Path(PARAKEET_DIR)

    def venv_python(self) -> Path:
        return Path(PARAKEET_PYTHON)

    def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
        ready, reason = common.is_ready()
        if not ready:
            return False, reason
        if not common.model_downloaded():
            return (
                False,
                "Parakeet model is not downloaded or is incomplete. "
                "Run install\\parakeet_tdt_0_6b_v3.bat.",
            )
        return True, ""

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
        ready, reason = self.is_ready(model)
        if not ready:
            raise RuntimeError(reason)
        return common.run_alignment(
            items,
            model,
            language,
            device,
            status_cb,
            item_cb,
            cancel_flag,
            options,
        )


ENGINE_CLASS = ParakeetTDTAlignmentEngine
