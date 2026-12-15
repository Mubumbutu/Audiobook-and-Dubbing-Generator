from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from alignment_engines import AlignmentEngine
from asr_backends import _cohere_transcribe_2_common as common
from config import (
    COHERE_TRANSCRIBE_2_DIR,
    COHERE_TRANSCRIBE_2_MODEL_ID,
    COHERE_TRANSCRIBE_2_PYTHON,
)


class CohereTranscribe2AlignmentEngine(AlignmentEngine):
    engine_id = "cohere_transcribe_2"
    display_name = "Cohere Transcribe 2 (native timestamps / forced alignment)"
    module_name = "cohere_transcribe_2_align_backend"
    venv_name = "venv_cohere_transcribe_2"
    installer_script = "cohere_transcribe_2.bat"
    shares_env_with = "cohere_transcribe_2"

    def models(self) -> List[Tuple[str, str]]:
        return [(COHERE_TRANSCRIBE_2_MODEL_ID, "Cohere Transcribe 2")]

    def model_dir(self, model_id: str = "") -> Path:
        return Path(COHERE_TRANSCRIBE_2_DIR)

    def venv_python(self) -> Path:
        return Path(COHERE_TRANSCRIBE_2_PYTHON)

    def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
        ready, reason = common.is_ready()
        if not ready:
            return ready, reason
        if not common.model_downloaded():
            return False, "Cohere Transcribe 2 model is missing. Run install\\cohere_transcribe_2.bat."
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


ENGINE_CLASS = CohereTranscribe2AlignmentEngine
