# moss_asr_backend.py
from typing import Callable, Dict, List, Optional, Tuple

from asr_backends._moss_common import (
    MOSS_DISPLAY_NAME,
    moss_download,
    moss_is_ready,
    moss_model_downloaded,
    moss_models,
    run_moss,
)
from asr_engines import ASREngine
from tts_backends import InferenceError


class MossASREngine(ASREngine):
    engine_id = "moss"
    display_name = MOSS_DISPLAY_NAME
    venv_name = "venv_moss"
    installer_script = "install_asr.bat"
    shares_env_with = "moss_diarize"
    supports_download = True

    def models(self) -> List[Tuple[str, str]]:
        return moss_models()

    def is_ready(self) -> Tuple[bool, str]:
        return moss_is_ready()

    def is_model_downloaded(self, model: str) -> bool:
        return moss_model_downloaded()

    def download_model(
        self,
        model: str,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        moss_download(progress_cb)

    def transcribe(
        self,
        items: List[Dict],
        model: str,
        status_cb: Callable[[str], None],
        item_cb: Callable[[int, Dict], None],
        cancel_flag: str,
    ) -> Dict:
        result = run_moss(items, "asr", status_cb, item_cb, cancel_flag)
        if not isinstance(result, dict):
            raise InferenceError("MOSS returned an invalid result.")
        result.setdefault("engine", self.engine_id)
        return result


ENGINE_CLASS = MossASREngine
