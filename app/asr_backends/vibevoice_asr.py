# vibevoice_asr.py
from typing import Callable, Dict, List, Optional, Tuple

from asr_backends._vibevoice_common import (
    VIBEVOICE_DISPLAY_NAME,
    run_vibevoice,
    vibevoice_download,
    vibevoice_is_ready,
    vibevoice_model_downloaded,
    vibevoice_models,
)
from asr_engines import ASREngine
from tts_backends import InferenceError


class VibeVoiceASREngine(ASREngine):
    engine_id = "vibevoice"
    display_name = VIBEVOICE_DISPLAY_NAME
    venv_name = "venv_vibevoice"
    installer_script = "vibevoice.bat"
    shares_env_with = "vibevoice_diarize"
    supports_download = True

    def models(self) -> List[Tuple[str, str]]:
        return vibevoice_models()

    def is_ready(self) -> Tuple[bool, str]:
        return vibevoice_is_ready()

    def is_model_downloaded(self, model: str) -> bool:
        return vibevoice_model_downloaded()

    def download_model(
        self,
        model: str,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        vibevoice_download(progress_cb)

    def transcribe(
        self,
        items: List[Dict],
        model: str,
        status_cb: Callable[[str], None],
        item_cb: Callable[[int, Dict], None],
        cancel_flag: str,
    ) -> Dict:
        result = run_vibevoice(
            items,
            status_cb,
            item_cb,
            cancel_flag,
        )
        if not isinstance(result, dict):
            raise InferenceError("VibeVoice returned an invalid ASR result.")
        result.setdefault("engine", self.engine_id)
        return result


ENGINE_CLASS = VibeVoiceASREngine
