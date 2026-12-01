# granite_speech_4_1_2b_plus_asr_backend.py
from typing import Callable, Dict, List, Optional, Tuple

from asr_backends import _granite_speech_4_1_2b_plus_common as common
from asr_engines import ASREngine


class GraniteSpeech41_2BPlusASREngine(ASREngine):
    engine_id = "granite_speech_4_1_2b_plus"
    display_name = common.DISPLAY_NAME
    venv_name = "venv_granite_speech_4_1_2b_plus"
    installer_script = "granite_speech_4_1_2b_plus.bat"
    shares_env_with = "granite_speech_4_1_2b_plus_alignment_and_diarization"
    supports_download = True

    def models(self) -> List[Tuple[str, str]]:
        return common.models()

    def is_ready(self) -> Tuple[bool, str]:
        return common.is_ready()

    def is_model_downloaded(self, model: str) -> bool:
        return common.model_downloaded()

    def download_model(self, model: str, progress_cb: Optional[Callable] = None) -> None:
        common.download_model(progress_cb)

    def transcribe(self, items: List[Dict], model: str, status_cb: Callable[[str], None], item_cb: Callable[[int, Dict], None], cancel_flag: str) -> Dict:
        return common.run_asr(items, model, status_cb, item_cb, cancel_flag)


ENGINE_CLASS = GraniteSpeech41_2BPlusASREngine
