from typing import Callable, Dict, List, Optional, Tuple

from asr_backends import _cohere_transcribe_2_common as common
from asr_engines import ASREngine


class CohereTranscribe2ASREngine(ASREngine):
    engine_id = "cohere_transcribe_2"
    display_name = common.DISPLAY_NAME
    venv_name = "venv_cohere_transcribe_2"
    installer_script = "cohere_transcribe_2.bat"
    shares_env_with = "cohere_transcribe_2"
    supports_download = True
    supported_languages = common.SUPPORTED_LANGUAGES

    def models(self) -> List[Tuple[str, str]]:
        return common.models()

    def is_ready(self) -> Tuple[bool, str]:
        return common.is_ready()

    def is_model_downloaded(self, model: str) -> bool:
        return common.model_downloaded()

    def download_model(self, model: str, progress_cb: Optional[Callable] = None) -> None:
        common.download_model(progress_cb)

    def transcribe(
        self,
        items: List[Dict],
        model: str,
        status_cb: Callable[[str], None],
        item_cb: Callable[[int, Dict], None],
        cancel_flag: str,
    ) -> Dict:
        return common.run_asr(items, model, status_cb, item_cb, cancel_flag)


ENGINE_CLASS = CohereTranscribe2ASREngine
