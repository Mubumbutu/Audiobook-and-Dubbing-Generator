from typing import Callable, Dict, List, Optional, Tuple

from asr_backends._granite_speech_4_1_2b_plus_common import DISPLAY_NAME, download_model, is_ready, model_downloaded, models, run_diarize
from diarize_engines import DiarizeEngine, build_speaker_map
from tts_backends import InferenceError


class GraniteSpeech41_2BPlusDiarizeEngine(DiarizeEngine):
    engine_id = "granite_speech_4_1_2b_plus"
    display_name = DISPLAY_NAME
    venv_name = "venv_granite_speech_4_1_2b_plus"
    installer_script = "install_diarize.bat"
    shares_env_with = "granite_speech_4_1_2b_plus"
    supports_download = True
    requires_hf_token = False

    def models(self) -> List[Tuple[str, str]]:
        return models()

    def is_ready(self) -> Tuple[bool, str]:
        return is_ready()

    def is_model_downloaded(self, model: str) -> bool:
        return model_downloaded()

    def download_model(self, model: str, progress_cb: Optional[Callable] = None) -> None:
        download_model(progress_cb)

    def diarize(self, audio_path: str, model: str, status_cb: Callable[[str], None], hf_token: Optional[str] = None, language: str = "") -> Dict:
        result = run_diarize(audio_path, status_cb, language)
        if result.get("cancelled"):
            raise InferenceError("Granite diarization was cancelled.")
        segments = [
            {"start": float(seg["start"]), "end": float(seg["end"]), "speaker": str(seg["speaker"]), "text": str(seg.get("text") or "")}
            for seg in result.get("segments") or []
            if float(seg.get("end", 0)) > float(seg.get("start", 0))
        ]
        if not segments:
            raise InferenceError("Granite returned no timed speaker segments.")
        return {"segments": segments, "speaker_map": build_speaker_map(segments), "engine": self.engine_id}


ENGINE_CLASS = GraniteSpeech41_2BPlusDiarizeEngine
