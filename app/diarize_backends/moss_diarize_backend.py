# moss_diarize_backend.py
from typing import Callable, Dict, List, Optional, Tuple

from asr_backends._moss_common import (
    MOSS_DISPLAY_NAME,
    moss_download,
    moss_is_ready,
    moss_model_downloaded,
    moss_models,
    run_moss,
)
from diarize_engines import DiarizeEngine, build_speaker_map
from tts_backends import InferenceError


class MossDiarizeEngine(DiarizeEngine):
    engine_id = "moss"
    display_name = MOSS_DISPLAY_NAME
    venv_name = "venv_moss"
    installer_script = "install_diarize.bat"
    shares_env_with = "moss_asr"
    supports_download = True
    requires_hf_token = False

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

    def diarize(
        self,
        audio_path: str,
        model: str,
        status_cb: Callable[[str], None],
        hf_token: Optional[str] = None,
        language: str = "",
    ) -> Dict:
        result = run_moss(
            [{"key": 0, "audio_path": audio_path}],
            "diarize",
            status_cb,
            None,
            "",
            hf_token,
        )

        if result.get("cancelled"):
            raise InferenceError("Diarization was cancelled.")

        entries = result.get("results") or []
        if not entries:
            raise InferenceError("MOSS returned no diarization result.")

        entry = entries[0]
        if not entry.get("ok"):
            raise InferenceError(str(entry.get("error") or "MOSS diarization failed."))

        segments = [
            {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "speaker": str(seg["speaker"]),
                "text": str(seg.get("text", "")),
            }
            for seg in entry.get("segments") or []
            if float(seg["end"]) > float(seg["start"])
        ]

        return {
            "segments": segments,
            "speaker_map": build_speaker_map(segments),
            "engine": self.engine_id,
        }


ENGINE_CLASS = MossDiarizeEngine
