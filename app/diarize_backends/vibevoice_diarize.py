from typing import Callable, Dict, List, Optional, Tuple

from asr_backends._vibevoice_common import (
    VIBEVOICE_DISPLAY_NAME,
    run_vibevoice,
    vibevoice_download,
    vibevoice_is_ready,
    vibevoice_model_downloaded,
    vibevoice_models,
)
from diarize_engines import DiarizeEngine, build_speaker_map
from tts_backends import InferenceError


class VibeVoiceDiarizeEngine(DiarizeEngine):
    engine_id = "vibevoice"
    display_name = "VibeVoice-ASR (ASR + diarization)"
    venv_name = "venv_vibevoice"
    installer_script = "vibevoice.bat"
    shares_env_with = "vibevoice"
    supports_download = True
    requires_hf_token = False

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

    def diarize(
        self,
        audio_path: str,
        model: str,
        status_cb: Callable[[str], None],
        hf_token: Optional[str] = None,
        language: str = "",
    ) -> Dict:
        result = run_vibevoice(
            [{"key": 0, "audio_path": audio_path}],
            status_cb,
            None,
            "",
        )
        if result.get("cancelled"):
            raise InferenceError("VibeVoice diarization was cancelled.")

        entries = result.get("results") or []
        if not entries:
            raise InferenceError("VibeVoice returned no diarization result.")

        entry = entries[0]
        if not entry.get("ok"):
            raise InferenceError(
                str(entry.get("error") or "VibeVoice diarization failed.")
            )

        segments = [
            {
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "speaker": str(segment.get("speaker", "")).strip(),
                "text": str(segment.get("text", "")),
            }
            for segment in entry.get("segments") or []
            if float(segment.get("end", 0.0)) > float(segment.get("start", 0.0))
            and str(segment.get("speaker", "")).strip()
        ]

        if not segments:
            raise InferenceError(
                "VibeVoice returned no speaker-labelled segments."
            )

        return {
            "segments": segments,
            "speaker_map": build_speaker_map(segments),
            "engine": self.engine_id,
        }


ENGINE_CLASS = VibeVoiceDiarizeEngine
