# whisper_diarize_backend.py
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from asr_backends.whisperx_backend import _run_asr_script
from config import (
    DIARIZATION_REPO,
    DIARIZATION_TIMEOUT_S,
    STATE_DIR,
    WHISPERX_PYTHON,
)
from diarize_engines import DiarizeEngine
from tts_backends import InferenceError

_DIARIZE_SCRIPT = r"""
import sys
import os
import json
import warnings
import traceback
import numpy as np

warnings.filterwarnings("ignore", message="In 2.9, this function")
warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")


def status(msg):
    sys.stderr.write("[status] " + msg + "\n")
    sys.stderr.flush()


def extract_annotation(raw_result):
    if hasattr(raw_result, "itertracks"):
        return raw_result
    for attr in ("diarization", "annotation", "output", "result"):
        candidate = getattr(raw_result, attr, None)
        if candidate is not None and hasattr(candidate, "itertracks"):
            return candidate
    for attr in vars(raw_result):
        candidate = getattr(raw_result, attr, None)
        if candidate is not None and hasattr(candidate, "itertracks"):
            return candidate
    raise RuntimeError(
        f"Cannot find Annotation in DiarizeOutput.\n"
        f"Type: {type(raw_result)}\n"
        f"Attributes: {list(vars(raw_result).keys())}"
    )


def main():
    audio_path, device, repo_id, out_json = sys.argv[1:5]
    token = os.environ.get("HF_TOKEN") or None

    import torch
    import soundfile as sf
    from pyannote.audio import Pipeline
    from pyannote.audio.core.task import (
        Problem,
        Resolution,
        Specifications,
    )
    from torch.torch_version import TorchVersion

    status("Loading speaker diarization model (" + repo_id + ")…")

    allowed_classes = [
        TorchVersion,
        Specifications,
        Problem,
        Resolution,
    ]

    with torch.serialization.safe_globals(allowed_classes):
        try:
            pipeline = Pipeline.from_pretrained(repo_id, token=token)
        except TypeError:
            pipeline = Pipeline.from_pretrained(
                repo_id, use_auth_token=token
            )

    if pipeline is None:
        raise RuntimeError(
            "Could not load the diarization pipeline. Check the HuggingFace token "
            "and accept the user conditions of the pyannote models."
        )

    if device in ("cuda", "auto") and torch.cuda.is_available():
        pipeline = pipeline.to(torch.device("cuda"))

    status("Loading audio for diarization…")

    audio, sr = sf.read(audio_path, dtype="float32")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(int(sr), 16000)
        audio = resample_poly(
            audio, 16000 // g, int(sr) // g
        )
        sr = 16000

    audio = np.ascontiguousarray(audio, dtype=np.float32)

    waveform = torch.from_numpy(audio).unsqueeze(0)
    audio_input = {
        "waveform": waveform,
        "sample_rate": int(sr),
    }

    status("Running speaker diarization — please wait…")

    raw_result = pipeline(audio_input)

    status(
        "Processing diarization output (type: " + type(raw_result).__name__ + ")…"
    )

    diarization = extract_annotation(raw_result)

    segments = []
    speaker_durations = {}

    for segment, _, label in diarization.itertracks(yield_label=True):
        dur = segment.end - segment.start

        segments.append({
            "start": float(segment.start),
            "end": float(segment.end),
            "speaker": label,
        })

        speaker_durations[label] = (
            speaker_durations.get(label, 0.0) + dur
        )

    sorted_spk = sorted(
        speaker_durations.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    speaker_map = {
        orig: "Person " + str(i + 1)
        for i, (orig, _) in enumerate(sorted_spk)
    }

    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "segments": segments,
                "speaker_map": speaker_map,
            },
            fh,
            ensure_ascii=False,
        )

    status("Diarization finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
"""


class WhisperXDiarizeEngine(DiarizeEngine):
    engine_id = "whisperx"
    display_name = "WhisperX (pyannote)"
    venv_name = "venv_whisperx"
    installer_script = "install_diarize.bat"
    shares_env_with = "whisperx"
    supports_download = False
    requires_hf_token = True

    def models(self) -> List[Tuple[str, str]]:
        return [(DIARIZATION_REPO, "pyannote speaker-diarization-3.1")]

    def is_ready(self) -> Tuple[bool, str]:
        python_path = Path(WHISPERX_PYTHON)
        marker = Path(STATE_DIR) / "whisperx.ok"
        legacy_marker = python_path.parent.parent / ".whisperx_ok"
        if not python_path.is_file():
            return False, (
                f"WhisperX environment not found:\n{python_path}\n\n"
                "Run install\\install_diarize.bat and select WhisperX."
            )
        if not (marker.is_file() or legacy_marker.is_file()):
            return False, (
                "WhisperX environment is incomplete. "
                "Run install\\install_diarize.bat and select WhisperX."
            )
        return True, ""

    def diarize(
        self,
        audio_path: str,
        model: str,
        status_cb: Callable[[str], None],
        hf_token: Optional[str] = None,
        language: str = "",
    ) -> Dict:
        ready, reason = self.is_ready()
        if not ready:
            raise InferenceError(reason)
        if not hf_token:
            raise InferenceError("pyannote diarization requires a HuggingFace token.")

        result = _run_asr_script(
            _DIARIZE_SCRIPT,
            [audio_path, "auto", model or DIARIZATION_REPO],
            DIARIZATION_TIMEOUT_S,
            hf_token,
            status_cb,
        )
        result.setdefault("segments", [])
        result.setdefault("speaker_map", {})
        result["engine"] = self.engine_id
        return result


ENGINE_CLASS = WhisperXDiarizeEngine
