import logging
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from config import (
    DBS_TIGER_DNR_DIR,
    DBS_TIGER_DNR_PYTHON,
    SPEECH_EXTRACTOR_MAX_TIMEOUT_S,
    SPEECH_EXTRACTOR_MIN_TIMEOUT_S,
    STATE_DIR,
)
from speech_extractor_engines import SpeechExtractorEngine, run_backend_script

logger = logging.getLogger(__name__)

MODEL_ID = "dbs_tiger_dnr"
DBS_TIGER_DNR_MARKER = STATE_DIR / "speech_dbs_tiger_dnr.ok"

_SCRIPT = r"""
import json
import os
import sys
import traceback

import numpy as np
import soundfile as sf

MODEL_SR = 44100
CHUNK_SECONDS = 6.0
HOP_SECONDS = 3.0
BLOCK_SECONDS = 300.0
OVERLAP_SECONDS = 6.0
READ_FRAMES = 1 << 20


def status(message):
    sys.stderr.write("[status] " + str(message) + "\n")
    sys.stderr.flush()


def read_mono(path):
    with sf.SoundFile(path) as handle:
        rate = int(handle.samplerate)
        total = int(handle.frames)
        mono = np.zeros(total, dtype=np.float32)
        pos = 0
        while pos < total:
            data = handle.read(min(READ_FRAMES, total - pos), dtype="float32", always_2d=True)
            if len(data) == 0:
                break
            mono[pos:pos + len(data)] = data.mean(axis=1)
            pos += len(data)
    return mono[:pos], rate


def to_model_rate(mono, rate):
    if rate == MODEL_SR:
        return mono
    from math import gcd
    from scipy.signal import resample_poly
    divisor = gcd(rate, MODEL_SR)
    return resample_poly(mono, MODEL_SR // divisor, rate // divisor).astype(np.float32)


def separate_stream(mono, separate_block, write_speech, write_rest, block, overlap, progress):
    total = len(mono)
    ramp_up = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
    ramp_down = 1.0 - ramp_up
    carry_speech = None
    carry_rest = None
    start = 0
    while True:
        end = min(total, start + block + overlap)
        last = end >= total
        length = end - start
        stems = separate_block(mono[start:end])
        speech = np.array(stems[2], dtype=np.float32)
        rest = np.array(stems[0] + stems[1], dtype=np.float32) if write_rest is not None else None
        if carry_speech is not None:
            speech[:overlap] = speech[:overlap] * ramp_up + carry_speech
            if rest is not None:
                rest[:overlap] = rest[:overlap] * ramp_up + carry_rest
        if last:
            write_speech(speech)
            if rest is not None:
                write_rest(rest)
        else:
            keep = length - overlap
            carry_speech = speech[keep:] * ramp_down
            write_speech(speech[:keep])
            if rest is not None:
                carry_rest = rest[keep:] * ramp_down
                write_rest(rest[:keep])
        progress(min(end, total), total)
        if last:
            break
        start += block


def pick_device(requested):
    import torch
    wanted = str(requested or "auto").lower()
    if wanted == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main():
    input_json, output_json = sys.argv[1], sys.argv[2]
    with open(input_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    input_path = payload["input_path"]
    output_dir = payload["output_dir"]
    model_dir = payload["model_dir"]
    want_no_speech = bool(payload.get("want_no_speech", True))

    import torch
    from dbs.engine import separate
    from dbs.models import DBSTIGER

    device = pick_device(payload.get("device", "auto"))
    status("Loading DBS-TIGER-DnR on " + device + "…")
    model = DBSTIGER.from_pretrained(model_dir).eval().to(device)

    status("Reading audio…")
    mono, rate = read_mono(input_path)
    if len(mono) == 0:
        raise RuntimeError("The input audio file is empty.")
    if rate != MODEL_SR:
        status("Resampling " + str(rate) + " Hz → " + str(MODEL_SR) + " Hz…")
        mono = to_model_rate(mono, rate)

    os.makedirs(output_dir, exist_ok=True)
    speech_path = os.path.join(output_dir, "speech.wav")
    rest_path = os.path.join(output_dir, "no_speech.wav") if want_no_speech else None

    block = int(BLOCK_SECONDS * MODEL_SR)
    overlap = int(OVERLAP_SECONDS * MODEL_SR)
    chunk_protocol = {"mode": "chunked", "chunk_seconds": CHUNK_SECONDS, "hop_seconds": HOP_SECONDS}

    def separate_block(piece):
        mixture = torch.from_numpy(np.ascontiguousarray(piece)).to(device).view(1, 1, -1)
        with torch.inference_mode():
            result = separate(model, mixture, chunk_protocol, sample_rate=MODEL_SR)
        return result[0].float().cpu().numpy()

    last_percent = [-1]

    def progress(done, total):
        percent = int(done * 100 / max(1, total))
        if percent != last_percent[0]:
            last_percent[0] = percent
            status("Separating speech: " + str(percent) + "%")

    speech_file = sf.SoundFile(speech_path, mode="w", samplerate=MODEL_SR, channels=1, subtype="FLOAT", format="WAV")
    rest_file = None
    try:
        if rest_path:
            rest_file = sf.SoundFile(rest_path, mode="w", samplerate=MODEL_SR, channels=1, subtype="FLOAT", format="WAV")
        separate_stream(
            mono, separate_block, speech_file.write,
            rest_file.write if rest_file is not None else None,
            block, overlap, progress,
        )
    finally:
        speech_file.close()
        if rest_file is not None:
            rest_file.close()

    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "speech": speech_path,
                "no_speech": rest_path,
                "sample_rate": MODEL_SR,
                "channels": 1,
                "device": device,
            },
            handle,
            ensure_ascii=False,
        )
    status("Separation finished")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        sys.exit(1)
"""


class DBSTigerDnREngine(SpeechExtractorEngine):
    engine_id = "dbs_tiger_dnr"
    display_name = "DBS-TIGER-DnR"
    module_name = "dbs"
    venv_name = "venv_dbs_tiger_dnr"
    installer_script = "dbs_tiger_dnr.bat"

    def models(self) -> List[Tuple[str, str]]:
        return [(MODEL_ID, "DBS-TIGER-DnR (speech / music / effects)")]

    def default_model(self) -> str:
        return MODEL_ID

    def model_dir(self, model_id: str = "") -> Path:
        return Path(DBS_TIGER_DNR_DIR)

    def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
        python_path = Path(DBS_TIGER_DNR_PYTHON)
        if not python_path.is_file():
            return False, f"DBS-TIGER-DnR environment not found. Run install\\{self.installer_script}."
        model_dir = self.model_dir(model_id)
        if not (model_dir / "config.json").is_file() or not (model_dir / "model.safetensors").is_file():
            return False, f"DBS-TIGER-DnR model files not found. Run install\\{self.installer_script}."
        if not DBS_TIGER_DNR_MARKER.is_file():
            return False, f"DBS-TIGER-DnR installation is incomplete. Run install\\{self.installer_script}."
        return True, ""

    def extract(
        self,
        input_path: str,
        output_dir: str,
        model_id: str = "",
        device: str = "auto",
        status_cb: Optional[Callable[[str], None]] = None,
        want_no_speech: bool = True,
    ) -> Dict:
        os.makedirs(output_dir, exist_ok=True)
        duration = 0.0
        try:
            import soundfile as sf
            info = sf.info(input_path)
            if info.samplerate > 0:
                duration = info.frames / info.samplerate
        except Exception:
            duration = 0.0
        timeout_s = int(min(
            SPEECH_EXTRACTOR_MAX_TIMEOUT_S,
            max(SPEECH_EXTRACTOR_MIN_TIMEOUT_S, duration * 10 + 600),
        ))
        payload = {
            "input_path": str(input_path),
            "output_dir": str(output_dir),
            "model_dir": str(self.model_dir(model_id)),
            "device": str(device or "auto"),
            "want_no_speech": bool(want_no_speech),
        }
        result = run_backend_script(
            DBS_TIGER_DNR_PYTHON,
            _SCRIPT,
            payload,
            timeout_s=timeout_s,
            status_cb=status_cb,
            label="DBS-TIGER-DnR",
        )
        return {
            "speech": result.get("speech"),
            "no_speech": result.get("no_speech"),
            "sample_rate": result.get("sample_rate"),
            "channels": result.get("channels"),
            "device": result.get("device"),
        }


ENGINE_CLASS = DBSTigerDnREngine
