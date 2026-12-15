# omni_asr_backend.py
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
from typing import Callable, Dict, List, Optional, Tuple

from config import ROOT_DIR, STATE_DIR
from tts_backends import InferenceError
from asr_engines import ASREngine

logger = logging.getLogger(__name__)

WSL_DISTRO = "Ubuntu"
WSL_VENV_PYTHON = "$HOME/omnilingual_asr/venv/bin/python"
OMNILINGUAL_MARKER = STATE_DIR / "omnilingual_wsl.ok"
OMNILINGUAL_TIMEOUT_S = 1800
OMNILINGUAL_SECONDS_PER_ITEM = 60
OMNILINGUAL_DEFAULT_MODEL = "omniASR_CTC_1B_v2"

OMNILINGUAL_MODELS = [
    ("omniASR_CTC_300M_v2", "CTC 300M v2 (fastest, ~2 GB VRAM)"),
    ("omniASR_CTC_1B_v2", "CTC 1B v2 (fast, ~3 GB VRAM)"),
    ("omniASR_CTC_3B_v2", "CTC 3B v2 (higher accuracy, ~8 GB VRAM)"),
    ("omniASR_CTC_7B_v2", "CTC 7B v2 (highest CTC, ~15 GB VRAM)"),
    ("omniASR_LLM_300M_v2", "LLM 300M v2 (~5 GB VRAM)"),
    ("omniASR_LLM_1B_v2", "LLM 1B v2 (~6 GB VRAM)"),
    ("omniASR_LLM_3B_v2", "LLM 3B v2 (~10 GB VRAM)"),
    ("omniASR_LLM_7B_v2", "LLM 7B v2 (most accurate, ~17 GB VRAM)"),
    ("omniASR_LLM_Unlimited_300M_v2", "LLM Unlimited 300M v2 (~5 GB VRAM)"),
    ("omniASR_LLM_Unlimited_1B_v2", "LLM Unlimited 1B v2 (~6 GB VRAM)"),
    ("omniASR_LLM_Unlimited_3B_v2", "LLM Unlimited 3B v2 (~10 GB VRAM)"),
    ("omniASR_LLM_Unlimited_7B_v2", "LLM Unlimited 7B v2 (~17 GB VRAM)"),
]

OMNILINGUAL_LANGUAGE_MAP: Dict[str, str] = {
    "en": "eng_Latn",
    "pl": "pol_Latn",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl",
    "nl": "nld_Latn",
    "cs": "ces_Latn",
    "sk": "slk_Latn",
    "hu": "hun_Latn",
    "tr": "tur_Latn",
    "ar": "arb_Arab",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "zh": "cmn_Hans",
    "sv": "swe_Latn",
    "fi": "fin_Latn",
    "da": "dan_Latn",
    "no": "nob_Latn",
    "nb": "nob_Latn",
    "ro": "ron_Latn",
    "sl": "slv_Latn",
    "lv": "lvs_Latn",
    "lt": "lit_Latn",
    "sr": "srp_Cyrl",
    "hr": "hrv_Latn",
    "bg": "bul_Cyrl",
    "el": "ell_Grek",
    "id": "ind_Latn",
    "vi": "vie_Latn",
    "th": "tha_Thai",
    "he": "heb_Hebr",
    "fa": "pes_Arab",
    "ca": "cat_Latn",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "et": "est_Latn",
}


def map_language(code: str) -> Optional[str]:
    value = (code or "").strip()
    if re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", value):
        return value
    base = value.replace("-", "_").split("_")[0].lower()
    return OMNILINGUAL_LANGUAGE_MAP.get(base)


def win_to_wsl_path(path: str) -> str:
    absolute = os.path.abspath(path)
    drive, rest = os.path.splitdrive(absolute)
    if len(drive) == 2 and drive[1] == ":":
        return "/mnt/" + drive[0].lower() + rest.replace("\\", "/")
    raise InferenceError(f"Path cannot be mapped to WSL: {path}")


def _popen_kwargs() -> Dict:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def _terminate_remote() -> None:
    try:
        subprocess.run(
            ["wsl", "-d", WSL_DISTRO, "--", "pkill", "-f", "omnilingual_worker_"],
            capture_output=True,
            timeout=20,
            **_popen_kwargs(),
        )
    except Exception:
        pass


_OMNILINGUAL_SCRIPT = r"""
import sys
import os
import json
import shutil
import tempfile
import traceback
import numpy as np

CHUNK_SECONDS = 30.0
SEARCH_SECONDS = 2.0
MAX_SINGLE_SECONDS = 35.0


def status(msg):
    sys.stderr.write("[status] " + msg + "\n")
    sys.stderr.flush()


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def emit_item(obj):
    status("item:" + json.dumps(obj, ensure_ascii=False))


def split_points(audio, sr):
    total = len(audio)
    points = [0]
    frame = max(1, int(sr * 0.05))
    while total - points[-1] > MAX_SINGLE_SECONDS * sr:
        target = points[-1] + int(CHUNK_SECONDS * sr)
        lo = max(points[-1] + frame, target - int(SEARCH_SECONDS * sr))
        hi = min(total - frame, target + int(SEARCH_SECONDS * sr))
        best = target
        if hi > lo:
            n = (hi - lo) // frame
            if n > 0:
                seg = audio[lo:lo + n * frame].reshape(n, frame).astype(np.float64)
                energy = np.sqrt((seg ** 2).mean(axis=1))
                best = lo + int(np.argmin(energy)) * frame + frame // 2
        points.append(int(best))
    points.append(total)
    return points


def transcribe_one(pipeline, use_lang, unlimited, path, lang, tmp_root):
    import soundfile as sf
    info = sf.info(path)
    duration = info.frames / float(info.samplerate)
    if unlimited or duration <= MAX_SINGLE_SECONDS:
        paths = [path]
    else:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        points = split_points(audio, sr)
        paths = []
        for i in range(len(points) - 1):
            chunk_path = os.path.join(tmp_root, "chunk_%03d.wav" % i)
            sf.write(chunk_path, audio[points[i]:points[i + 1]], sr, subtype="PCM_16")
            paths.append(chunk_path)
    kwargs = {"batch_size": 1}
    if use_lang:
        kwargs["lang"] = [lang] * len(paths)
    texts = pipeline.transcribe(paths, **kwargs)
    joined = " ".join(str(t).strip() for t in texts if str(t).strip())
    return joined.strip(), duration


def main():
    in_json, cancel_flag, out_json = sys.argv[1:4]
    with open(in_json, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    model_card = payload["model"]
    items = payload["items"]
    use_lang = "LLM" in model_card
    unlimited = "Unlimited" in model_card

    status("Importing Omnilingual ASR…")
    import torch
    log("torch " + str(torch.__version__) + " cuda=" + str(torch.cuda.is_available()))
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    supported = None
    try:
        from omnilingual_asr.models.wav2vec2_llama.lang_ids import supported_langs
        supported = set(supported_langs)
    except Exception:
        log("Language list unavailable, skipping language validation")

    status("Loading Omnilingual ASR model (" + model_card + ")…")
    pipeline = ASRInferencePipeline(model_card=model_card)

    results = []
    cancelled = False
    total = len(items)

    for number, it in enumerate(items, 1):
        if os.path.exists(cancel_flag):
            cancelled = True
            break
        lang = it.get("lang")
        entry = {
            "key": it["key"],
            "ok": False,
            "text": "",
            "language": lang or "",
            "model": model_card,
        }
        status("Recognizing " + str(number) + "/" + str(total) + "…")
        tmp_root = tempfile.mkdtemp(prefix="omnilingual_chunks_")
        try:
            if use_lang and not lang:
                raise RuntimeError(
                    "Language '" + str(it.get("app_language")) + "' has no Omnilingual mapping."
                )
            if use_lang and supported is not None and lang not in supported:
                raise RuntimeError("Language '" + str(lang) + "' is not supported by this model.")
            text, duration = transcribe_one(
                pipeline, use_lang, unlimited, it["audio_path"], lang, tmp_root
            )
            entry["ok"] = True
            entry["text"] = text
            entry["duration"] = round(duration, 3)
        except Exception as exc:
            log(traceback.format_exc())
            entry["error"] = str(exc)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
        results.append(entry)
        emit_item(entry)

    try:
        del pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({"results": results, "cancelled": cancelled}, fh, ensure_ascii=False)
    status("Omnilingual ASR finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
"""


def _run_wsl_script(
    script_source: str,
    args: List[str],
    timeout_s: int,
    progress_cb: Optional[Callable[[str], None]],
) -> dict:
    script_fd, script_path = tempfile.mkstemp(suffix=".py", prefix="omnilingual_worker_")
    json_fd, json_path = tempfile.mkstemp(suffix=".json", prefix="omnilingual_result_")
    os.close(json_fd)

    proc = None
    timer = None
    timed_out = threading.Event()
    stderr_tail: List[str] = []

    def _kill() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    def _drain_stdout(stream) -> None:
        try:
            for out_line in stream:
                out_line = out_line.rstrip("\r\n")
                if out_line:
                    logger.info(out_line)
        except Exception:
            pass

    try:
        with os.fdopen(script_fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(script_source)

        quoted = [
            shlex.quote(argument)
            for argument in [win_to_wsl_path(script_path)]
            + [str(value) for value in args]
            + [win_to_wsl_path(json_path)]
        ]
        command = (
            "PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8 "
            + WSL_VENV_PYTHON
            + " "
            + " ".join(quoted)
        )
        cmd = ["wsl", "-d", WSL_DISTRO, "--", "bash", "-lc", command]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **_popen_kwargs(),
        )

        timer = threading.Timer(timeout_s, _kill)
        timer.daemon = True
        timer.start()

        stdout_thread = threading.Thread(target=_drain_stdout, args=(proc.stdout,), daemon=True)
        stdout_thread.start()

        for raw_line in proc.stderr:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            logger.info(line)
            stderr_tail.append(line)
            if len(stderr_tail) > 20:
                stderr_tail.pop(0)
            if progress_cb and line.startswith("[status] "):
                progress_cb(line[len("[status] "):])

        proc.wait()
        stdout_thread.join(timeout=5)

        if timed_out.is_set():
            raise InferenceError(
                f"Omnilingual ASR subprocess exceeded the time limit of {timeout_s} s and was terminated."
            )

        if proc.returncode != 0:
            last = "\n".join(stderr_tail) or "(no logs)"
            raise InferenceError(
                f"Omnilingual ASR subprocess error (code {proc.returncode}).\n\n{last}"
            )

        with open(json_path, "r", encoding="utf-8") as fh:
            raw = fh.read().strip()

        if not raw:
            raise InferenceError("Omnilingual ASR subprocess returned no result.")

        return json.loads(raw)
    finally:
        if timer is not None:
            timer.cancel()

        hard_stop = timed_out.is_set()

        if proc is not None and proc.poll() is None:
            hard_stop = True
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass

        if hard_stop:
            _terminate_remote()

        for temporary_path in (script_path, json_path):
            try:
                if os.path.exists(temporary_path):
                    os.unlink(temporary_path)
            except OSError:
                pass


class OmnilingualEngine(ASREngine):
    engine_id = "omnilingual"
    display_name = "Omnilingual ASR (WSL2)"
    installer_script = "install_asr.bat"
    runtime = "WSL2"

    def models(self) -> List[Tuple[str, str]]:
        return list(OMNILINGUAL_MODELS)

    def default_model(self) -> str:
        return OMNILINGUAL_DEFAULT_MODEL

    def is_ready(self) -> Tuple[bool, str]:
        if os.name != "nt":
            return False, "Omnilingual ASR integration requires Windows with WSL2."
        if shutil.which("wsl") is None:
            return False, "WSL is not available on this system."
        if not OMNILINGUAL_MARKER.exists():
            return False, "Omnilingual ASR is not installed. Run install\\install_asr.bat and select Omnilingual ASR."
        return True, ""

    def transcribe(
        self,
        items: List[Dict],
        model: str,
        status_cb: Callable[[str], None],
        item_cb: Callable[[int, Dict], None],
        cancel_flag: str,
    ) -> Dict:
        ready, reason = self.is_ready()
        if not ready:
            raise InferenceError(reason)

        in_fd, in_path = tempfile.mkstemp(suffix=".json", prefix="omnilingual_in_")
        os.close(in_fd)

        try:
            payload = {
                "model": model or self.default_model(),
                "items": [
                    {
                        "key": item["key"],
                        "audio_path": win_to_wsl_path(item["audio_path"]),
                        "lang": map_language(item.get("language") or ""),
                        "app_language": item.get("language") or "",
                    }
                    for item in items
                ],
            }

            with open(in_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)

            def on_status(message: str) -> None:
                if message.startswith("item:"):
                    try:
                        item = json.loads(message[5:])
                        item_cb(int(item.get("key", -1)), item)
                        return
                    except Exception:
                        pass
                status_cb(message)

            timeout = OMNILINGUAL_TIMEOUT_S + OMNILINGUAL_SECONDS_PER_ITEM * len(items)
            return _run_wsl_script(
                _OMNILINGUAL_SCRIPT,
                [win_to_wsl_path(in_path), win_to_wsl_path(cancel_flag)],
                timeout,
                on_status,
            )
        finally:
            try:
                if os.path.exists(in_path):
                    os.remove(in_path)
            except OSError:
                pass


ENGINE_CLASS = OmnilingualEngine
