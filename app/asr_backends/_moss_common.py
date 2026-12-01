# _moss_common.py
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from huggingface_hub import snapshot_download

from asr_backends.whisperx_backend import _run_asr_script
from config import (
    MOSS_DIR,
    MOSS_MAX_NEW_TOKENS,
    MOSS_MODEL_ID,
    MOSS_PYTHON,
    MOSS_REPO,
    MOSS_SECONDS_PER_ITEM,
    MOSS_SIZE_MB,
    MOSS_TIMEOUT_S,
    STATE_DIR,
)
from tts_backends import InferenceError

logger = logging.getLogger(__name__)

MOSS_DISPLAY_NAME = "MOSS-Transcribe-Diarize"
MOSS_INSTALL_HINT = "install\\install_asr.bat or install\\install_diarize.bat (option MOSS)"


def moss_models() -> List[Tuple[str, str]]:
    return [(MOSS_MODEL_ID, f"MOSS-Transcribe-Diarize 0.9B {MOSS_SIZE_MB}".strip())]


def moss_is_ready() -> Tuple[bool, str]:
    python_path = Path(MOSS_PYTHON)
    marker = Path(STATE_DIR) / "moss.ok"
    if not python_path.is_file():
        return False, (
            f"MOSS environment not found:\n{python_path}\n\n"
            f"Run {MOSS_INSTALL_HINT}."
        )
    if not marker.is_file():
        return False, (
            f"MOSS environment is incomplete. Run {MOSS_INSTALL_HINT}."
        )
    return True, ""


def moss_model_downloaded() -> bool:
    model_dir = Path(MOSS_DIR)
    if not (model_dir / "config.json").is_file():
        return False
    return any(model_dir.glob("*.safetensors")) or any(model_dir.glob("*.bin"))


def moss_download(progress_cb: Optional[Callable] = None) -> None:
    Path(MOSS_DIR).mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(f"Downloading {MOSS_DISPLAY_NAME}…", 0.0)
    snapshot_download(repo_id=MOSS_REPO, local_dir=str(MOSS_DIR))
    if progress_cb:
        progress_cb(f"✓ {MOSS_DISPLAY_NAME} downloaded!", 1.0)


_MOSS_SCRIPT = r"""
import sys
import os
import re
import json
import traceback


def status(message):
    sys.stderr.write("[status] " + str(message) + "\n")
    sys.stderr.flush()


def log(message):
    sys.stderr.write(str(message) + "\n")
    sys.stderr.flush()


def emit_item(item):
    status("item:" + json.dumps(item, ensure_ascii=False))


SEGMENT_RE = re.compile(
    r"\[(\d+(?:\.\d+)?)\]\s*\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]", re.S
)


def regex_parse(text):
    out = []
    for match in SEGMENT_RE.finditer(text):
        out.append({
            "start": float(match.group(1)),
            "end": float(match.group(4)),
            "speaker": match.group(2),
            "text": match.group(3).strip(),
        })
    return out


def parse_segments(text):
    try:
        from moss_transcribe_diarize import parse_transcript
        out = []
        for seg in parse_transcript(text):
            out.append({
                "start": float(seg.start),
                "end": float(seg.end),
                "speaker": str(seg.speaker).strip("[] "),
                "text": str(seg.text).strip(),
            })
        if out:
            return out
    except Exception:
        log("parse_transcript failed, using fallback parser")
        log(traceback.format_exc())
    return regex_parse(text)


def plain_text(text, segments):
    if segments:
        return " ".join(s["text"] for s in segments if s["text"]).strip()
    return re.sub(r"\[[^\]]*\]", "", text).strip()


def main():
    input_json, cancel_flag, output_json = sys.argv[1:4]
    with open(input_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    model_dir = payload["model_dir"]
    max_new_tokens = int(payload["max_new_tokens"])
    items = payload["items"]

    import torch
    status("Importing MOSS-Transcribe-Diarize…")
    from transformers import AutoModelForCausalLM, AutoProcessor
    from moss_transcribe_diarize.inference_utils import (
        build_transcription_messages,
        generate_transcription,
        resolve_device,
    )

    device = resolve_device("auto")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    status("Loading MOSS-Transcribe-Diarize model…")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=True,
        dtype="auto",
        attn_implementation="sdpa",
    ).to(dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)

    results = []
    cancelled = False
    total = len(items)

    try:
        for number, item in enumerate(items, 1):
            if cancel_flag and os.path.exists(cancel_flag):
                cancelled = True
                break

            entry = {
                "key": item["key"],
                "ok": False,
                "text": "",
                "segments": [],
                "language": "",
                "model": payload.get("model", ""),
            }
            status("Processing " + str(number) + "/" + str(total) + "…")

            try:
                try:
                    import soundfile as sf
                    duration = float(sf.info(item["audio_path"]).duration)
                    if duration > 5400:
                        status(
                            "Warning: audio is longer than 90 minutes, "
                            "which exceeds the model's single-pass limit."
                        )
                except Exception:
                    pass

                messages = build_transcription_messages(item["audio_path"])
                result = generate_transcription(
                    model,
                    processor,
                    messages,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    device=device,
                    dtype=dtype,
                )
                raw_text = str(result["text"])
                segments = parse_segments(raw_text)
                entry["raw"] = raw_text
                entry["segments"] = segments
                entry["text"] = plain_text(raw_text, segments)
                entry["ok"] = True
            except Exception as exc:
                log(traceback.format_exc())
                entry["error"] = str(exc)
                if device.type == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

            results.append(entry)
            emit_item(entry)
    finally:
        try:
            del model
        except Exception:
            pass
        if device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(
            {"results": results, "cancelled": cancelled},
            handle,
            ensure_ascii=False,
        )
    status("MOSS-Transcribe-Diarize finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
"""


def run_moss(
    items: List[Dict],
    mode: str,
    status_cb: Callable[[str], None],
    item_cb: Optional[Callable[[int, Dict], None]],
    cancel_flag: str,
    hf_token: Optional[str] = None,
) -> Dict:
    ready, reason = moss_is_ready()
    if not ready:
        raise InferenceError(reason)
    if not moss_model_downloaded():
        raise InferenceError(
            f"{MOSS_DISPLAY_NAME} model is not downloaded.\n"
            "Click 'Download model' first."
        )
    if not items:
        return {"results": [], "cancelled": False}

    input_fd, input_path = tempfile.mkstemp(suffix=".json", prefix="moss_in_")
    os.close(input_fd)
    try:
        payload = {
            "mode": mode,
            "model": MOSS_MODEL_ID,
            "model_dir": str(MOSS_DIR),
            "max_new_tokens": MOSS_MAX_NEW_TOKENS,
            "items": [
                {"key": item["key"], "audio_path": item["audio_path"]}
                for item in items
            ],
        }
        with open(input_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)

        def on_status(message: str) -> None:
            if message.startswith("item:"):
                try:
                    entry = json.loads(message[len("item:"):])
                    if item_cb is not None:
                        item_cb(int(entry.get("key", -1)), entry)
                    return
                except Exception:
                    logger.debug("Could not parse MOSS item event.", exc_info=True)
            status_cb(message)

        timeout = MOSS_TIMEOUT_S + MOSS_SECONDS_PER_ITEM * len(items)
        return _run_asr_script(
            _MOSS_SCRIPT,
            [input_path, cancel_flag or ""],
            timeout,
            hf_token,
            on_status,
            python_path=MOSS_PYTHON,
            label="MOSS",
            install_hint="install\\moss_transcribe_diarize_0_9b.bat",
        )
    finally:
        try:
            if os.path.exists(input_path):
                os.remove(input_path)
        except OSError:
            logger.debug("Could not remove MOSS input file %s.", input_path)
