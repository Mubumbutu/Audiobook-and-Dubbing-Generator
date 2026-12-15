# _vibevoice_common.py
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from huggingface_hub import snapshot_download

from asr_backends.whisperx_backend import _run_asr_script
from config import (
    STATE_DIR,
    VIBEVOICE_DIR,
    VIBEVOICE_MAX_NEW_TOKENS,
    VIBEVOICE_MODEL_ID,
    VIBEVOICE_PYTHON,
    VIBEVOICE_REPO,
    VIBEVOICE_SIZE_MB,
    VIBEVOICE_TIMEOUT_S,
    VIBEVOICE_TOKENIZER_CHUNK_SIZE,
)
from tts_backends import InferenceError

logger = logging.getLogger(__name__)

VIBEVOICE_DISPLAY_NAME = "VibeVoice-ASR"
VIBEVOICE_INSTALL_HINT = r"install\vibevoice.bat"


def vibevoice_models() -> List[Tuple[str, str]]:
    return [
        (
            VIBEVOICE_MODEL_ID,
            f"VibeVoice-ASR 8B {VIBEVOICE_SIZE_MB}".strip(),
        )
    ]


def vibevoice_is_ready() -> Tuple[bool, str]:
    python_path = Path(VIBEVOICE_PYTHON)
    marker = Path(STATE_DIR) / "vibevoice.ok"
    if not python_path.is_file():
        return False, (
            f"VibeVoice environment not found:\n{python_path}\n\n"
            f"Run {VIBEVOICE_INSTALL_HINT}."
        )
    if not marker.is_file():
        return False, (
            "VibeVoice environment is incomplete. "
            f"Run {VIBEVOICE_INSTALL_HINT}."
        )
    return True, ""


def vibevoice_model_downloaded() -> bool:
    model_dir = Path(VIBEVOICE_DIR)
    if not (model_dir / "config.json").is_file():
        return False
    if not (model_dir / "model.safetensors.index.json").is_file():
        return False
    return any(model_dir.glob("model-*.safetensors"))


def vibevoice_download(progress_cb: Optional[Callable] = None) -> None:
    model_dir = Path(VIBEVOICE_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(f"Downloading {VIBEVOICE_DISPLAY_NAME} (~16.7 GB)…", 0.0)
    snapshot_download(
        repo_id=VIBEVOICE_REPO,
        local_dir=str(model_dir),
    )
    if not vibevoice_model_downloaded():
        raise InferenceError(
            "VibeVoice download finished, but the model files are incomplete. "
            "Check the Hugging Face download log and try again."
        )
    if progress_cb:
        progress_cb(f"✓ {VIBEVOICE_DISPLAY_NAME} downloaded!", 1.0)


_VIBEVOICE_SCRIPT = r'''
import json
import os
import re
import sys
import traceback


def status(message):
    sys.stderr.write("[status] " + str(message) + "\n")
    sys.stderr.flush()


def log(message):
    sys.stderr.write(str(message) + "\n")
    sys.stderr.flush()


def emit_item(item):
    status("item:" + json.dumps(item, ensure_ascii=False))


def parse_json_array(text):
    text = str(text or "").strip()
    if text.startswith("assistant"):
        text = text[len("assistant"):].strip()
    start = text.find("[")
    if start < 0:
        return []
    fragment = text[start:]
    try:
        value = json.loads(fragment)
        return value if isinstance(value, list) else []
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        values = []
        position = 1
        while position < len(fragment):
            while position < len(fragment) and fragment[position] in " \t\r\n,":
                position += 1
            if position >= len(fragment) or fragment[position] == "]":
                break
            try:
                value, position = decoder.raw_decode(fragment, position)
            except json.JSONDecodeError:
                break
            if isinstance(value, dict):
                values.append(value)
        return values


def decode_segments(processor, generated_ids):
    try:
        parsed = processor.decode(generated_ids, return_format="parsed")
        if isinstance(parsed, list) and parsed:
            candidate = parsed[0]
            if isinstance(candidate, list):
                return candidate
            if isinstance(candidate, str):
                return parse_json_array(candidate)
    except Exception:
        log("Structured VibeVoice decoding failed; using raw-output parser.")
        log(traceback.format_exc())

    try:
        raw = processor.decode(generated_ids, return_format="raw")
        if isinstance(raw, list):
            raw = raw[0] if raw else ""
        return parse_json_array(raw)
    except Exception:
        log("Raw VibeVoice decoding failed.")
        log(traceback.format_exc())
        return []


def normalise_segments(rows):
    segments = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        try:
            start = float(row.get("Start", row.get("start", 0.0)))
            end = float(row.get("End", row.get("end", 0.0)))
        except (TypeError, ValueError):
            continue
        text = str(row.get("Content", row.get("text", "")) or "").strip()
        speaker_value = row.get("Speaker", row.get("speaker", ""))
        speaker = "" if speaker_value is None else str(speaker_value).strip()
        if end <= start or not text:
            continue
        segments.append({
            "start": max(0.0, start),
            "end": max(0.0, end),
            "speaker": speaker,
            "text": text,
        })
    segments.sort(key=lambda item: (item["start"], item["end"]))
    return segments


def build_speaker_map(segments):
    durations = {}
    for segment in segments:
        speaker = str(segment.get("speaker", "")).strip()
        if not speaker:
            continue
        duration = max(
            0.0,
            float(segment.get("end", 0.0)) - float(segment.get("start", 0.0)),
        )
        durations[speaker] = durations.get(speaker, 0.0) + duration
    ordered = sorted(durations.items(), key=lambda item: item[1], reverse=True)
    return {
        speaker: "Person " + str(index + 1)
        for index, (speaker, _) in enumerate(ordered)
    }


def main():
    input_json, cancel_flag, output_json = sys.argv[1:4]
    with open(input_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    import soundfile as sf
    import torch
    from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration

    model_dir = payload["model_dir"]
    model_id = payload["model_id"]
    max_new_tokens = int(payload["max_new_tokens"])
    tokenizer_chunk_size = int(payload["tokenizer_chunk_size"])
    items = payload["items"]

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    status("Loading VibeVoice-ASR processor…")
    processor = AutoProcessor.from_pretrained(model_dir)
    status("Loading VibeVoice-ASR 8B model…")
    model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    status("VibeVoice-ASR loaded on " + str(model.device) + ".")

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
                "speaker_map": {},
                "language": "",
                "model": model_id,
            }
            status("Processing " + str(number) + "/" + str(total) + "…")

            try:
                audio_path = item["audio_path"]
                try:
                    duration = float(sf.info(audio_path).duration)
                except Exception:
                    duration = None
                if duration is not None and duration > 3600.0:
                    raise RuntimeError(
                        "VibeVoice-ASR supports up to 60 minutes per input. "
                        "This file is " + str(round(duration / 60.0, 1)) + " minutes long."
                    )

                inputs = processor.apply_transcription_request(
                    audio=audio_path,
                    prompt=item.get("prompt") or None,
                ).to(model.device, model.dtype)

                with torch.inference_mode():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        tokenizer_chunk_size=tokenizer_chunk_size,
                    )

                generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
                rows = decode_segments(processor, generated_ids)
                segments = normalise_segments(rows)

                if segments:
                    text = " ".join(
                        segment["text"] for segment in segments if segment["text"]
                    ).strip()
                else:
                    try:
                        decoded = processor.decode(
                            generated_ids,
                            return_format="transcription_only",
                        )
                        text = str(decoded[0] if isinstance(decoded, list) else decoded).strip()
                    except Exception:
                        text = ""

                if not text and not segments:
                    raise RuntimeError(
                        "VibeVoice-ASR returned no transcription. Check the model output in the log."
                    )

                entry["segments"] = segments
                entry["speaker_map"] = build_speaker_map(segments)
                entry["text"] = text
                entry["ok"] = True
            except Exception as exc:
                log(traceback.format_exc())
                entry["error"] = str(exc)
                if use_cuda:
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
        if use_cuda:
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
    status("VibeVoice-ASR finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
'''


def run_vibevoice(
    items: List[Dict],
    status_cb: Callable[[str], None],
    item_cb: Optional[Callable[[int, Dict], None]],
    cancel_flag: str,
) -> Dict:
    ready, reason = vibevoice_is_ready()
    if not ready:
        raise InferenceError(reason)
    if not vibevoice_model_downloaded():
        raise InferenceError(
            f"{VIBEVOICE_DISPLAY_NAME} model is not downloaded.\n"
            "Click 'Download model' first."
        )
    if not items:
        return {"results": [], "cancelled": False}

    input_fd, input_path = tempfile.mkstemp(
        suffix=".json",
        prefix="vibevoice_in_",
    )
    os.close(input_fd)
    try:
        payload = {
            "model_id": VIBEVOICE_MODEL_ID,
            "model_dir": str(VIBEVOICE_DIR),
            "max_new_tokens": VIBEVOICE_MAX_NEW_TOKENS,
            "tokenizer_chunk_size": VIBEVOICE_TOKENIZER_CHUNK_SIZE,
            "items": [
                {
                    "key": item["key"],
                    "audio_path": item["audio_path"],
                    "prompt": item.get("prompt", ""),
                }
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
                    logger.debug(
                        "Could not parse VibeVoice item event.",
                        exc_info=True,
                    )
            status_cb(message)

        timeout = VIBEVOICE_TIMEOUT_S + 120 * len(items)
        return _run_asr_script(
            _VIBEVOICE_SCRIPT,
            [input_path, cancel_flag or ""],
            timeout,
            None,
            on_status,
            python_path=VIBEVOICE_PYTHON,
            label="VibeVoice-ASR",
            install_hint=VIBEVOICE_INSTALL_HINT,
        )
    finally:
        try:
            if os.path.exists(input_path):
                os.remove(input_path)
        except OSError:
            logger.debug(
                "Could not remove VibeVoice input file %s.",
                input_path,
                exc_info=True,
            )
