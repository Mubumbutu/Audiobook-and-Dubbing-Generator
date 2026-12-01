# _granite_speech_4_1_2b_plus_common.py
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from huggingface_hub import snapshot_download

from asr_backends.whisperx_backend import _run_asr_script
from config import (
    GRANITE_SPEECH_4_1_2B_PLUS_DIR,
    GRANITE_SPEECH_4_1_2B_PLUS_MODEL_ID,
    GRANITE_SPEECH_4_1_2B_PLUS_PYTHON,
    GRANITE_SPEECH_4_1_2B_PLUS_REPO,
    GRANITE_SPEECH_4_1_2B_PLUS_SECONDS_PER_ITEM,
    GRANITE_SPEECH_4_1_2B_PLUS_TIMEOUT_S,
    STATE_DIR,
)
from tts_backends import InferenceError

logger = logging.getLogger(__name__)
DISPLAY_NAME = "Granite Speech 4.1 2B Plus"
INSTALL_HINT = "install\\granite_speech_4_1_2b_plus.bat"


def models() -> List[Tuple[str, str]]:
    return [(GRANITE_SPEECH_4_1_2B_PLUS_MODEL_ID, DISPLAY_NAME)]


def is_ready() -> Tuple[bool, str]:
    python_path = Path(GRANITE_SPEECH_4_1_2B_PLUS_PYTHON)
    marker = Path(STATE_DIR) / "granite_speech_4_1_2b_plus.ok"
    if not python_path.is_file():
        return False, f"{DISPLAY_NAME} environment not found:\n{python_path}\n\nRun {INSTALL_HINT}."
    if not marker.is_file():
        return False, f"{DISPLAY_NAME} environment is incomplete. Run {INSTALL_HINT}."
    return True, ""


def model_downloaded() -> bool:
    model_dir = Path(GRANITE_SPEECH_4_1_2B_PLUS_DIR)
    return (model_dir / "config.json").is_file() and any(model_dir.glob("*.safetensors"))


def download_model(progress_cb: Optional[Callable] = None) -> None:
    Path(GRANITE_SPEECH_4_1_2B_PLUS_DIR).mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(f"Downloading {DISPLAY_NAME}…", 0.0)
    snapshot_download(repo_id=GRANITE_SPEECH_4_1_2B_PLUS_REPO, local_dir=str(GRANITE_SPEECH_4_1_2B_PLUS_DIR))
    if not model_downloaded():
        raise InferenceError("Granite Speech download is incomplete: config.json or safetensors weights are missing.")
    if progress_cb:
        progress_cb(f"✓ {DISPLAY_NAME} downloaded!", 1.0)


_GRANITE_SCRIPT = r"""
import sys, os, json, re, traceback

SYSTEM_PROMPT = "Knowledge Cutoff Date: April 2024.\nToday's Date: December 19, 2024.\nYou are Granite, developed by IBM. You are a helpful AI assistant"
ASR_PROMPT = "<|audio|> can you transcribe the speech into a written format?"
SAA_PROMPT = "<|audio|> Speaker attribution: Transcribe and denote who is speaking by adding [Speaker 1]: and [Speaker 2]: tags before speaker turns."
TS_PROMPT = "<|audio|> Timestamps: Transcribe the speech. After each word, add a timestamp tag showing the end time in centiseconds, e.g. hello [T:45] world [T:82]"


def status(message):
    sys.stderr.write("[status] " + str(message) + "\n")
    sys.stderr.flush()


def log(message):
    sys.stderr.write(str(message) + "\n")
    sys.stderr.flush()


def emit_item(item):
    status("item:" + json.dumps(item, ensure_ascii=False))


def read_audio(path):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[0] == 0:
        raise RuntimeError("Audio file is empty.")
    audio = audio.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
    audio = np.nan_to_num(audio, copy=False)
    return np.ascontiguousarray(audio, dtype=np.float32)


def generate(model, processor, tokenizer, audio, prompt, device, tokens_per_second):
    import torch
    chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    inputs = processor(prompt_text, audio, device=device, return_tensors="pt").to(device)
    max_new_tokens = max(256, min(65536, int(tokens_per_second * audio.shape[-1] / 16000)))
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=2.0,
        )
    new_tokens = outputs[0, inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, add_special_tokens=False, skip_special_tokens=True)


def parse_timestamp_words(raw_text):
    words = []
    previous_end = 0.0
    rollover = 0.0
    matches = list(re.finditer(r"\[T:(\d+)\]", raw_text))
    cursor = 0
    for match in matches:
        body = raw_text[cursor:match.start()].strip()
        timestamp = float(match.group(1)) / 100.0
        while timestamp + rollover + 1e-9 < previous_end:
            rollover += 10.0
        end = timestamp + rollover
        if body:
            parts = [part for part in re.sub(r"\s+", " ", body).split(" ") if part]
            parts = [part for part in parts if part != "_"]
            if parts:
                start = previous_end
                span = max(0.0, end - start)
                width = span / len(parts)
                for index, part in enumerate(parts):
                    word_start = start + width * index
                    word_end = end if index == len(parts) - 1 else start + width * (index + 1)
                    words.append({"word": part, "start": round(word_start, 4), "end": round(word_end, 4), "probability": None})
        previous_end = max(previous_end, end)
        cursor = match.end()
    return words


def main():
    input_json, cancel_flag, output_json = sys.argv[1:4]
    with open(input_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    items = payload.get("items") or []
    mode = str(payload.get("mode") or "asr")
    model_dir = payload["model_dir"]
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    requested_device = str(payload.get("device") or "auto").lower()
    device = "cuda" if torch.cuda.is_available() and requested_device != "cpu" else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (torch.float16 if device == "cuda" else torch.float32)
    status("Loading Granite Speech 4.1 2B Plus…")
    processor = AutoProcessor.from_pretrained(model_dir)
    tokenizer = processor.tokenizer
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, device_map=device, dtype=dtype)
    model.eval()
    results = []
    cancelled = False
    try:
        for number, item in enumerate(items, 1):
            if cancel_flag and os.path.exists(cancel_flag):
                cancelled = True
                break
            entry = {"key": item.get("key", number - 1), "ok": False, "text": "", "words": []}
            try:
                audio = read_audio(item["audio_path"])
                duration = len(audio) / 16000.0
                if mode in ("align", "diarize") and duration > 210:
                    status("Warning: Granite word-timestamp evaluation is documented on samples up to about 3.5 minutes; this item is longer.")
                if mode == "diarize" and duration > 540:
                    status("Warning: Granite speaker-attributed ASR is documented for audio up to about 9 minutes; this item is longer.")
                if mode == "asr":
                    status("Granite ASR " + str(number) + "/" + str(len(items)) + "…")
                    text = generate(model, processor, tokenizer, audio, ASR_PROMPT, device, 12)
                    entry["text"] = text.strip()
                elif mode == "align":
                    status("Granite word timestamps " + str(number) + "/" + str(len(items)) + "…")
                    raw_text = generate(model, processor, tokenizer, audio, TS_PROMPT, device, 48)
                    entry["raw_timestamp_text"] = raw_text
                    entry["words"] = parse_timestamp_words(raw_text)
                    entry["text"] = " ".join(word["word"] for word in entry["words"]).strip()
                elif mode == "diarize":
                    status("Granite speaker-attributed ASR " + str(number) + "/" + str(len(items)) + "…")
                    saa_text = generate(model, processor, tokenizer, audio, SAA_PROMPT, device, 16)
                    status("Granite word timestamps for speaker mapping…")
                    ts_text = generate(model, processor, tokenizer, audio, TS_PROMPT, device, 48)
                    entry["saa_text"] = saa_text
                    entry["raw_timestamp_text"] = ts_text
                    entry["words"] = parse_timestamp_words(ts_text)
                    entry["text"] = " ".join(word["word"] for word in entry["words"]).strip()
                else:
                    raise RuntimeError("Unknown Granite operation: " + mode)
                entry["ok"] = bool(entry.get("text") or entry.get("words") or entry.get("saa_text"))
                if not entry["ok"]:
                    entry["error"] = "Granite returned an empty result."
            except Exception as exc:
                log(traceback.format_exc())
                entry["error"] = str(exc)
                if device == "cuda":
                    try: torch.cuda.empty_cache()
                    except Exception: pass
            results.append(entry)
            emit_item(entry)
    finally:
        try: del model
        except Exception: pass
        if device == "cuda":
            try: torch.cuda.empty_cache()
            except Exception: pass
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump({"results": results, "cancelled": cancelled}, handle, ensure_ascii=False)
    status("Granite Speech 4.1 2B Plus finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
"""


def _run(items: List[Dict], mode: str, status_cb, item_cb, cancel_flag: str, device: str = "auto") -> Dict:
    ready, reason = is_ready()
    if not ready:
        raise InferenceError(reason)
    if not model_downloaded():
        raise InferenceError(f"{DISPLAY_NAME} model is not downloaded. Run {INSTALL_HINT} or click Download model.")
    if not items:
        return {"results": [], "cancelled": False, "engine": "granite_speech_4_1_2b_plus"}
    fd, input_path = tempfile.mkstemp(suffix=".json", prefix="granite_speech_in_")
    os.close(fd)
    try:
        payload = {
            "model_dir": str(GRANITE_SPEECH_4_1_2B_PLUS_DIR),
            "mode": mode,
            "device": str(device or "auto").lower(),
            "items": [
                {"key": item["key"], "audio_path": str(item["audio_path"]), "text": str(item.get("text") or ""), "language": str(item.get("language") or "")}
                for item in items
            ],
        }
        with open(input_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        def on_status(message: str) -> None:
            if message.startswith("item:"):
                try:
                    value = json.loads(message[len("item:"):])
                    if item_cb:
                        item_cb(int(value.get("key", -1)), value)
                    return
                except Exception:
                    logger.debug("Could not parse Granite item event.", exc_info=True)
            if status_cb:
                status_cb(message)
        return _run_asr_script(
            _GRANITE_SCRIPT,
            [input_path, cancel_flag or ""],
            int(GRANITE_SPEECH_4_1_2B_PLUS_TIMEOUT_S) + int(GRANITE_SPEECH_4_1_2B_PLUS_SECONDS_PER_ITEM) * len(items),
            None,
            on_status,
            python_path=GRANITE_SPEECH_4_1_2B_PLUS_PYTHON,
            label="Granite Speech 4.1 2B Plus",
            install_hint=INSTALL_HINT,
        )
    finally:
        try:
            if os.path.exists(input_path): os.remove(input_path)
        except OSError:
            logger.debug("Could not remove Granite input JSON.", exc_info=True)


def run_asr(items: List[Dict], model: str, status_cb, item_cb, cancel_flag: str) -> Dict:
    result = _run(items, "asr", status_cb, item_cb, cancel_flag)
    result.setdefault("engine", "granite_speech_4_1_2b_plus")
    return result


def _norm(value: str) -> str:
    import unicodedata
    value = unicodedata.normalize("NFC", str(value or "")).casefold()
    return "".join(ch for ch in value if ch.isalnum())


def _duration(path: str, words: List[Dict]) -> float:
    try:
        import soundfile as sf
        value = float(sf.info(path).duration)
        if value > 0: return value
    except Exception:
        pass
    return max((float(word.get("end") or 0.0) for word in words), default=0.0)


def alignment_stats(reference: str, words: List[Dict], duration: float, strict_edges: bool = False) -> Dict:
    import re
    from difflib import SequenceMatcher
    ref_words = [match.group(0) for match in re.finditer(r"\S+", str(reference or ""))]
    source_words = list(words or [])
    matched = {}
    for block in SequenceMatcher(None, [_norm(x) for x in ref_words], [_norm(x.get("word", "")) for x in source_words], autojunk=False).get_matching_blocks():
        for offset in range(block.size): matched[block.a + offset] = block.b + offset
    entries, timed, unaligned = [], [], []
    for index, word in enumerate(ref_words):
        source = source_words[matched[index]] if index in matched else None
        start = source.get("start") if source else None
        end = source.get("end") if source else None
        valid = isinstance(start, (int, float)) and isinstance(end, (int, float)) and float(end) > float(start)
        entry = {"index": index, "word": word, "score": None, "start": round(float(start), 4) if valid else None, "end": round(float(end), 4) if valid else None}
        entries.append(entry)
        if valid: timed.append(entry)
        else: unaligned.append(word)
    if not ref_words or not timed:
        raise RuntimeError("Granite could not match the supplied transcript to its timestamped hypothesis.")
    if strict_edges and (entries[0]["start"] is None or entries[-1]["end"] is None):
        raise RuntimeError("Strict edge validation failed: first or last transcript word has no timestamp.")
    first = next(entry for entry in entries if entry["start"] is not None)
    last = next(entry for entry in reversed(entries) if entry["end"] is not None)
    return {
        "ok": True, "word_count": len(ref_words), "scored_count": 0, "weak_words": [],
        "unaligned": unaligned, "word_scores": entries, "duration": round(max(0.0, duration), 3),
        "leading_gap": round(max(0.0, float(first["start"])), 3),
        "trailing_gap": round(max(0.0, duration - float(last["end"])), 3),
        "first_word": ref_words[0], "last_word": ref_words[-1],
        "first_start": round(float(first["start"]), 4), "last_start": round(float(last["start"]), 4),
        "last_end": round(min(float(last["end"]), duration) if duration > 0 else float(last["end"]), 4),
        "mean": 0.0, "median": 0.0, "min_score": 0.0,
        "alignment_method": "granite_speech_generated_word_end_timestamps",
    }


def run_alignment(items: List[Dict], model: str, language: str, device: str, status_cb, item_cb, cancel_flag: str, options=None) -> Dict:
    options = dict(options or {})
    raw = _run(items, "align", status_cb, None, cancel_flag, device=device)
    by_key = {entry.get("key"): entry for entry in raw.get("results", []) if isinstance(entry, dict)}
    results = []
    for item in items:
        key = item["key"]
        entry = {"key": key, "engine_id": "granite_speech_4_1_2b_plus", "engine_name": DISPLAY_NAME + " Word Timestamps", "device_used": device}
        try:
            source = by_key.get(key)
            if not source or not source.get("ok"):
                raise RuntimeError(str((source or {}).get("error") or "Granite returned no timestamp result."))
            duration = _duration(str(item["audio_path"]), source.get("words") or [])
            entry.update(alignment_stats(str(item.get("text") or ""), source.get("words") or [], duration, bool(options.get("strict_edges"))))
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = str(exc) or exc.__class__.__name__
        results.append(entry)
        if item_cb: item_cb(key, entry)
    return {"results": results, "cancelled": bool(raw.get("cancelled")), "engine": "granite_speech_4_1_2b_plus"}


def _speaker_words(raw_text: str) -> List[Dict]:
    import re
    parts = re.split(r"(\[Speaker\s+\d+\]:)", str(raw_text or ""))
    speaker = None
    words = []
    for part in parts:
        match = re.fullmatch(r"\[Speaker\s+(\d+)\]:", part.strip())
        if match:
            speaker = "S" + match.group(1)
            continue
        if speaker is None:
            continue
        for token in re.findall(r"\S+", part):
            words.append({"word": token, "speaker": speaker})
    return words


def _map_speakers(saa_words: List[Dict], timestamp_words: List[Dict]) -> List[Dict]:
    from difflib import SequenceMatcher
    left = [_norm(word.get("word", "")) for word in saa_words]
    right = [_norm(word.get("word", "")) for word in timestamp_words]
    assignments = {}
    for block in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks():
        for offset in range(block.size):
            assignments[block.b + offset] = saa_words[block.a + offset].get("speaker")
    previous = None
    for index in range(len(timestamp_words)):
        if assignments.get(index):
            previous = assignments[index]
        elif previous:
            assignments[index] = previous
    following = None
    for index in range(len(timestamp_words) - 1, -1, -1):
        if assignments.get(index):
            following = assignments[index]
        elif following:
            assignments[index] = following
    out = []
    for index, word in enumerate(timestamp_words):
        speaker = assignments.get(index)
        if speaker and isinstance(word.get("start"), (int, float)) and isinstance(word.get("end"), (int, float)) and float(word["end"]) > float(word["start"]):
            out.append({"start": float(word["start"]), "end": float(word["end"]), "speaker": str(speaker), "text": str(word.get("word") or "")})
    return out


def run_diarize(audio_path: str, status_cb, language: str = "") -> Dict:
    raw = _run([{"key": 0, "audio_path": audio_path, "language": language}], "diarize", status_cb, None, "")
    entries = raw.get("results") or []
    if not entries or not entries[0].get("ok"):
        raise InferenceError(str((entries[0].get("error") if entries else "") or "Granite diarization returned no result."))
    entry = entries[0]
    speakers = _speaker_words(entry.get("saa_text", ""))
    segments = _map_speakers(speakers, entry.get("words") or [])
    if not segments:
        raise InferenceError("Granite could not map its speaker-attributed transcript to timestamped words.")
    return {"segments": segments, "saa_text": entry.get("saa_text", ""), "text": entry.get("text", ""), "cancelled": bool(raw.get("cancelled"))}
