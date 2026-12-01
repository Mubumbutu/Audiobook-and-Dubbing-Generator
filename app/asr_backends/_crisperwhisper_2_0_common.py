# _crisperwhisper_2_0_common.py
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from huggingface_hub import snapshot_download

from asr_backends.whisperx_backend import _run_asr_script
from config import (
    CRISPERWHISPER_2_0_DIR,
    CRISPERWHISPER_2_0_MODEL_ID,
    CRISPERWHISPER_2_0_PYTHON,
    CRISPERWHISPER_2_0_REPO,
    CRISPERWHISPER_2_0_SECONDS_PER_ITEM,
    CRISPERWHISPER_2_0_TIMEOUT_S,
    STATE_DIR,
)
from tts_backends import InferenceError

logger = logging.getLogger(__name__)
DISPLAY_NAME = "CrisperWhisper 2.0 Large"
INSTALL_HINT = "install\\crisperwhisper_2_0.bat"


def models() -> List[Tuple[str, str]]:
    return [(CRISPERWHISPER_2_0_MODEL_ID, DISPLAY_NAME)]


def is_ready() -> Tuple[bool, str]:
    python_path = Path(CRISPERWHISPER_2_0_PYTHON)
    marker = Path(STATE_DIR) / "crisperwhisper_2_0.ok"
    if not python_path.is_file():
        return False, f"{DISPLAY_NAME} environment not found:\n{python_path}\n\nRun {INSTALL_HINT}."
    if not marker.is_file():
        return False, f"{DISPLAY_NAME} environment is incomplete. Run {INSTALL_HINT}."
    return True, ""


def model_downloaded() -> bool:
    model_dir = Path(CRISPERWHISPER_2_0_DIR)
    return (model_dir / "config.json").is_file() and any(model_dir.glob("*.safetensors"))


def download_model(progress_cb: Optional[Callable] = None) -> None:
    Path(CRISPERWHISPER_2_0_DIR).mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(f"Downloading {DISPLAY_NAME}…", 0.0)
    snapshot_download(repo_id=CRISPERWHISPER_2_0_REPO, local_dir=str(CRISPERWHISPER_2_0_DIR))
    if not model_downloaded():
        raise InferenceError("CrisperWhisper download is incomplete: config.json or safetensors weights are missing.")
    if progress_cb:
        progress_cb(f"✓ {DISPLAY_NAME} downloaded!", 1.0)


_CRISPER_SCRIPT = r"""
import sys, os, json, traceback


def status(message):
    sys.stderr.write("[status] " + str(message) + "\n")
    sys.stderr.flush()


def log(message):
    sys.stderr.write(str(message) + "\n")
    sys.stderr.flush()


def emit_item(item):
    status("item:" + json.dumps(item, ensure_ascii=False))


def word_value(word, name, default=None):
    if isinstance(word, dict):
        return word.get(name, default)
    return getattr(word, name, default)


def extract_words(result):
    out = []
    for word in getattr(result, "words", None) or []:
        text = str(word_value(word, "word", "") or "").strip()
        start = word_value(word, "start")
        end = word_value(word, "end")
        probability = word_value(word, "probability", word_value(word, "score"))
        try:
            start = float(start) if start is not None else None
            end = float(end) if end is not None else None
        except (TypeError, ValueError):
            start = end = None
        try:
            probability = float(probability) if probability is not None else None
        except (TypeError, ValueError):
            probability = None
        out.append({"word": text, "start": start, "end": end, "probability": probability})
    return out


def main():
    input_json, cancel_flag, output_json = sys.argv[1:4]
    with open(input_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    items = payload.get("items") or []
    mode = str(payload.get("mode") or "asr")
    model_dir = payload["model_dir"]

    import torch
    from crisperwhisper import CrisperWhisperModel
    requested_device = str(payload.get("device") or "auto").lower()
    device = "cuda" if torch.cuda.is_available() and requested_device != "cpu" else "cpu"
    compute_type = "float16" if device == "cuda" else "float32"
    status("Loading CrisperWhisper 2.0 Large with the Transformers backend…")
    model = CrisperWhisperModel(model_dir, backend="transformers", compute_type=compute_type, device=device)
    results = []
    cancelled = False
    try:
        for number, item in enumerate(items, 1):
            if cancel_flag and os.path.exists(cancel_flag):
                cancelled = True
                break
            entry = {"key": item.get("key", number - 1), "ok": False, "text": "", "words": []}
            try:
                audio_path = str(item["audio_path"])
                language = str(item.get("language") or payload.get("language") or "").strip()
                if not language or language.casefold() == "auto":
                    raise RuntimeError(
                        "CrisperWhisper requires an explicit ISO 639-1 language code. "
                        "Select the audio language instead of Auto-detect and retry."
                    )
                if mode == "align":
                    transcript = str(item.get("text") or "").strip()
                    if not transcript:
                        raise RuntimeError("Transcript is empty.")
                    status("CrisperWhisper forced-aligning item " + str(number) + "/" + str(len(items)) + "…")
                    result = model.forced_align(
                        audio_path,
                        transcript,
                        language=language,
                        mode="verbatim",
                        longform_strategy="continuation",
                        timing_method="attention",
                    )
                else:
                    status("CrisperWhisper transcribing item " + str(number) + "/" + str(len(items)) + "…")
                    result = model.transcribe(
                        audio_path,
                        language=language,
                        mode="verbatim",
                        longform_strategy="continuation",
                        word_timestamps=True,
                        timing_method="attention",
                    )
                entry["text"] = str(getattr(result, "text", "") or "").strip()
                entry["words"] = extract_words(result)
                entry["language"] = language
                entry["ok"] = bool(entry["text"] or entry["words"])
                if not entry["ok"]:
                    entry["error"] = "CrisperWhisper returned no transcript or word timings."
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
    status("CrisperWhisper 2.0 finished")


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
        return {"results": [], "cancelled": False, "engine": "crisperwhisper_2_0"}
    fd, input_path = tempfile.mkstemp(suffix=".json", prefix="crisperwhisper_in_")
    os.close(fd)
    try:
        payload = {
            "model_dir": str(CRISPERWHISPER_2_0_DIR),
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
                    logger.debug("Could not parse CrisperWhisper item event.", exc_info=True)
            if status_cb:
                status_cb(message)
        return _run_asr_script(
            _CRISPER_SCRIPT,
            [input_path, cancel_flag or ""],
            int(CRISPERWHISPER_2_0_TIMEOUT_S) + int(CRISPERWHISPER_2_0_SECONDS_PER_ITEM) * len(items),
            None,
            on_status,
            python_path=CRISPERWHISPER_2_0_PYTHON,
            label="CrisperWhisper 2.0",
            install_hint=INSTALL_HINT,
        )
    finally:
        try:
            if os.path.exists(input_path): os.remove(input_path)
        except OSError:
            logger.debug("Could not remove CrisperWhisper input JSON.", exc_info=True)


def run_asr(items: List[Dict], model: str, status_cb, item_cb, cancel_flag: str) -> Dict:
    result = _run(items, "asr", status_cb, item_cb, cancel_flag)
    result.setdefault("engine", "crisperwhisper_2_0")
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
    ref_norm = [_norm(value) for value in ref_words]
    source_norm = [_norm(value.get("word", "")) for value in source_words]
    matched = {}
    for block in SequenceMatcher(None, ref_norm, source_norm, autojunk=False).get_matching_blocks():
        for offset in range(block.size): matched[block.a + offset] = block.b + offset
    entries, timed, unaligned = [], [], []
    for index, word in enumerate(ref_words):
        source = source_words[matched[index]] if index in matched else None
        start = source.get("start") if source else None
        end = source.get("end") if source else None
        valid = isinstance(start, (int, float)) and isinstance(end, (int, float)) and float(end) > float(start)
        score = source.get("probability") if source else None
        entry = {"index": index, "word": word, "score": score, "start": round(float(start), 4) if valid else None, "end": round(float(end), 4) if valid else None}
        entries.append(entry)
        if valid: timed.append(entry)
        else: unaligned.append(word)
    if not ref_words or not timed:
        raise RuntimeError("CrisperWhisper could not return word timings for the supplied transcript.")
    if strict_edges and (entries[0]["start"] is None or entries[-1]["end"] is None):
        raise RuntimeError("Strict edge validation failed: first or last transcript word has no timestamp.")
    first = next(entry for entry in entries if entry["start"] is not None)
    last = next(entry for entry in reversed(entries) if entry["end"] is not None)
    scores = [float(entry["score"]) for entry in timed if isinstance(entry.get("score"), (int, float))]
    ordered = sorted(scores)
    median = ordered[len(ordered)//2] if ordered else 0.0
    return {
        "ok": True, "word_count": len(ref_words), "scored_count": len(scores),
        "weak_words": [{"word": e["word"], "score": e["score"], "start": e["start"], "end": e["end"]} for e in entries if isinstance(e.get("score"), (int, float)) and e["score"] < 0.4],
        "unaligned": unaligned, "word_scores": entries, "duration": round(max(0.0, duration), 3),
        "leading_gap": round(max(0.0, float(first["start"])), 3),
        "trailing_gap": round(max(0.0, duration - float(last["end"])), 3),
        "first_word": ref_words[0], "last_word": ref_words[-1],
        "first_start": round(float(first["start"]), 4), "last_start": round(float(last["start"]), 4),
        "last_end": round(min(float(last["end"]), duration) if duration > 0 else float(last["end"]), 4),
        "mean": round(sum(scores)/len(scores), 3) if scores else 0.0,
        "median": round(median, 3), "min_score": round(min(scores), 3) if scores else 0.0,
        "alignment_method": "crisperwhisper_forced_align_attention",
    }


def run_alignment(items: List[Dict], model: str, language: str, device: str, status_cb, item_cb, cancel_flag: str, options=None) -> Dict:
    options = dict(options or {})
    raw = _run(items, "align", status_cb, None, cancel_flag, device=device)
    by_key = {entry.get("key"): entry for entry in raw.get("results", []) if isinstance(entry, dict)}
    results = []
    for item in items:
        key = item["key"]
        entry = {"key": key, "engine_id": "crisperwhisper_2_0", "engine_name": DISPLAY_NAME + " Forced Alignment", "device_used": device}
        try:
            source = by_key.get(key)
            if not source or not source.get("ok"):
                raise RuntimeError(str((source or {}).get("error") or "CrisperWhisper returned no alignment result."))
            duration = _duration(str(item["audio_path"]), source.get("words") or [])
            entry.update(alignment_stats(str(item.get("text") or ""), source.get("words") or [], duration, bool(options.get("strict_edges"))))
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = str(exc) or exc.__class__.__name__
        results.append(entry)
        if item_cb: item_cb(key, entry)
    return {"results": results, "cancelled": bool(raw.get("cancelled")), "engine": "crisperwhisper_2_0"}
