# _parakeet_tdt_0_6b_v3_common.py
import json
import logging
import math
import os
import statistics
import tempfile
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from huggingface_hub import snapshot_download

from asr_backends.whisperx_backend import _run_asr_script
from config import (
    PARAKEET_DIR,
    PARAKEET_MODEL_ID,
    PARAKEET_PYTHON,
    PARAKEET_REPO,
    PARAKEET_SECONDS_PER_ITEM,
    PARAKEET_TIMEOUT_S,
    STATE_DIR,
)
from tts_backends import InferenceError

logger = logging.getLogger(__name__)

DISPLAY_NAME = "Parakeet TDT 0.6B v3"
INSTALL_HINT = "install\\parakeet_tdt_0_6b_v3.bat"


def models() -> List[Tuple[str, str]]:
    return [(PARAKEET_MODEL_ID, DISPLAY_NAME)]


def is_ready() -> Tuple[bool, str]:
    python_path = Path(PARAKEET_PYTHON)
    marker = Path(STATE_DIR) / "parakeet.ok"
    if not python_path.is_file():
        return False, f"Parakeet environment not found:\n{python_path}\n\nRun {INSTALL_HINT}."
    if not marker.is_file():
        return False, f"Parakeet environment is incomplete. Run {INSTALL_HINT}."
    return True, ""


def model_downloaded() -> bool:
    model_dir = Path(PARAKEET_DIR)
    return (model_dir / "config.json").is_file() and any(model_dir.glob("*.safetensors"))


def download_model(progress_cb: Optional[Callable] = None) -> None:
    Path(PARAKEET_DIR).mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(f"Downloading {DISPLAY_NAME}…", 0.0)
    snapshot_download(
        repo_id=PARAKEET_REPO,
        local_dir=str(PARAKEET_DIR),
        ignore_patterns=["*.nemo", "*.gguf"],
    )
    if not model_downloaded():
        raise InferenceError(
            "Parakeet download is incomplete: config.json or safetensors weights are missing."
        )
    if progress_cb:
        progress_cb(f"✓ {DISPLAY_NAME} downloaded!", 1.0)


_PARAKEET_SCRIPT = r"""
import json
import math
import os
import re
import sys
import traceback
from difflib import SequenceMatcher


def status(message):
    sys.stderr.write("[status] " + str(message) + "\n")
    sys.stderr.flush()


def log(message):
    sys.stderr.write(str(message) + "\n")
    sys.stderr.flush()


def emit_item(item):
    status("item:" + json.dumps(item, ensure_ascii=False))


def read_audio(path, target_sr):
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[0] == 0:
        raise RuntimeError("Audio file is empty.")
    audio = audio.mean(axis=1)
    if sample_rate != target_sr:
        divisor = gcd(int(sample_rate), int(target_sr))
        audio = resample_poly(
            audio,
            int(target_sr) // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32)
    audio = np.nan_to_num(audio, copy=False)
    return np.ascontiguousarray(audio, dtype=np.float32)


def first_value(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def timestamp_row(value):
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, (list, tuple)) or not value:
        return []
    if isinstance(value[0], dict):
        return list(value)
    first = value[0]
    if isinstance(first, (list, tuple)):
        return list(first)
    return []


def token_timestamp_words(text, timestamp_tokens, offset):
    if not text or not timestamp_tokens:
        return []

    raw_chars = []
    for token in timestamp_tokens:
        token_text = str(token.get("token") or "")
        token_start = float(token.get("start", 0.0)) + offset
        token_end = float(token.get("end", token.get("start", 0.0))) + offset
        if not math.isfinite(token_start) or not math.isfinite(token_end):
            continue
        for char in token_text:
            if not char.isspace():
                raw_chars.append((char.casefold(), token_start, token_end))

    target_chars = [
        (char.casefold(), index)
        for index, char in enumerate(text)
        if not char.isspace()
    ]
    if not raw_chars or not target_chars:
        return []

    raw_text = [entry[0] for entry in raw_chars]
    target_text = [entry[0] for entry in target_chars]
    timings = {}
    for block in SequenceMatcher(
        None,
        raw_text,
        target_text,
        autojunk=False,
    ).get_matching_blocks():
        for delta in range(block.size):
            raw_entry = raw_chars[block.a + delta]
            target_index = target_chars[block.b + delta][1]
            timings.setdefault(target_index, []).append((raw_entry[1], raw_entry[2]))

    words = []
    for match in re.finditer(r"\S+", text):
        spans = [
            span
            for char_index in range(match.start(), match.end())
            for span in timings.get(char_index, [])
        ]
        if not spans:
            continue
        start = min(span[0] for span in spans)
        end = max(span[1] for span in spans)
        if end > start:
            words.append(
                {
                    "word": match.group(0),
                    "start": round(start, 4),
                    "end": round(end, 4),
                    "probability": None,
                }
            )
    return words


def decode_chunk(processor, output, offset):
    decoded = processor.decode(output.sequences, skip_special_tokens=True)
    text = str(first_value(decoded) or "").strip()
    timestamps = []
    durations = getattr(output, "durations", None)

    if durations is not None:
        try:
            decoded_result = processor.decode(
                output.sequences,
                durations=durations,
                skip_special_tokens=True,
            )
            if isinstance(decoded_result, tuple) and len(decoded_result) >= 2:
                timestamps = timestamp_row(decoded_result[1])
        except Exception:
            log("Parakeet returned text but timestamp decoding failed:")
            log(traceback.format_exc())

    return text, token_timestamp_words(text, timestamps, offset)


def main():
    input_json, cancel_flag, output_json = sys.argv[1:4]
    with open(input_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    model_dir = payload["model_dir"]
    items = payload.get("items") or []
    mode = str(payload.get("mode") or "asr")

    import torch

    status("Importing Parakeet TDT…")
    try:
        import accelerate
    except ImportError as exc:
        raise RuntimeError(
            "The Parakeet environment is missing 'accelerate'. "
            f"Run {payload.get('install_hint') or 'install\\parakeet_tdt_0_6b_v3.bat'}."
        ) from exc

    from transformers import AutoModelForTDT, AutoProcessor

    requested_device = str(payload.get("device") or "auto").lower()
    device = "cuda" if torch.cuda.is_available() and requested_device != "cpu" else "cpu"
    if device == "cpu":
        status("CUDA is not available in the Parakeet environment; using CPU.")

    status("Loading Parakeet TDT 0.6B v3 model…")
    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForTDT.from_pretrained(
        model_dir,
        dtype="auto",
        device_map=device,
    )
    model.eval()

    sample_rate = int(processor.feature_extractor.sampling_rate)
    chunk_samples = 1200 * sample_rate
    results = []
    cancelled = False

    try:
        for number, item in enumerate(items, 1):
            if cancel_flag and os.path.exists(cancel_flag):
                cancelled = True
                break

            entry = {
                "key": item.get("key", number - 1),
                "ok": False,
                "text": "",
                "words": [],
            }
            action = "Aligning" if mode == "align" else "Transcribing"
            status(f"{action} {number}/{len(items)}…")

            try:
                audio = read_audio(item["audio_path"], sample_rate)
                texts = []
                all_words = []

                for chunk_start in range(0, len(audio), chunk_samples):
                    if cancel_flag and os.path.exists(cancel_flag):
                        cancelled = True
                        break

                    chunk = audio[chunk_start:chunk_start + chunk_samples]
                    if not len(chunk):
                        continue

                    inputs = processor(
                        [chunk],
                        sampling_rate=sample_rate,
                        return_tensors="pt",
                    )
                    inputs.to(model.device, dtype=model.dtype)

                    with torch.inference_mode():
                        output = model.generate(
                            **inputs,
                            return_dict_in_generate=True,
                        )

                    text, words = decode_chunk(
                        processor,
                        output,
                        chunk_start / sample_rate,
                    )
                    if text:
                        texts.append(text)
                    all_words.extend(words)

                if cancelled:
                    break

                entry["text"] = " ".join(texts).strip()
                entry["words"] = all_words
                entry["ok"] = bool(entry["text"])

                if not entry["ok"]:
                    entry["error"] = "Parakeet returned an empty transcription."
                elif mode == "align" and not all_words:
                    entry["ok"] = False
                    entry["error"] = (
                        "Parakeet did not return TDT word timestamps. "
                        "Update the Parakeet environment by running "
                        "install\\parakeet_tdt_0_6b_v3.bat."
                    )

            except Exception as exc:
                log(traceback.format_exc())
                entry["error"] = str(exc) or exc.__class__.__name__
                if device == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

            results.append(entry)
            emit_item(entry)

    finally:
        del model
        if device == "cuda":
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
    status("Parakeet TDT finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
"""


def _run(
    items: List[Dict],
    mode: str,
    status_cb,
    item_cb,
    cancel_flag: str,
    device: str = "auto",
) -> Dict:
    ready, reason = is_ready()
    if not ready:
        raise InferenceError(reason)
    if not model_downloaded():
        raise InferenceError(
            f"{DISPLAY_NAME} model is not downloaded. "
            f"Run {INSTALL_HINT} or click Download model."
        )
    if not items:
        return {"results": [], "cancelled": False, "engine": "parakeet"}

    fd, input_path = tempfile.mkstemp(
        suffix=".json",
        prefix="parakeet_shared_in_",
    )
    os.close(fd)

    try:
        payload = {
            "model_dir": str(PARAKEET_DIR),
            "mode": mode,
            "device": str(device or "auto").lower(),
            "install_hint": INSTALL_HINT,
            "items": [
                {
                    "key": item["key"],
                    "audio_path": str(item["audio_path"]),
                    "text": str(item.get("text") or ""),
                    "language": str(item.get("language") or ""),
                }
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
                    logger.debug("Could not decode Parakeet item event.", exc_info=True)
            if status_cb:
                status_cb(message)

        result = _run_asr_script(
            _PARAKEET_SCRIPT,
            [input_path, cancel_flag or ""],
            int(PARAKEET_TIMEOUT_S) + int(PARAKEET_SECONDS_PER_ITEM) * len(items),
            None,
            on_status,
            python_path=PARAKEET_PYTHON,
            label="Parakeet TDT",
            install_hint=INSTALL_HINT,
        )
        if not isinstance(result, dict):
            raise InferenceError("Parakeet returned an invalid result.")
        return result

    finally:
        try:
            if os.path.exists(input_path):
                os.remove(input_path)
        except OSError:
            logger.debug("Could not remove Parakeet input JSON.", exc_info=True)


def run_asr(
    items: List[Dict],
    model: str,
    status_cb,
    item_cb,
    cancel_flag: str,
) -> Dict:
    result = _run(items, "asr", status_cb, item_cb, cancel_flag)
    result.setdefault("engine", "parakeet")
    return result


def _norm(value: str) -> str:
    value = unicodedata.normalize("NFC", str(value or "")).casefold()
    return "".join(char for char in value if char.isalnum())


def _duration(path: str, words: List[Dict]) -> float:
    try:
        import soundfile as sf

        value = float(sf.info(path).duration)
        if math.isfinite(value) and value > 0:
            return value
    except Exception:
        pass
    return max(
        (float(word.get("end") or 0.0) for word in words),
        default=0.0,
    )


def _alignment_stats(
    reference: str,
    asr_words: List[Dict],
    duration: float,
    strict_edges: bool,
) -> Dict:
    import re
    from difflib import SequenceMatcher

    reference_words = [
        match.group(0)
        for match in re.finditer(r"\S+", str(reference or ""))
    ]
    source_norm = [_norm(word.get("word", "")) for word in asr_words]
    reference_norm = [_norm(word) for word in reference_words]

    matched = {}
    for block in SequenceMatcher(
        None,
        reference_norm,
        source_norm,
        autojunk=False,
    ).get_matching_blocks():
        for offset in range(block.size):
            matched[block.a + offset] = block.b + offset

    word_scores = []
    timed_words = []
    unaligned_words = []

    for index, word in enumerate(reference_words):
        source_index = matched.get(index)
        source = asr_words[source_index] if source_index is not None else None
        start = source.get("start") if source else None
        end = source.get("end") if source else None
        valid = (
            isinstance(start, (int, float))
            and isinstance(end, (int, float))
            and math.isfinite(float(start))
            and math.isfinite(float(end))
            and float(end) > float(start)
        )
        score = source.get("probability") if source else None
        if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            score = None

        entry = {
            "index": index,
            "word": word,
            "score": score,
            "start": round(float(start), 4) if valid else None,
            "end": round(float(end), 4) if valid else None,
        }
        word_scores.append(entry)

        if valid:
            timed_words.append(entry)
        else:
            unaligned_words.append(word)

    if not reference_words or not timed_words:
        raise RuntimeError(
            "Parakeet could not match the supplied transcript to its timestamped hypothesis."
        )

    if strict_edges and (
        word_scores[0]["start"] is None
        or word_scores[-1]["end"] is None
    ):
        raise RuntimeError(
            "Strict edge validation failed: the first or last transcript word has no matched timestamp."
        )

    first = next(
        (entry for entry in word_scores if entry["start"] is not None),
        timed_words[0],
    )
    last = next(
        (entry for entry in reversed(word_scores) if entry["end"] is not None),
        timed_words[-1],
    )
    score_values = [
        float(entry["score"])
        for entry in timed_words
        if entry.get("score") is not None
    ]

    return {
        "ok": True,
        "word_count": len(reference_words),
        "scored_count": len(score_values),
        "weak_words": [],
        "unaligned": unaligned_words,
        "word_scores": word_scores,
        "duration": round(max(0.0, duration), 3),
        "leading_gap": round(max(0.0, float(first["start"])), 3),
        "trailing_gap": round(max(0.0, duration - float(last["end"])), 3),
        "first_word": reference_words[0],
        "last_word": reference_words[-1],
        "first_start": round(float(first["start"]), 4),
        "last_start": round(float(last["start"]), 4),
        "last_end": round(
            min(float(last["end"]), duration) if duration > 0 else float(last["end"]),
            4,
        ),
        "mean": round(sum(score_values) / len(score_values), 3) if score_values else 0.0,
        "median": round(statistics.median(score_values), 3) if score_values else 0.0,
        "min_score": round(min(score_values), 3) if score_values else 0.0,
        "alignment_method": "parakeet_tdt_asr_timestamp_projection",
    }


def run_alignment(
    items: List[Dict],
    model: str,
    language: str,
    device: str,
    status_cb,
    item_cb,
    cancel_flag: str,
    options=None,
) -> Dict:
    options = dict(options or {})
    raw = _run(items, "align", status_cb, None, cancel_flag, device=device)
    raw_results = raw.get("results") or []
    by_key = {
        entry.get("key"): entry
        for entry in raw_results
        if isinstance(entry, dict)
    }

    results = []
    for item in items:
        key = item["key"]
        source = by_key.get(key)
        entry = {
            "key": key,
            "engine_id": "parakeet_tdt",
            "engine_name": "Parakeet TDT 0.6B v3 Timestamp Alignment",
            "device_used": device,
        }

        try:
            if not source or not source.get("ok"):
                raise RuntimeError(
                    str(
                        (source or {}).get("error")
                        or "Parakeet returned no alignment hypothesis."
                    )
                )

            source_words = source.get("words") or []
            duration = _duration(str(item["audio_path"]), source_words)
            stats = _alignment_stats(
                str(item.get("text") or ""),
                source_words,
                duration,
                bool(options.get("strict_edges")),
            )
            entry.update(stats)
            entry["ok"] = True

        except Exception as exc:
            entry["ok"] = False
            entry["error"] = str(exc) or exc.__class__.__name__

        results.append(entry)
        if item_cb:
            item_cb(key, entry)

    return {
        "results": results,
        "cancelled": bool(raw.get("cancelled")),
        "engine": "parakeet_tdt",
    }
