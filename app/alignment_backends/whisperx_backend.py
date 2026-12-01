# whisperx_backend.py
"""WhisperX forced-alignment backend.

The UI-facing engine runs a small dispatcher in the dedicated WhisperX venv.
The dispatcher imports this module as a lightweight runtime module, creates
WhisperXAlignmentBackend, and streams per-item results back over stderr.
"""

import json
import logging
import math
import os
import tempfile
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_RUNTIME_IMPORT = os.environ.get("SRT_ALIGNMENT_BACKEND_RUNTIME") == "1"

if _RUNTIME_IMPORT:
    class AlignmentBackend:
        device_used = "cpu"
        note = ""

        def load(self, model_id: str, device: str, model_dir: str) -> None:
            raise NotImplementedError

        def align_batch(self, items: List[Dict]) -> List[Dict]:
            raise NotImplementedError

        def release(self) -> None:
            pass

    class AlignmentEngine:
        engine_id = ""
        display_name = ""
        module_name = ""

        def models(self) -> List[Tuple[str, str]]:
            return []

        def default_model(self) -> str:
            models = self.models()
            return models[0][0] if models else ""

        def model_dir(self, model_id: str) -> Path:
            raise NotImplementedError

        def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
            raise NotImplementedError

        def module_file(self) -> Path:
            return Path(__file__).resolve()

        def venv_python(self) -> Path:
            raise NotImplementedError

    def register_engine(_engine) -> None:
        return None
else:
    from alignment_engines import AlignmentBackend, AlignmentEngine, register_engine


WEAK_WORD_SCORE = 0.4
ALIGNMENT_SECONDS_PER_ITEM = 45


_ALIGNMENT_SCRIPT = r"""
import sys
import os
import json
import traceback
import importlib.util


def status(message):
    sys.stderr.write("[status] " + str(message) + "\n")
    sys.stderr.flush()


def log(message):
    sys.stderr.write(str(message) + "\n")
    sys.stderr.flush()


def main():
    input_json, backend_path, output_json = sys.argv[1:4]
    with open(input_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    items = payload.get("items") or []
    model_id = str(payload.get("model_id") or "auto")
    device = str(payload.get("device") or "cpu")
    model_dir = str(payload.get("model_dir") or "")
    language = str(payload.get("language") or "")
    options = dict(payload.get("options") or {})
    options["status_callback"] = status
    options["cancel_flag"] = str(payload.get("cancel_flag") or "")

    if not items:
        with open(output_json, "w", encoding="utf-8") as handle:
            json.dump({"results": [], "cancelled": False}, handle)
        status("Alignment finished")
        return

    status("Importing WhisperX alignment backend…")
    os.environ["SRT_ALIGNMENT_BACKEND_RUNTIME"] = "1"
    spec = importlib.util.spec_from_file_location(
        "_srt_whisperx_alignment_backend", backend_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the WhisperX alignment backend module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    backend = module.create_backend(model_dir, device, options)
    results = []
    try:
        status("Loading WhisperX alignment runtime…")
        try:
            backend.load(model_id, device, model_dir)
        except Exception as exc:
            log(traceback.format_exc())
            results = [
                {
                    "key": item.get("key"),
                    "ok": False,
                    "error": "Could not initialize WhisperX alignment: " + str(exc),
                    "engine_id": "whisperx",
                }
                for item in items
            ]
            for result in results:
                status("item:" + json.dumps(result, ensure_ascii=False))
        else:
            results = backend.align_batch(items)
    finally:
        try:
            backend.release()
        except Exception:
            log("Warning: alignment backend cleanup failed.")
            log(traceback.format_exc())

    cancelled = bool(getattr(backend, "cancelled", False))
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "results": results,
                "cancelled": cancelled,
                "device_used": getattr(backend, "device_used", device),
                "engine": "whisperx",
            },
            handle,
            ensure_ascii=False,
        )
    status("Alignment finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
"""


def _finite_float(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _is_lexical(value: str) -> bool:
    return any(character.isalnum() for character in str(value or ""))


def _normalize_edge_word(value: str) -> str:
    folded = unicodedata.normalize("NFC", str(value or "")).casefold()
    return "".join(character for character in folded if character.isalnum())


def _expected_edge_tokens(text: str, language: str) -> List[str]:
    if language in ("ja", "zh"):
        return [character for character in text if _is_lexical(character)]
    return [token for token in str(text or "").split() if _is_lexical(token)]


def _load_audio_16k(path: str) -> np.ndarray:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size == 0:
        raise RuntimeError("Audio file is empty.")
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, copy=False)
    if sample_rate != 16000:
        try:
            import librosa

            audio = librosa.resample(
                audio,
                orig_sr=sample_rate,
                target_sr=16000,
            )
        except ImportError:
            from math import gcd
            from scipy.signal import resample_poly

            divisor = gcd(int(sample_rate), 16000)
            audio = resample_poly(
                audio,
                16000 // divisor,
                int(sample_rate) // divisor,
            )
    return np.ascontiguousarray(audio, dtype=np.float32)


def _alignment_stats(aligned: Dict, duration: float) -> Dict:
    words = []
    for segment in aligned.get("segments") or []:
        words.extend(segment.get("words") or [])
    words = [
        word for word in words
        if _is_lexical(str(word.get("word", "")))
    ]
    if not words:
        raise RuntimeError("Alignment returned no words.")

    scored = []
    weak_words = []
    unaligned = []
    word_scores = []
    timed_words = []

    for index, word in enumerate(words):
        token = str(word.get("word", "")).strip()
        raw_score = word.get("score")
        score_value = _finite_float(raw_score)
        start = _finite_float(word.get("start"))
        end = _finite_float(word.get("end"))
        has_time = start is not None and end is not None and start <= end

        word_entry = {
            "index": index,
            "word": token,
            "score": round(score_value, 3) if score_value is not None else None,
            "start": start if has_time else None,
            "end": end if has_time else None,
        }
        word_scores.append(word_entry)

        if score_value is not None:
            scored.append(score_value)
            if score_value < WEAK_WORD_SCORE:
                weak_words.append({
                    "word": token,
                    "score": round(score_value, 3),
                    "start": start if has_time else None,
                    "end": end if has_time else None,
                })

        if score_value is None or not has_time:
            unaligned.append(token)
        if has_time:
            timed_words.append({
                "word": token,
                "start": start,
                "end": end,
            })

    first_start = timed_words[0]["start"] if timed_words else 0.0
    last_start = timed_words[-1]["start"] if timed_words else 0.0
    last_end = timed_words[-1]["end"] if timed_words else 0.0
    duration_value = max(0.0, float(duration))

    stats = {
        "ok": True,
        "word_count": len(words),
        "scored_count": len(scored),
        "weak_words": weak_words,
        "unaligned": unaligned,
        "word_scores": word_scores,
        "duration": round(duration_value, 3),
        "leading_gap": round(max(0.0, first_start), 3),
        "trailing_gap": round(max(0.0, duration_value - last_end), 3),
        "first_word": str(words[0].get("word", "")),
        "last_word": str(words[-1].get("word", "")),
        "first_start": round(first_start, 4),
        "last_start": round(last_start, 4),
        "last_end": round(min(last_end, duration_value), 4),
    }

    if scored:
        ordered_scores = sorted(scored)
        middle = len(ordered_scores) // 2
        median = (
            ordered_scores[middle]
            if len(ordered_scores) % 2
            else 0.5 * (ordered_scores[middle - 1] + ordered_scores[middle])
        )
        stats["mean"] = round(sum(scored) / len(scored), 3)
        stats["median"] = round(median, 3)
        stats["min_score"] = round(ordered_scores[0], 3)
    else:
        stats["mean"] = 0.0
        stats["median"] = 0.0
        stats["min_score"] = 0.0

    return stats


def _validate_cleanup_edges(stats: Dict, text: str, language: str, duration: float) -> None:
    expected_tokens = _expected_edge_tokens(text, language)
    if not expected_tokens:
        raise RuntimeError("Transcript contains no lexical words.")

    if _normalize_edge_word(stats.get("first_word")) != _normalize_edge_word(expected_tokens[0]):
        raise RuntimeError(
            "First aligned word '"
            + str(stats.get("first_word"))
            + "' does not match first transcript word '"
            + expected_tokens[0]
            + "'."
        )
    if _normalize_edge_word(stats.get("last_word")) != _normalize_edge_word(expected_tokens[-1]):
        raise RuntimeError(
            "Final aligned word '"
            + str(stats.get("last_word"))
            + "' does not match final transcript word '"
            + expected_tokens[-1]
            + "'."
        )

    first_start = _finite_float(stats.get("first_start"))
    last_start = _finite_float(stats.get("last_start"))
    last_end = _finite_float(stats.get("last_end"))
    first_end = _finite_float(
        (stats.get("word_scores") or [{}])[0].get("end")
    )

    if first_start is None or first_end is None:
        raise RuntimeError("First word has no alignment timestamp.")
    if last_start is None or last_end is None:
        raise RuntimeError("Final word has no alignment timestamp.")
    if last_end <= 0:
        raise RuntimeError("Final word end timestamp is not positive.")
    if last_end > duration + 0.05:
        raise RuntimeError("Final word end exceeds audio duration.")
    if first_start < 0 or first_start > first_end:
        raise RuntimeError("First word timestamps are inconsistent.")
    if last_start < 0 or last_start > last_end:
        raise RuntimeError("Final word timestamps are inconsistent.")
    if first_start > last_end:
        raise RuntimeError("First word starts after the final word ends.")


class WhisperXAlignmentBackend(AlignmentBackend):
    """Runtime backend loaded inside the dedicated WhisperX subprocess."""

    def __init__(self, model_dir: str = "", device: str = "cpu", options: Optional[Dict] = None):
        self.model_dir = str(model_dir or "")
        self.requested_device = str(device or "cpu").lower()
        self.options = dict(options or {})
        self.device_used = "cpu"
        self.note = ""
        self.cancelled = False
        self.model_id = "auto"
        self._torch = None
        self._whisperx = None
        self._align_models: Dict[str, Tuple[object, object]] = {}
        self._align_errors: Dict[str, str] = {}

    def _status(self, message: str) -> None:
        callback = self.options.get("status_callback")
        if callable(callback):
            callback(str(message))

    def _is_cancelled(self) -> bool:
        flag_path = str(self.options.get("cancel_flag") or "")
        return bool(flag_path and os.path.exists(flag_path))

    def load(self, model_id: str, device: str, model_dir: str) -> None:
        import torch
        import whisperx

        self._torch = torch
        self._whisperx = whisperx
        self.model_id = str(model_id or "auto")
        self.model_dir = str(model_dir or self.model_dir)
        requested = str(device or self.requested_device or "cpu").lower()
        if requested not in ("cpu", "cuda"):
            requested = "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            self.note = "CUDA is not available in the WhisperX environment; CPU is used."
            self._status("Warning: " + self.note)
            requested = "cpu"
        self.device_used = requested
        os.makedirs(self.model_dir, exist_ok=True)

    def _get_alignment_model(self, language: str):
        if language in self._align_errors:
            raise RuntimeError(self._align_errors[language])
        if language not in self._align_models:
            self._status("Loading alignment model (" + language + ")…")
            try:
                self._align_models[language] = self._whisperx.load_align_model(
                    language_code=language,
                    device=self.device_used,
                    model_dir=self.model_dir,
                )
            except Exception as exc:
                self._align_errors[language] = str(exc)
                raise
        return self._align_models[language]

    def _emit_item(self, result: Dict) -> None:
        callback = self.options.get("status_callback")
        if callable(callback):
            callback("item:" + json.dumps(result, ensure_ascii=False))

    def align_batch(self, items: List[Dict]) -> List[Dict]:
        if self._whisperx is None or self._torch is None:
            raise RuntimeError("WhisperX alignment backend has not been loaded.")

        results: List[Dict] = []
        total = len(items)
        strict_edges = bool(self.options.get("strict_edges", False))
        default_language = str(self.options.get("language") or "")

        for number, item in enumerate(items, 1):
            key = item.get("key", number - 1)
            if self._is_cancelled():
                self.cancelled = True
                break

            entry: Dict = {
                "key": key,
                "ok": False,
                "engine_id": "whisperx",
                "engine_name": "WhisperX Forced Alignment",
                "device_used": self.device_used,
            }
            self._status("Aligning " + str(number) + "/" + str(total) + "…")

            try:
                text = " ".join(str(item.get("text") or "").split())
                language = str(item.get("language") or default_language or "").strip()
                if self.model_id not in ("", "auto", "default"):
                    language = self.model_id
                if not language:
                    raise RuntimeError("No language was provided for forced alignment.")
                if not text:
                    raise RuntimeError("Transcript is empty.")

                audio_path = str(item.get("audio_path") or "")
                if not audio_path:
                    raise RuntimeError("Audio path is missing.")
                audio = _load_audio_16k(audio_path)
                if audio.size < 1600:
                    raise RuntimeError("Audio is too short for forced alignment.")
                duration = audio.size / 16000.0

                model, metadata = self._get_alignment_model(language)
                aligned_result = None
                last_error = None
                for interpolation_method in ("nearest", "linear"):
                    try:
                        segments = [{
                            "text": text,
                            "start": 0.0,
                            "end": duration,
                        }]
                        aligned_result = self._whisperx.align(
                            segments,
                            model,
                            metadata,
                            audio,
                            self.device_used,
                            interpolate_method=interpolation_method,
                            return_char_alignments=False,
                            print_progress=False,
                        )
                        break
                    except Exception as exc:
                        last_error = exc
                        self._status(
                            "Alignment attempt ("
                            + interpolation_method
                            + ") failed for item "
                            + str(key)
                            + ": "
                            + str(exc)
                        )

                if aligned_result is None:
                    raise RuntimeError(
                        "Forced alignment failed: "
                        + str(last_error or "unknown alignment error")
                    )

                stats = _alignment_stats(aligned_result, duration)
                if strict_edges:
                    _validate_cleanup_edges(stats, text, language, duration)
                entry.update(stats)
                entry["key"] = key
                entry["ok"] = True
                entry["engine_id"] = "whisperx"
                entry["engine_name"] = "WhisperX Forced Alignment"
                entry["device_used"] = self.device_used
            except Exception as exc:
                entry["ok"] = False
                entry["error"] = str(exc) or exc.__class__.__name__
                if self.device_used == "cuda":
                    try:
                        self._torch.cuda.empty_cache()
                    except Exception:
                        pass

            results.append(entry)
            self._emit_item(entry)

        return results

    def release(self) -> None:
        self._align_models.clear()
        self._align_errors.clear()
        try:
            if self._torch is not None and self.device_used == "cuda":
                self._torch.cuda.empty_cache()
        except Exception:
            pass
        self._whisperx = None
        self._torch = None


class WhisperXAlignmentEngine(AlignmentEngine):
    engine_id = "whisperx"
    display_name = "WhisperX Forced Alignment"
    module_name = "whisperx_backend"
    venv_name = "venv_whisperx"
    installer_script = "install_alignment.bat"
    shares_env_with = "whisperx"

    def models(self) -> List[Tuple[str, str]]:
        return [("auto", "Automatic (use each fragment's language)")]

    def default_model(self) -> str:
        return "auto"

    def model_dir(self, model_id: str = "auto") -> Path:
        from config import WHISPERX_ALIGN_DIR

        return Path(WHISPERX_ALIGN_DIR)

    def is_ready(self, model_id: str = "auto") -> Tuple[bool, str]:
        try:
            from config import WHISPERX_PYTHON

            python_path = Path(WHISPERX_PYTHON)
        except Exception as exc:
            return False, f"Could not resolve the WhisperX environment: {exc}"
        from config import STATE_DIR

        marker = Path(STATE_DIR) / "whisperx.ok"
        legacy_marker = python_path.parent.parent / ".whisperx_ok"
        if not python_path.is_file():
            return False, (
                f"WhisperX environment not found: {python_path}\n\n"
                "Run install\\install_asr.bat and select WhisperX."
            )
        if not (marker.is_file() or legacy_marker.is_file()):
            return False, (
                "WhisperX environment is incomplete. "
                "Run install\\install_asr.bat and select WhisperX."
            )
        return True, ""

    def module_file(self) -> Path:
        return Path(__file__).resolve()

    def venv_python(self) -> Path:
        from config import WHISPERX_PYTHON

        return Path(WHISPERX_PYTHON)

    def align(
        self,
        items: List[Dict],
        model: str = "auto",
        language: str = "",
        device: str = "cpu",
        status_cb: Optional[Callable[[str], None]] = None,
        item_cb: Optional[Callable[[int, Dict], None]] = None,
        cancel_flag: str = "",
        options: Optional[Dict] = None,
    ) -> Dict:
        ready, reason = self.is_ready(model)
        if not ready:
            raise RuntimeError(reason)
        if not items:
            return {"results": [], "cancelled": False, "engine": self.engine_id}

        options = dict(options or {})
        input_fd, input_path = tempfile.mkstemp(
            suffix=".json", prefix="whisperx_alignment_in_"
        )
        os.close(input_fd)
        try:
            payload = {
                "model_id": str(model or self.default_model()),
                "model_dir": str(self.model_dir(model)),
                "device": str(device or "cpu").lower(),
                "language": str(language or ""),
                "cancel_flag": str(cancel_flag or ""),
                "options": options,
                "items": [
                    {
                        "key": item["key"],
                        "audio_path": item["audio_path"],
                        "text": str(item.get("text") or ""),
                        "language": str(item.get("language") or language or ""),
                    }
                    for item in items
                ],
            }
            with open(input_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)

            def on_status(message: str) -> None:
                if message.startswith("item:"):
                    try:
                        result = json.loads(message[len("item:"):])
                        if item_cb:
                            item_cb(int(result.get("key", -1)), result)
                        return
                    except Exception:
                        logger.debug(
                            "Could not parse WhisperX alignment item event.",
                            exc_info=True,
                        )
                if status_cb:
                    status_cb(message)

            from asr_backends.whisperx_backend import _run_asr_script
            from config import WHISPERX_TIMEOUT_S

            timeout = int(WHISPERX_TIMEOUT_S) + ALIGNMENT_SECONDS_PER_ITEM * len(items)
            result = _run_asr_script(
                _ALIGNMENT_SCRIPT,
                [input_path, str(self.module_file())],
                timeout,
                None,
                on_status,
            )
            result.setdefault("engine", self.engine_id)
            for item_result in result.get("results") or []:
                if isinstance(item_result, dict):
                    item_result.setdefault("engine_id", self.engine_id)
                    item_result.setdefault("engine_name", self.display_name)
            return result
        finally:
            try:
                if os.path.exists(input_path):
                    os.remove(input_path)
            except OSError:
                logger.debug(
                    "Could not remove alignment input file %s.",
                    input_path,
                    exc_info=True,
                )


def create_backend(
    model_dir: str,
    device: str,
    options: Optional[Dict] = None,
) -> WhisperXAlignmentBackend:
    return WhisperXAlignmentBackend(model_dir, device, options)


ENGINE_CLASS = WhisperXAlignmentEngine

# Support registries that discover engines by module import as well as those
# that instantiate the exported ENGINE_CLASS explicitly.
if not _RUNTIME_IMPORT:
    register_engine(WhisperXAlignmentEngine())
