# stable_ts_backend.py
"""Stable-TS forced-alignment backend."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import threading
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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
            available = self.models()
            return available[0][0] if available else ""

        def model_dir(self, model_id: str = "") -> Path:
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


STABLE_TS_MODEL_NAMES = (
    "small",
    "base",
    "tiny",
    "medium",
    "large-v2",
    "large-v3",
)
STABLE_TS_DEFAULT_MODEL = "small"
STABLE_TS_SECONDS_PER_ITEM = 180
WEAK_WORD_SCORE = 0.4


def _finite_float(value) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _is_lexical(value: str) -> bool:
    return any(character.isalnum() for character in str(value or ""))


def _normalize_edge_word(value: str) -> str:
    folded = unicodedata.normalize("NFC", str(value or "")).casefold()
    return "".join(character for character in folded if character.isalnum())


def _expected_edge_tokens(text: str, language: str) -> List[str]:
    text = str(text or "")
    if language in ("ja", "zh"):
        return [character for character in text if _is_lexical(character)]
    return [token for token in text.split() if _is_lexical(token)]


def _audio_duration(audio_path: str) -> float:
    try:
        import soundfile as sf

        duration = _finite_float(sf.info(audio_path).duration)
        if duration is not None and duration > 0:
            return duration
    except Exception:
        pass

    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                audio_path,
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "Could not read audio duration. Install FFmpeg and make sure ffprobe is in PATH."
        ) from exc

    duration = _finite_float(completed.stdout.strip())
    if duration is None or duration <= 0:
        raise RuntimeError("Could not determine a valid audio duration.")
    return duration


def _iter_result_words(aligned_result) -> List[object]:
    all_words = getattr(aligned_result, "all_words", None)
    if callable(all_words):
        return list(all_words())

    words: List[object] = []
    segments = getattr(aligned_result, "segments", None) or []
    for segment in segments:
        words.extend(getattr(segment, "words", None) or [])
    return words


def _alignment_stats(aligned_result, duration: float) -> Dict:
    words = [
        word for word in _iter_result_words(aligned_result)
        if _is_lexical(getattr(word, "word", ""))
    ]
    if not words:
        raise RuntimeError("Stable-TS returned no aligned words.")

    duration = max(0.0, float(duration))
    scored: List[float] = []
    weak_words: List[Dict] = []
    unaligned: List[str] = []
    word_scores: List[Dict] = []
    timed_words: List[Dict] = []

    for index, word in enumerate(words):
        token = str(getattr(word, "word", "") or "").strip()
        score = _finite_float(getattr(word, "probability", None))
        start = _finite_float(getattr(word, "start", None))
        end = _finite_float(getattr(word, "end", None))

        has_time = (
            start is not None
            and end is not None
            and start >= 0.0
            and end >= start
            and start <= duration + 0.05
            and end <= duration + 0.05
        )
        if has_time:
            start = min(start, duration)
            end = min(end, duration)

        if score is not None and not 0.0 <= score <= 1.0:
            score = None

        entry = {
            "index": index,
            "word": token,
            "score": round(score, 3) if score is not None else None,
            "start": round(start, 4) if has_time else None,
            "end": round(end, 4) if has_time else None,
        }
        word_scores.append(entry)

        if score is not None:
            scored.append(score)
            if score < WEAK_WORD_SCORE:
                weak_words.append({
                    "word": token,
                    "score": round(score, 3),
                    "start": entry["start"],
                    "end": entry["end"],
                })

        if score is None or not has_time:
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

    stats = {
        "ok": True,
        "word_count": len(words),
        "scored_count": len(scored),
        "weak_words": weak_words,
        "unaligned": unaligned,
        "word_scores": word_scores,
        "duration": round(duration, 3),
        "leading_gap": round(max(0.0, first_start), 3),
        "trailing_gap": round(max(0.0, duration - last_end), 3),
        "first_word": str(getattr(words[0], "word", "") or ""),
        "last_word": str(getattr(words[-1], "word", "") or ""),
        "first_start": round(first_start, 4),
        "last_start": round(last_start, 4),
        "last_end": round(last_end, 4),
    }

    if scored:
        ordered = sorted(scored)
        middle = len(ordered) // 2
        median = (
            ordered[middle]
            if len(ordered) % 2
            else 0.5 * (ordered[middle - 1] + ordered[middle])
        )
        stats.update({
            "mean": round(sum(scored) / len(scored), 3),
            "median": round(median, 3),
            "min_score": round(ordered[0], 3),
        })
    else:
        stats.update({"mean": 0.0, "median": 0.0, "min_score": 0.0})

    return stats


def _validate_cleanup_edges(
    stats: Dict,
    text: str,
    language: str,
    duration: float,
) -> None:
    expected_tokens = _expected_edge_tokens(text, language)
    if not expected_tokens:
        raise RuntimeError("Transcript contains no lexical words.")

    first_aligned = _normalize_edge_word(stats.get("first_word"))
    last_aligned = _normalize_edge_word(stats.get("last_word"))
    first_expected = _normalize_edge_word(expected_tokens[0])
    last_expected = _normalize_edge_word(expected_tokens[-1])
    if language in ("ja", "zh"):
        first_matches = first_aligned.startswith(first_expected)
        last_matches = last_aligned.endswith(last_expected)
    else:
        first_matches = first_aligned == first_expected
        last_matches = last_aligned == last_expected

    if not first_matches:
        raise RuntimeError(
            "First aligned word '"
            + str(stats.get("first_word"))
            + "' does not match first transcript word '"
            + expected_tokens[0]
            + "'."
        )
    if not last_matches:
        raise RuntimeError(
            "Final aligned word '"
            + str(stats.get("last_word"))
            + "' does not match final transcript word '"
            + expected_tokens[-1]
            + "'."
        )

    word_scores = stats.get("word_scores") or []
    first_end = _finite_float(word_scores[0].get("end")) if word_scores else None
    first_start = _finite_float(stats.get("first_start"))
    last_start = _finite_float(stats.get("last_start"))
    last_end = _finite_float(stats.get("last_end"))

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


_ALIGNMENT_SCRIPT = r"""
import importlib.util
import json
import os
import sys
import traceback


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
    model_id = str(payload.get("model_id") or "small")
    device = str(payload.get("device") or "cpu")
    model_dir = str(payload.get("model_dir") or "")
    options = dict(payload.get("options") or {})
    options["status_callback"] = status
    options["cancel_flag"] = str(payload.get("cancel_flag") or "")

    if not items:
        with open(output_json, "w", encoding="utf-8") as handle:
            json.dump({"results": [], "cancelled": False}, handle)
        status("Alignment finished")
        return

    if options["cancel_flag"] and os.path.exists(options["cancel_flag"]):
        with open(output_json, "w", encoding="utf-8") as handle:
            json.dump({"results": [], "cancelled": True}, handle)
        status("Alignment cancelled")
        return

    status("Importing Stable-TS alignment backend…")
    os.environ["SRT_ALIGNMENT_BACKEND_RUNTIME"] = "1"
    spec = importlib.util.spec_from_file_location(
        "_srt_stable_ts_alignment_backend", backend_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the Stable-TS alignment backend module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    backend = module.create_backend(model_dir, device, options)
    results = []
    try:
        status("Loading Stable-TS model (" + model_id + ")…")
        try:
            backend.load(model_id, device, model_dir)
        except Exception as exc:
            log(traceback.format_exc())
            results = [
                {
                    "key": item.get("key"),
                    "ok": False,
                    "error": "Could not initialize Stable-TS: " + str(exc),
                    "engine_id": "stable_ts",
                    "engine_name": "Stable-TS Forced Alignment",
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
            log("Warning: Stable-TS cleanup failed.")
            log(traceback.format_exc())

    cancelled = bool(getattr(backend, "cancelled", False))
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "results": results,
                "cancelled": cancelled,
                "device_used": getattr(backend, "device_used", device),
                "engine": "stable_ts",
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


class StableTSAlignmentBackend(AlignmentBackend):
    def __init__(
        self,
        model_dir: str = "",
        device: str = "cpu",
        options: Optional[Dict] = None,
    ):
        self.model_dir = str(model_dir or "")
        self.requested_device = str(device or "cpu").lower()
        self.options = dict(options or {})
        self.device_used = "cpu"
        self.note = ""
        self.cancelled = False
        self.model = None
        self._torch = None

    def _status(self, message: str) -> None:
        callback = self.options.get("status_callback")
        if callable(callback):
            callback(str(message))

    def _is_cancelled(self) -> bool:
        flag_path = str(self.options.get("cancel_flag") or "")
        return bool(flag_path and os.path.exists(flag_path))

    def _emit_item(self, result: Dict) -> None:
        callback = self.options.get("status_callback")
        if callable(callback):
            callback("item:" + json.dumps(result, ensure_ascii=False))

    def load(self, model_id: str, device: str, model_dir: str) -> None:
        import stable_whisper
        import torch

        self._torch = torch
        self.model_dir = str(model_dir or self.model_dir)
        if not self.model_dir:
            raise RuntimeError("Stable-TS model directory is not configured.")
        os.makedirs(self.model_dir, exist_ok=True)

        requested = str(device or self.requested_device or "cpu").lower()
        if requested not in ("cpu", "cuda"):
            requested = "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            self.note = "CUDA is not available in the Stable-TS environment; CPU is used."
            self._status("Warning: " + self.note)
            requested = "cpu"
        self.device_used = requested

        self._status("Downloading Stable-TS model if needed…")
        self.model = stable_whisper.load_model(
            str(model_id or STABLE_TS_DEFAULT_MODEL),
            device=self.device_used,
            download_root=self.model_dir,
            in_memory=False,
        )

    def align_batch(self, items: List[Dict]) -> List[Dict]:
        if self.model is None:
            raise RuntimeError("Stable-TS alignment backend has not been loaded.")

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
                "engine_id": "stable_ts",
                "engine_name": "Stable-TS Forced Alignment",
                "device_used": self.device_used,
            }
            self._status("Aligning " + str(number) + "/" + str(total) + "…")

            try:
                audio_path = str(item.get("audio_path") or "")
                text = " ".join(str(item.get("text") or "").split())
                language = str(item.get("language") or default_language or "").strip()
                if not audio_path:
                    raise RuntimeError("Audio path is missing.")
                if not os.path.isfile(audio_path):
                    raise RuntimeError("Audio file does not exist: " + audio_path)
                if not text:
                    raise RuntimeError("Transcript is empty.")
                if not language:
                    raise RuntimeError("No language was provided for forced alignment.")

                duration = _audio_duration(audio_path)
                self._status("Stable-TS aligning item " + str(key) + "…")
                aligned_result = self.model.align(
                    audio_path,
                    text,
                    language=language,
                    verbose=None,
                    suppress_silence=True,
                )
                if aligned_result is None:
                    raise RuntimeError("Stable-TS returned no alignment result.")

                stats = _alignment_stats(aligned_result, duration)
                if strict_edges:
                    _validate_cleanup_edges(stats, text, language, duration)
                entry.update(stats)
                entry["key"] = key
                entry["ok"] = True
                entry["engine_id"] = "stable_ts"
                entry["engine_name"] = "Stable-TS Forced Alignment"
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
        self.model = None
        try:
            if self._torch is not None and self.device_used == "cuda":
                self._torch.cuda.empty_cache()
        except Exception:
            pass
        self._torch = None


class StableTSAlignmentEngine(AlignmentEngine):
    engine_id = "stable_ts"
    display_name = "Stable-TS Forced Alignment"
    module_name = "stable_ts_backend"
    venv_name = "venv_stable_ts"
    installer_script = "install_alignment.bat"

    def models(self) -> List[Tuple[str, str]]:
        labels = {
            "tiny": "Tiny (multilingual)",
            "base": "Base (multilingual)",
            "small": "Small (multilingual)",
            "medium": "Medium (multilingual)",
            "large-v2": "Large v2 (multilingual)",
            "large-v3": "Large v3 (multilingual)",
        }
        return [(model_id, labels[model_id]) for model_id in STABLE_TS_MODEL_NAMES]

    def default_model(self) -> str:
        return STABLE_TS_DEFAULT_MODEL

    def model_dir(self, model_id: str = "") -> Path:
        from config import ROOT_DIR

        return Path(ROOT_DIR) / "models" / "stable_ts"

    def _venv_dir(self) -> Path:
        from config import ROOT_DIR

        return Path(ROOT_DIR) / "venvs" / "venv_stable_ts"

    def venv_python(self) -> Path:
        venv_dir = self._venv_dir()
        if os.name == "nt":
            return venv_dir / "Scripts" / "python.exe"
        return venv_dir / "bin" / "python"

    def is_ready(self, model_id: str = "") -> Tuple[bool, str]:
        python_path = self.venv_python()
        from config import STATE_DIR
        marker_path = Path(STATE_DIR) / "stable_ts.ok"
        legacy_marker = self._venv_dir() / ".stable_ts_ok"
        if not python_path.is_file() or not (marker_path.is_file() or legacy_marker.is_file()):
            return False, (
                "Stable-TS environment is not installed. "
                "Run install\\install_alignment.bat and select Stable-TS."
            )
        if model_id and model_id not in STABLE_TS_MODEL_NAMES:
            return False, "Unknown Stable-TS model: " + str(model_id)
        return True, ""

    def module_file(self) -> Path:
        return Path(__file__).resolve()

    def align(
        self,
        items: List[Dict],
        model: str = STABLE_TS_DEFAULT_MODEL,
        language: str = "",
        device: str = "cpu",
        status_cb: Optional[Callable[[str], None]] = None,
        item_cb: Optional[Callable[[int, Dict], None]] = None,
        cancel_flag: str = "",
        options: Optional[Dict] = None,
    ) -> Dict:
        model_id = str(model or self.default_model())
        ready, reason = self.is_ready(model_id)
        if not ready:
            raise RuntimeError(reason)
        if not items:
            return {"results": [], "cancelled": False, "engine": self.engine_id}

        input_fd, input_path = tempfile.mkstemp(
            suffix=".json",
            prefix="stable_ts_alignment_in_",
        )
        os.close(input_fd)
        options = dict(options or {})

        try:
            payload = {
                "model_id": model_id,
                "model_dir": str(self.model_dir(model_id)),
                "device": str(device or "cpu").lower(),
                "language": str(language or ""),
                "cancel_flag": str(cancel_flag or ""),
                "options": options,
                "items": [
                    {
                        "key": item["key"],
                        "audio_path": str(item["audio_path"]),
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
                        item_result = json.loads(message[len("item:"):])
                        if item_cb:
                            item_cb(int(item_result.get("key", -1)), item_result)
                        return
                    except Exception:
                        logger.debug(
                            "Could not parse Stable-TS alignment item event.",
                            exc_info=True,
                        )
                if status_cb:
                    status_cb(message)

            timeout = 1800 + STABLE_TS_SECONDS_PER_ITEM * len(items)
            result = _run_stable_ts_script(
                _ALIGNMENT_SCRIPT,
                [input_path, str(self.module_file())],
                timeout,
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
                    "Could not remove Stable-TS input file %s.",
                    input_path,
                    exc_info=True,
                )


def _windows_certificate_bundle(env: Dict[str, str]) -> Optional[str]:
    if os.name != "nt":
        return None

    cert_path = None
    try:
        import ssl

        certificates = []
        seen = set()
        for store_name in ("ROOT", "CA"):
            try:
                store_certificates = ssl.enum_certificates(store_name)
            except OSError:
                continue
            for cert_bytes, encoding_type, trust in store_certificates:
                if encoding_type != "x509_asn":
                    continue
                trusted_for_server = (
                    trust is True
                    or (
                        isinstance(trust, (set, frozenset))
                        and "1.3.6.1.5.5.7.3.1" in trust
                    )
                )
                if not trusted_for_server:
                    continue
                fingerprint = hashlib.sha256(cert_bytes).digest()
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                certificates.append(ssl.DER_cert_to_PEM_cert(cert_bytes))

        if not certificates:
            return None

        existing_bundles = []
        source_paths = [
            env.get("SSL_CERT_FILE"),
            ssl.get_default_verify_paths().cafile,
        ]
        checked = set()
        for source in source_paths:
            if not source:
                continue
            source_path = os.path.abspath(source)
            if source_path in checked:
                continue
            checked.add(source_path)
            if os.path.isfile(source_path):
                try:
                    with open(source_path, "r", encoding="ascii") as handle:
                        existing_bundles.append(handle.read())
                except (OSError, UnicodeError):
                    pass

        descriptor, cert_path = tempfile.mkstemp(
            suffix=".pem",
            prefix="stable_ts_windows_ca_",
        )
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            for bundle in existing_bundles:
                handle.write(bundle.rstrip() + "\n")
            for certificate in certificates:
                handle.write(certificate)
        env["SSL_CERT_FILE"] = cert_path
        return cert_path
    except Exception:
        if cert_path and os.path.exists(cert_path):
            try:
                os.remove(cert_path)
            except OSError:
                pass
        logger.warning("Could not export Windows certificates for Stable-TS.", exc_info=True)
        return None


def _run_stable_ts_script(
    script_source: str,
    args: List[str],
    timeout_s: int,
    progress_cb: Optional[Callable[[str], None]],
) -> Dict:
    engine = StableTSAlignmentEngine()
    python_path = engine.venv_python()
    if not python_path.is_file():
        raise RuntimeError(
            "Stable-TS environment not found:\n"
            + str(python_path)
            + "\n\nRun install\\install_alignment.bat and select Stable-TS to create it."
        )

    from config import HF_CACHE_DIR, ROOT_DIR

    env = os.environ.copy()
    env["HF_HOME"] = str(HF_CACHE_DIR)
    env["TORCH_HOME"] = str(Path(ROOT_DIR) / "models" / "torch_hub")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONNOUSERSITE"] = "1"
    os.makedirs(env["HF_HOME"], exist_ok=True)
    os.makedirs(env["TORCH_HOME"], exist_ok=True)

    cert_path = _windows_certificate_bundle(env)
    script_fd, script_path = tempfile.mkstemp(
        suffix=".py",
        prefix="stable_ts_worker_",
    )
    json_fd, json_path = tempfile.mkstemp(
        suffix=".json",
        prefix="stable_ts_result_",
    )
    os.close(json_fd)

    process = None
    timer = None
    timed_out = threading.Event()
    stderr_tail: List[str] = []

    def kill_process() -> None:
        timed_out.set()
        if process is not None:
            try:
                process.kill()
            except OSError:
                pass

    def drain_stdout(stream) -> None:
        try:
            for line in stream:
                line = line.rstrip("\r\n")
                if line:
                    logger.info("[Stable-TS] %s", line)
        except Exception:
            logger.debug("Stable-TS stdout drain failed.", exc_info=True)

    try:
        with os.fdopen(script_fd, "w", encoding="utf-8") as handle:
            handle.write(script_source)

        command = [str(python_path), script_path]
        command.extend(str(argument) for argument in args)
        command.append(json_path)

        popen_kwargs = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            **popen_kwargs,
        )
        timer = threading.Timer(max(1, int(timeout_s)), kill_process)
        timer.daemon = True
        timer.start()

        stdout_thread = threading.Thread(
            target=drain_stdout,
            args=(process.stdout,),
            daemon=True,
        )
        stdout_thread.start()

        for raw_line in process.stderr:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            logger.info("[Stable-TS] %s", line)
            stderr_tail.append(line)
            if len(stderr_tail) > 30:
                stderr_tail.pop(0)
            if progress_cb and line.startswith("[status] "):
                progress_cb(line[len("[status] "):])

        process.wait()
        stdout_thread.join(timeout=5)

        if timed_out.is_set():
            raise RuntimeError(
                f"Stable-TS subprocess exceeded the time limit of {timeout_s} seconds."
            )
        if process.returncode != 0:
            details = "\n".join(stderr_tail) or "(no logs)"
            raise RuntimeError(
                f"Stable-TS subprocess failed (code {process.returncode}).\n\n{details}"
            )

        with open(json_path, "r", encoding="utf-8") as handle:
            raw_result = handle.read().strip()
        if not raw_result:
            raise RuntimeError("Stable-TS subprocess returned an empty result.")
        result = json.loads(raw_result)
        if not isinstance(result, dict):
            raise RuntimeError("Stable-TS subprocess returned an invalid result.")
        return result
    finally:
        if timer is not None:
            timer.cancel()
        if process is not None and process.poll() is None:
            try:
                process.kill()
                process.wait(timeout=10)
            except Exception:
                pass
        for temporary_path in (script_path, json_path, cert_path):
            if temporary_path:
                try:
                    if os.path.exists(temporary_path):
                        os.remove(temporary_path)
                except OSError:
                    logger.debug(
                        "Could not remove temporary Stable-TS file %s.",
                        temporary_path,
                        exc_info=True,
                    )


def create_backend(
    model_dir: str,
    device: str,
    options: Optional[Dict] = None,
) -> StableTSAlignmentBackend:
    return StableTSAlignmentBackend(model_dir, device, options)


ENGINE_CLASS = StableTSAlignmentEngine

if not _RUNTIME_IMPORT:
    register_engine(StableTSAlignmentEngine())
