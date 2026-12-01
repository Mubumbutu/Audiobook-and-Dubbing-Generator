# whisperx_backend.py
"""WhisperX ASR engine and shared subprocess runner.

The module keeps the public ASR API used by the application and exposes
_run_asr_script for WhisperX-based verification, diarization and alignment jobs.
"""

import hashlib
import json
import logging
import os
import subprocess
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from huggingface_hub import snapshot_download
from PyQt6.QtCore import pyqtSignal

from config import (
    ROOT_DIR,
    WHISPER_DIR,
    WHISPER_REPOS,
    WHISPER_SIZES,
    WHISPER_SIZE_MB,
    WHISPERX_PYTHON,
    WHISPERX_ALIGN_DIR,
    WHISPERX_TIMEOUT_S,
    HF_CACHE_DIR,
)
from tts_backends import InferenceError
from asr_engines import ASREngine
from workers import BaseWorker

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None
    _TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)

WHISPERX_SECONDS_PER_ITEM = 120


def _run_asr_script(
    script_source: str,
    args: List[str],
    timeout_s: int,
    hf_token: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    python_path: Optional[Path] = None,
    label: str = "WhisperX",
    install_hint: str = "install\\whisperx_install.bat",
) -> dict:
    """Run a self-contained script in a dedicated venv (WhisperX by default).

    The script receives ``args`` followed by the path to its output JSON file.
    Lines written to stderr using ``[status] `` are forwarded to progress_cb.
    """
    python_path = Path(python_path or WHISPERX_PYTHON)
    if not python_path.is_file():
        raise InferenceError(
            f"{label} environment not found:\n{python_path}\n\n"
            f"Run {install_hint} to create it."
        )

    env = os.environ.copy()
    env["HF_HOME"] = str(HF_CACHE_DIR)
    env["TORCH_HOME"] = str(ROOT_DIR / "models" / "torch_hub")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if hf_token:
        env["HF_TOKEN"] = hf_token
        env["HUGGING_FACE_HUB_TOKEN"] = hf_token

    cert_path = None
    script_path = None
    json_path = None
    script_fd = None
    proc = None
    timer = None
    timed_out = threading.Event()
    stderr_tail: List[str] = []

    if os.name == "nt":
        try:
            import ssl

            windows_certs = []
            seen_certs = set()
            for store_name in ("ROOT", "CA"):
                try:
                    certificates = ssl.enum_certificates(store_name)
                except (OSError, ValueError):
                    continue
                for cert_bytes, encoding_type, trust in certificates:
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
                    if fingerprint in seen_certs:
                        continue
                    seen_certs.add(fingerprint)
                    windows_certs.append(ssl.DER_cert_to_PEM_cert(cert_bytes))

            if windows_certs:
                existing_certs = []
                cert_sources = [
                    env.get("SSL_CERT_FILE"),
                    ssl.get_default_verify_paths().cafile,
                ]
                checked_paths = set()
                for source in cert_sources:
                    if not source:
                        continue
                    source_path = os.path.abspath(source)
                    if source_path in checked_paths:
                        continue
                    checked_paths.add(source_path)
                    if not os.path.isfile(source_path):
                        continue
                    try:
                        with open(source_path, "r", encoding="ascii") as handle:
                            existing_certs.append(handle.read())
                    except (OSError, UnicodeError):
                        pass

                cert_fd, cert_path = tempfile.mkstemp(
                    suffix=".pem", prefix="windows_ca_"
                )
                with os.fdopen(cert_fd, "w", encoding="ascii") as handle:
                    for bundle in existing_certs:
                        handle.write(bundle.rstrip() + "\n")
                    for certificate in windows_certs:
                        handle.write(certificate)
                env["SSL_CERT_FILE"] = cert_path
                logger.info(
                    "Using %d trusted Windows certificates for HTTPS requests.",
                    len(windows_certs),
                )
        except Exception as exc:
            if cert_path and os.path.exists(cert_path):
                try:
                    os.remove(cert_path)
                except OSError:
                    pass
            cert_path = None
            logger.warning("Could not export Windows certificates: %s", exc)

    def kill_process() -> None:
        timed_out.set()
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass

    def drain_stdout(stream) -> None:
        try:
            for output_line in stream:
                output_line = output_line.rstrip("\r\n")
                if output_line:
                    logger.info(output_line)
        except Exception:
            logger.debug("Could not drain WhisperX stdout.", exc_info=True)

    try:
        script_fd, script_path = tempfile.mkstemp(
            suffix=".py", prefix="whisperx_worker_"
        )
        json_fd, json_path = tempfile.mkstemp(
            suffix=".json", prefix="whisperx_result_"
        )
        os.close(json_fd)

        with os.fdopen(script_fd, "w", encoding="utf-8") as handle:
            script_fd = None
            handle.write(script_source)

        command = [str(python_path), script_path]
        command.extend(str(argument) for argument in args)
        command.append(json_path)

        popen_kwargs: Dict = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        proc = subprocess.Popen(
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
            args=(proc.stdout,),
            daemon=True,
        )
        stdout_thread.start()

        for raw_line in proc.stderr:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            logger.info(line)
            stderr_tail.append(line)
            if len(stderr_tail) > 30:
                del stderr_tail[0]
            if progress_cb and line.startswith("[status] "):
                try:
                    progress_cb(line[len("[status] "):])
                except Exception:
                    logger.exception("WhisperX progress callback failed.")

        proc.wait()
        stdout_thread.join(timeout=5)

        if timed_out.is_set():
            raise InferenceError(
                f"{label} subprocess exceeded the time limit of "
                f"{timeout_s} s and was terminated."
            )

        if proc.returncode != 0:
            last_output = "\n".join(stderr_tail) or "(no logs)"
            raise InferenceError(
                f"{label} subprocess error (code {proc.returncode}).\n\n"
                f"{last_output}"
            )

        try:
            with open(json_path, "r", encoding="utf-8") as handle:
                raw_result = handle.read().strip()
        except OSError as exc:
            raise InferenceError(
                f"Could not read the {label} subprocess result: {exc}"
            ) from exc

        if not raw_result:
            raise InferenceError(f"{label} subprocess returned no result.")

        try:
            result = json.loads(raw_result)
        except json.JSONDecodeError as exc:
            raise InferenceError(
                f"{label} subprocess returned invalid JSON.\n\n"
                + "\n".join(stderr_tail[-10:])
            ) from exc

        if not isinstance(result, dict):
            raise InferenceError(f"{label} subprocess returned an invalid result type.")
        return result
    finally:
        if timer is not None:
            timer.cancel()
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass
        if script_fd is not None:
            try:
                os.close(script_fd)
            except OSError:
                pass
        for temporary_path in (script_path, json_path, cert_path):
            if temporary_path:
                try:
                    if os.path.exists(temporary_path):
                        os.unlink(temporary_path)
                except OSError:
                    logger.debug(
                        "Could not remove temporary WhisperX file %s.",
                        temporary_path,
                        exc_info=True,
                    )


_WHISPERX_ASR_SCRIPT = r"""
import sys
import os
import json
import traceback
import numpy as np


def status(message):
    sys.stderr.write("[status] " + str(message) + "\n")
    sys.stderr.flush()


def log(message):
    sys.stderr.write(str(message) + "\n")
    sys.stderr.flush()


def emit_item(item):
    status("item:" + json.dumps(item, ensure_ascii=False))


def load_audio_16k(path):
    import soundfile as sf
    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        try:
            import librosa
            audio = librosa.resample(
                audio, orig_sr=sample_rate, target_sr=16000
            )
        except ImportError:
            from scipy.signal import resample_poly
            from math import gcd
            divisor = gcd(int(sample_rate), 16000)
            audio = resample_poly(
                audio, 16000 // divisor, int(sample_rate) // divisor
            )
    return np.ascontiguousarray(audio, dtype=np.float32)


def main():
    input_json, cancel_flag, output_json = sys.argv[1:4]
    with open(input_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    model_dir = payload["model_dir"]
    model_id = payload["model"]
    device = payload["device"]
    do_align = bool(payload.get("align"))
    align_dir = payload["align_dir"]
    items = payload["items"]

    import torch
    if device == "cuda" and not torch.cuda.is_available():
        status(
            "Warning: CUDA is not available in the WhisperX environment; "
            "falling back to CPU (int8)."
        )
        device = "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    status("Importing WhisperX…")
    import whisperx
    status("Loading Whisper model…")
    asr_options = {"beam_size": 5}
    try:
        model = whisperx.load_model(
            model_dir,
            device,
            compute_type=compute_type,
            asr_options=asr_options,
            vad_method="silero",
        )
    except TypeError:
        model = whisperx.load_model(
            model_dir,
            device,
            compute_type=compute_type,
            asr_options=asr_options,
        )

    align_models = {}
    align_errors = {}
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
                "language": item.get("language") or "",
                "model": model_id,
            }
            status("Recognizing " + str(number) + "/" + str(total) + "…")

            try:
                audio = load_audio_16k(item["audio_path"])
                requested_language = item.get("language") or None
                result = model.transcribe(
                    audio,
                    language=requested_language,
                    task="transcribe",
                )
                detected_language = (
                    result.get("language") or requested_language or "en"
                )
                segments = result.get("segments") or []

                if do_align and segments:
                    if detected_language in align_errors:
                        log(
                            "Alignment unavailable for "
                            + str(detected_language)
                            + ": "
                            + align_errors[detected_language]
                        )
                    else:
                        try:
                            if detected_language not in align_models:
                                status(
                                    "Loading alignment model ("
                                    + str(detected_language)
                                    + ")…"
                                )
                                os.makedirs(align_dir, exist_ok=True)
                                align_models[detected_language] = (
                                    whisperx.load_align_model(
                                        language_code=detected_language,
                                        device=device,
                                        model_dir=align_dir,
                                    )
                                )
                            align_model, metadata = align_models[detected_language]
                            aligned = whisperx.align(
                                segments,
                                align_model,
                                metadata,
                                audio,
                                device,
                                return_char_alignments=False,
                            )
                            if aligned.get("segments"):
                                segments = aligned["segments"]
                        except Exception as exc:
                            align_errors[detected_language] = str(exc)
                            log(
                                "Warning: alignment failed; returning text "
                                "without alignment."
                            )
                            log(traceback.format_exc())

                text_parts = [
                    str(segment.get("text", "")).strip()
                    for segment in segments
                ]
                entry["text"] = " ".join(
                    part for part in text_parts if part
                ).strip()
                # The ASR contract always carries its native segments.  Word-level
                # alignment is performed by the separately selected Alignment Engine.
                entry["segments"] = segments
                entry["language"] = detected_language
                entry["ok"] = bool(entry["text"] or segments)
                if not entry["ok"]:
                    entry["error"] = "WhisperX returned an empty transcript."
            except Exception as exc:
                log(traceback.format_exc())
                entry["error"] = str(exc)
                if device == "cuda":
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
        align_models.clear()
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
    status("WhisperX ASR finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
"""


class WhisperXEngine(ASREngine):
    engine_id = "whisperx"
    display_name = "WhisperX"
    venv_name = "venv_whisperx"
    installer_script = "install_asr.bat"
    supports_download = True

    def __init__(self, model_dir=None):
        self.model_dir = Path(model_dir or WHISPER_DIR)
        self.device = (
            "cuda"
            if (_TORCH_AVAILABLE and torch.cuda.is_available())
            else "cpu"
        )

    def models(self) -> List[Tuple[str, str]]:
        return [
            (size, f"{size} {WHISPER_SIZE_MB.get(size, '')}".strip())
            for size in WHISPER_SIZES
        ]

    def default_model(self) -> str:
        if "large-v3" in WHISPER_SIZES:
            return "large-v3"
        return WHISPER_SIZES[0] if WHISPER_SIZES else ""

    def model_path(self, model: str) -> Path:
        return self.model_dir / model

    def is_ready(self) -> Tuple[bool, str]:
        from config import STATE_DIR

        python_path = Path(WHISPERX_PYTHON)
        marker = Path(STATE_DIR) / "whisperx.ok"
        legacy_marker = python_path.parent.parent / ".whisperx_ok"
        if not python_path.is_file():
            return False, (
                f"WhisperX environment not found:\n{python_path}\n\n"
                "Run install\\install_asr.bat and select WhisperX."
            )
        if not (marker.is_file() or legacy_marker.is_file()):
            return False, (
                "WhisperX environment is incomplete. "
                "Run install\\install_asr.bat and select WhisperX."
            )
        return True, ""

    def is_model_downloaded(self, model: str) -> bool:
        model_path = self.model_path(model)
        return model_path.is_dir() and any(model_path.iterdir())

    def download_model(
        self,
        model: str,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        if model not in WHISPER_REPOS:
            raise InferenceError(f"Unknown Whisper model: {model}")

        destination = self.model_path(model)
        destination.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(f"Downloading Whisper {model}…", 0.0)
        snapshot_download(
            repo_id=WHISPER_REPOS[model],
            local_dir=str(destination),
        )
        if progress_cb:
            progress_cb(f"✓ Whisper {model} downloaded!", 1.0)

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
        if not self.is_model_downloaded(model):
            raise InferenceError(
                f"Whisper model '{model}' is not downloaded.\n"
                "Click 'Download model' first."
            )
        if not items:
            return {"results": [], "cancelled": False, "engine": self.engine_id}

        input_fd, input_path = tempfile.mkstemp(
            suffix=".json", prefix="whisperx_asr_in_"
        )
        os.close(input_fd)
        try:
            payload_items = []
            for item in items:
                language = (item.get("language") or "").strip()
                if language == "auto":
                    language = ""
                payload_items.append({
                    "key": item["key"],
                    "audio_path": item["audio_path"],
                    "language": language,
                })

            payload = {
                "model": model,
                "model_dir": str(self.model_path(model)),
                "device": self.device,
                # Do not run WhisperX's private aligner here.  The application
                # invokes the user's selected Alignment Engine in TranscribeWorker.
                "align": False,
                "align_dir": str(WHISPERX_ALIGN_DIR),
                "items": payload_items,
            }
            with open(input_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)

            def on_status(message: str) -> None:
                if message.startswith("item:"):
                    try:
                        result = json.loads(message[len("item:"):])
                        item_cb(int(result.get("key", -1)), result)
                        return
                    except Exception:
                        logger.debug("Could not parse WhisperX item event.", exc_info=True)
                status_cb(message)

            timeout = WHISPERX_TIMEOUT_S + WHISPERX_SECONDS_PER_ITEM * len(items)
            result = _run_asr_script(
                _WHISPERX_ASR_SCRIPT,
                [input_path, cancel_flag or ""],
                timeout,
                None,
                on_status,
            )
            result.setdefault("engine", self.engine_id)
            return result
        finally:
            try:
                if os.path.exists(input_path):
                    os.remove(input_path)
            except OSError:
                logger.debug("Could not remove ASR input file %s.", input_path)


class WhisperBackend:
    """Backward-compatible facade used by older application code."""

    def __init__(self, model_dir: Path):
        self._engine = WhisperXEngine(model_dir)
        self.model_dir = self._engine.model_dir
        self.device = self._engine.device

    def model_path(self, size: str) -> Path:
        return self._engine.model_path(size)

    def is_downloaded(self, size: str) -> bool:
        return self._engine.is_model_downloaded(size)

    def download(
        self,
        size: str,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        self._engine.download_model(size, progress_cb)

    def transcribe(
        self,
        audio_path: str,
        size: str = "large-v3",
        language: Optional[str] = None,
        progress_cb: Optional[Callable] = None,
    ) -> str:
        callback = progress_cb or (lambda _message: None)
        result = self._engine.transcribe(
            [{"key": 0, "audio_path": audio_path, "language": language or ""}],
            size,
            callback,
            lambda _key, _item: None,
            "",
        )
        entries = result.get("results") or []
        if not entries or not entries[0].get("ok"):
            error = (
                entries[0].get("error") if entries else ""
            ) or "WhisperX returned no result."
            raise InferenceError(str(error))
        if progress_cb:
            progress_cb("✓ Transcription complete")
        return str(entries[0].get("text", "")).strip()


class WhisperDownloadWorker(BaseWorker):
    finished = pyqtSignal()

    def __init__(self, whisper_backend, size: str):
        super().__init__()
        self.wb = whisper_backend
        self.size = size

    def run(self) -> None:
        try:
            self.wb.download(
                self.size,
                lambda message, _progress: self.status.emit(message),
            )
            self.finished.emit()
        except Exception:
            self.error.emit(traceback.format_exc())


class TranscribeWorker(BaseWorker):
    finished = pyqtSignal(str)

    def __init__(self, whisper_backend, path: str, size: str, language: str):
        super().__init__()
        self.wb = whisper_backend
        self.path = path
        self.size = size
        self.lang = language

    def run(self) -> None:
        try:
            text = self.wb.transcribe(
                self.path,
                self.size,
                self.lang,
                lambda message: self.status.emit(message),
            )
            self.finished.emit(text)
        except Exception:
            self.error.emit(traceback.format_exc())


ENGINE_CLASS = WhisperXEngine
