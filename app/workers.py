# workers.py
import sys
import os
import json
import time
import gc
import shutil
import logging
import tempfile
import subprocess
import traceback
import threading
import hashlib
import warnings
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Callable

import numpy as np
import soundfile as sf
from PyQt6.QtCore import QThread, pyqtSignal
from huggingface_hub import snapshot_download

try:
    import torch
    import torchaudio
    import torchaudio.functional as TAF
    TORCH_AVAILABLE = True
except ImportError as _torch_import_error:
    torch = None
    torchaudio = None
    TAF = None
    TORCH_AVAILABLE = False
    print(f"[WARN] torch/torchaudio not available in this venv: {_torch_import_error}", file=sys.stderr)

from config import (
    WHISPER_REPOS, WHISPER_SIZE_MB, ROOT_DIR, OUTPUTS_DIR, WHISPER_DIR,
    WHISPERX_PYTHON, WHISPERX_ALIGN_DIR, HF_CACHE_DIR,
    WHISPERX_TIMEOUT_S,
)
from utils import (
    _get_wav_duration,
    _fmt,
    _fmt_ms,
    _check_ffmpeg,
    _normalize_text_for_tts as _format_text_for_tts,
)
from number_normalizer import detect_language, convert_numbers_in_text
from tts_backends import InferenceError
from speech_extractor_engines import extract_with_engine, DEFAULT_ENGINE_ID, DEFAULT_MODEL_ID

logger = logging.getLogger(__name__)


class BaseWorker(QThread):
    status  = pyqtSignal(str)
    error   = pyqtSignal(str)


class DownloadModelWorker(BaseWorker):
    finished = pyqtSignal()
 
    def __init__(self, backend, hf_token: Optional[str] = None):
        super().__init__()
        self.backend   = backend
        self.hf_token  = hf_token
 
    def run(self):
        try:
            if self.hf_token:
                os.environ["HF_TOKEN"]               = self.hf_token
                os.environ["HUGGING_FACE_HUB_TOKEN"] = self.hf_token
            self.backend.download(
                self.backend.model_dir,
                lambda m, p=0.0: self.status.emit(m),
            )
            self.finished.emit()
        except Exception:
            self.error.emit(traceback.format_exc())

class LoadModelWorker(BaseWorker):
    finished = pyqtSignal()

    def __init__(self, backend):
        super().__init__()
        self.backend = backend

    def run(self):
        try:
            self.backend.load_model(lambda m: self.status.emit(m))
            self.finished.emit()
        except Exception:
            self.error.emit(traceback.format_exc())


class TTSWorker(QThread):
    progress  = pyqtSignal(int, str, bool)
    item_done = pyqtSignal(int, str, bool)
    finished  = pyqtSignal()
 
    def __init__(self, backend, fragments: List[Dict], output_dir: str,
                 reference_audio: Optional[str] = None,
                 reference_text: Optional[str] = None,
                 filename_prefix: str = "fragment",
                 generation_settings: Optional[Dict] = None,
                 normalize_audio: bool = False,
                 speaker_voices: Optional[Dict] = None,
                 reserved_paths: Optional[set] = None,
                 retry_until_fit: bool = False,
                 max_retries: int = 0,
                 retry_tolerance_s: float = 0.0):
        super().__init__()
        self.backend             = backend
        self.fragments           = fragments
        self.output_dir          = output_dir
        self.reference_audio     = reference_audio
        self.reference_text      = reference_text
        self.filename_prefix     = filename_prefix
        self.generation_settings = generation_settings or {}
        self.normalize_audio     = normalize_audio
        self.speaker_voices      = speaker_voices or {}
        self.reserved_paths      = set(reserved_paths or set())
        self.retry_until_fit     = bool(retry_until_fit)
        self.max_retries         = max(0, int(max_retries))
        self.retry_tolerance_s   = max(0.0, float(retry_tolerance_s))
        self._cancelled          = False
 
    def request_cancel(self) -> None:
        self._cancelled = True
 
    def run(self) -> None:
        if self.backend is None or not self.backend.is_loaded:
            self.progress.emit(-1, "Model not loaded — cannot start synthesis.", True)
            self.finished.emit()
            return

        os.makedirs(self.output_dir, exist_ok=True)

        gc_counter = 0
        language_sample = " ".join(
            str(fragment.get("text") or "")
            for fragment in self.fragments[:80]
        )
        normalization_language = detect_language(
            language_sample,
            settings=self.generation_settings,
        )

        for fragment in self.fragments:
            if self._cancelled:
                break

            idx    = fragment.get("index", 0)
            raw    = fragment.get("text", "").strip()
            prefix = (fragment.get("prefix") or "").strip()
            suffix = (fragment.get("suffix") or "").strip()
            parts  = [x for x in [prefix, raw, suffix] if x]
            text = " ".join(parts)

            if normalization_language and normalization_language != "unknown":
                text = convert_numbers_in_text(text, normalization_language)

            text = _format_text_for_tts(text)

            if not text:
                self.item_done.emit(idx, "", False)
                continue

            if fragment.get('output_path'):
                output_path = fragment['output_path']
                self.reserved_paths.add(output_path)
            else:
                n = idx + 1
                while True:
                    candidate = os.path.join(
                        self.output_dir, f"{self.filename_prefix}_{n:03d}.wav"
                    )
                    if candidate not in self.reserved_paths:
                        break
                    n += 1
                output_path = candidate
                self.reserved_paths.add(output_path)

            self.progress.emit(idx, f"Synthesizing fragment {idx + 1}…", False)

            extra_settings: Dict = {}
            if self.speaker_voices:
                speaker = fragment.get("speaker") or ""
                sv = self.speaker_voices.get(speaker) if speaker else None
                if sv:
                    if len(sv) >= 3:
                        ref_audio, ref_text, extra_settings = sv[0], sv[1], sv[2] or {}
                    else:
                        ref_audio, ref_text = sv[0], sv[1]
                else:
                    ref_audio = self.reference_audio
                    ref_text  = self.reference_text
            else:
                ref_audio = self.reference_audio
                ref_text  = self.reference_text

            merged_settings = dict(self.generation_settings)
            if extra_settings:
                merged_settings.update(extra_settings)

            start_ms = fragment.get("start_ms", 0) or 0
            end_ms   = fragment.get("end_ms", 0) or 0
            srt_end  = fragment.get("srt_end_ms", end_ms)
            if srt_end is None:
                srt_end = end_ms
            slot_s = (srt_end - start_ms) / 1000.0
            tol_s  = self.retry_tolerance_s

            def _fits(d: float, _slot=slot_s, _tol=tol_s) -> bool:
                if _tol <= 0.0:
                    return d <= _slot
                return round(d - _slot, 1) <= _tol + 1e-9

            if self.retry_until_fit and self.max_retries > 0 and slot_s > 0:
                max_attempts = 1 + self.max_retries
            else:
                max_attempts = 1

            temp_files: List[Tuple[float, str]] = []

            try:
                best_dur = None
                attempts = 0

                for attempt in range(1, max_attempts + 1):
                    attempts = attempt
                    try:
                        audio, sr = self.backend.generate(
                            text=text,
                            reference_audio_path=ref_audio,
                            reference_text=ref_text,
                            progress_cb=lambda m, _i=idx: self.progress.emit(_i, m, False),
                            **merged_settings,
                        )

                        min_samples = max(1, int(sr * 0.05))
                        if audio is None or len(audio) < min_samples:
                            raise ValueError(
                                f"Generated audio is too short "
                                f"({0 if audio is None else len(audio)} samples / "
                                f"{0.0 if audio is None else len(audio) / max(1, sr):.3f}s) "
                                f"for fragment {idx + 1}"
                            )

                        if self.normalize_audio:
                            max_val = float(np.abs(audio).max())
                            if max_val > 0:
                                audio = audio * (0.92 / max_val)

                        dur = len(audio) / max(1, sr)
                        attempt_path = f"{output_path}.try{attempt}.tmp"
                        sf.write(attempt_path, audio, sr, subtype="PCM_16", format="WAV")
                    except Exception:
                        if not temp_files:
                            raise
                        attempts = attempt - 1
                        break

                    temp_files.append((dur, attempt_path))
                    del audio

                    if best_dur is None or dur < best_dur:
                        best_dur = dur

                    if _fits(best_dur):
                        break
                    if self._cancelled:
                        break

                    if attempt < max_attempts:
                        self.progress.emit(
                            idx,
                            f"Fragment {idx + 1}: {dur:.1f}s exceeds {slot_s:.1f}s slot — "
                            f"retry {attempt}/{max_attempts - 1}…",
                            False,
                        )

                best_dur, best_path = min(temp_files, key=lambda c: c[0] - slot_s)

                replaced = False
                last_err: Optional[Exception] = None
                for _retry in range(20):
                    try:
                        os.replace(best_path, output_path)
                        replaced = True
                        break
                    except PermissionError as _e:
                        last_err = _e
                        time.sleep(0.25)

                if not replaced:
                    raise PermissionError(
                        f"Output file is locked by another process "
                        f"(video preview or audio player). "
                        f"Close the video preview and retry. "
                        f"Path: {output_path}"
                    ) from last_err

                temp_files = [c for c in temp_files if c[1] != best_path]

                if max_attempts > 1 and not _fits(best_dur):
                    done_msg = (
                        f"✓ Fragment {idx + 1} done — best of {attempts} attempts is still "
                        f"{best_dur - slot_s:.1f}s over the slot"
                    )
                elif max_attempts > 1 and best_dur > slot_s:
                    done_msg = (
                        f"✓ Fragment {idx + 1} accepted within tolerance — "
                        f"+{best_dur - slot_s:.1f}s over the slot "
                        f"after {attempts} attempt(s)"
                    )
                elif attempts > 1:
                    done_msg = f"✓ Fragment {idx + 1} fits the slot after {attempts} attempts"
                else:
                    done_msg = f"✓ Fragment {idx + 1} done"

                self.progress.emit(idx, done_msg, False)
                self.item_done.emit(idx, output_path, False)

            except Exception as e:
                msg = str(e)
                self.progress.emit(idx, f"❌ Fragment {idx + 1} failed: {msg}", True)
                self.item_done.emit(idx, msg, True)

            finally:
                for _dur, tmp_path in temp_files:
                    try:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                    except OSError:
                        logger.warning(f"Could not remove temporary file: {tmp_path}")
                gc_counter += 1
                if gc_counter >= 25:
                    gc_counter = 0
                    gc.collect()
                    if TORCH_AVAILABLE and torch.cuda.is_available():
                        torch.cuda.empty_cache()

            if self._cancelled:
                break

        self.finished.emit()
        


class GenerateWorker(BaseWorker):
    finished = pyqtSignal(object, int)

    def __init__(self, backend, text: str, ref_audio: Optional[str],
                 ref_text: Optional[str], settings: Dict,
                 normalize_audio: bool = False):
        super().__init__()
        self.backend         = backend
        self.text            = text
        self.ref_audio       = ref_audio
        self.ref_text        = ref_text
        self.settings        = settings
        self.normalize_audio = normalize_audio

    def run(self):
        if self.backend is None:
            self.error.emit("Backend is None")
            return
        try:
            language = detect_language(self.text, settings=self.settings)
            prepared_text = self.text

            if language and language != "unknown":
                prepared_text = convert_numbers_in_text(prepared_text, language)

            prepared_text = _format_text_for_tts(prepared_text)
            audio, sr = self.backend.generate(
                text=prepared_text,
                reference_audio_path=self.ref_audio,
                reference_text=self.ref_text,
                progress_cb=lambda m: self.status.emit(m),
                **self.settings,
            )
            if self.normalize_audio and audio is not None and len(audio) > 0:
                max_val = float(np.abs(audio).max())
                if max_val > 0:
                    audio = audio * (0.92 / max_val)
            self.finished.emit(audio, sr)
        except Exception:
            self.error.emit(traceback.format_exc())


class AudioPreprocessor:

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def process(
        self,
        input_path: str,
        target_sr: int = 44100,
        to_mono: bool = True,
        isolate_speech: bool = False,
        normalize: bool = True,
        device: str = "cpu",
        progress_cb: Optional[Callable] = None,
        output_name: Optional[str] = None,
        speech_extractor_id: str = DEFAULT_ENGINE_ID,
        speech_extractor_model: str = DEFAULT_MODEL_ID,
    ) -> str:
        def status(msg):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        status("Loading audio file…")
        audio, sr = sf.read(input_path, dtype="float32", always_2d=True)
        status(f"  Loaded: {sr}Hz, {audio.shape[1]}ch, {len(audio)/sr:.1f}s")

        if to_mono and audio.shape[1] > 1:
            status("Converting stereo → mono…")
            audio = audio.mean(axis=1, keepdims=True)

        if sr != target_sr:
            status(f"Resampling {sr}Hz → {target_sr}Hz…")
            audio, sr = self._resample(audio[:, 0], sr, target_sr)
            audio = audio[:, np.newaxis]

        if isolate_speech:
            status(f"Isolating speech ({speech_extractor_id} / {speech_extractor_model})…")
            audio_1d, sr = self._isolate_speech(
                audio[:, 0], sr, device, status, speech_extractor_id, speech_extractor_model
            )
            audio = audio_1d[:, np.newaxis]

        if normalize:
            max_val = float(np.abs(audio).max())
            if max_val > 0:
                audio = audio * (0.92 / max_val)

        if output_name:
            out_path = str(self.output_dir / output_name)
        else:
            stem = Path(input_path).stem
            h = hashlib.md5(str(input_path).encode()).hexdigest()[:8]
            out_path = str(self.output_dir / f"reference_processed_{stem}_{h}.wav")

        sf.write(out_path, audio, sr, subtype="PCM_16")

        dur = len(audio) / sr
        status(f"✓ Done: WAV PCM_16 | {sr}Hz | mono | {dur:.1f}s → {out_path}")
        return out_path

    @staticmethod
    def _resample(audio_1d: np.ndarray, orig_sr: int, target_sr: int) -> Tuple[np.ndarray, int]:
        try:
            import librosa
            resampled = librosa.resample(audio_1d, orig_sr=orig_sr, target_sr=target_sr)
            return resampled, target_sr
        except ImportError:
            pass
        try:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(orig_sr, target_sr)
            resampled = resample_poly(audio_1d, target_sr // g, orig_sr // g)
            return resampled.astype(np.float32), target_sr
        except Exception as e:
            raise InferenceError(f"Resampling failed:\n{e}\nInstall librosa: pip install librosa")

    @staticmethod
    def _isolate_speech(
        audio_1d: np.ndarray, sr: int, device: str, status_cb: Callable,
        engine_id: str = DEFAULT_ENGINE_ID, model_id: str = DEFAULT_MODEL_ID,
    ) -> Tuple[np.ndarray, int]:
        work_dir = Path(tempfile.mkdtemp(prefix="speech_extract_"))
        try:
            in_path = str(work_dir / "input.wav")
            out_dir = str(work_dir / "out")
            sf.write(in_path, audio_1d.astype(np.float32), int(sr), subtype="FLOAT")
            result = extract_with_engine(
                engine_id, model_id, in_path, out_dir,
                device=device,
                status_cb=lambda message: status_cb("  " + str(message)),
                want_no_speech=False,
            )
            speech_path = result.get("speech")
            if not speech_path or not os.path.isfile(str(speech_path)):
                raise InferenceError(f"{engine_id} did not produce a speech file.")
            speech, speech_sr = sf.read(str(speech_path), dtype="float32", always_2d=True)
            speech = speech.mean(axis=1).astype(np.float32)
            if int(speech_sr) != int(sr):
                status_cb(f"  Resampling speech: {speech_sr}Hz → {sr}Hz…")
                speech, _ = AudioPreprocessor._resample(speech, int(speech_sr), int(sr))
            status_cb(f"  ✓ {engine_id} finished")
            return speech, int(sr)
        finally:
            shutil.rmtree(str(work_dir), ignore_errors=True)

class AudioProcessWorker(BaseWorker):
    finished = pyqtSignal(str)

    def __init__(self, preprocessor, input_path: str, settings: Dict):
        super().__init__()
        self.preprocessor = preprocessor
        self.input_path   = input_path
        self.settings     = settings

    def run(self):
        try:
            settings = dict(self.settings)
            if "target_sr" in settings and settings["target_sr"] is None:
                try:
                    info = torchaudio.info(self.input_path)
                    settings["target_sr"] = info.sample_rate
                except Exception:
                    try:
                        _, sr = sf.read(self.input_path, dtype="float32", frames=1)
                        settings["target_sr"] = int(sr)
                    except Exception:
                        settings["target_sr"] = 44100
            output_subtype = settings.pop("output_subtype", "PCM_16")
            out = self.preprocessor.process(
                self.input_path,
                progress_cb=lambda m: self.status.emit(m),
                **settings,
            )
            if output_subtype and out and out.lower().endswith(".wav"):
                try:
                    audio, sr = sf.read(out, dtype="float32")
                    sf.write(out, audio, sr, subtype=output_subtype)
                except Exception:
                    pass
            self.finished.emit(out)
        except Exception:
            self.error.emit(traceback.format_exc())


class AudioCleanupWorker(BaseWorker):
    item_done = pyqtSignal(int, bool, str)
    finished = pyqtSignal(dict)

    def __init__(self, items: List[Dict], hold_ms: int = 30,
                 fade_ms: int = 180,
                 convert_numbers: bool = False, language: Optional[str] = None):
        super().__init__()
        self.items = list(items)
        self.hold_ms = int(hold_ms)
        self.fade_ms = int(fade_ms)
        self.convert_numbers = bool(convert_numbers)
        self.language = language
        self._cancelled = False
        self._cancel_flag = ""

    def request_cancel(self) -> None:
        self._cancelled = True
        if self._cancel_flag:
            try:
                open(self._cancel_flag, "w").close()
            except OSError:
                pass

    def _fail(self, summary: Dict, idx: int, msg: str) -> None:
        summary["failed"][idx] = msg
        self.item_done.emit(idx, False, msg)

    def run(self) -> None:
        import audio_cleanup
        from asr_backends.whisperx_backend import _run_asr_script

        summary: Dict = {"ok": [], "failed": {}, "cancelled": False}
        in_fd, in_path = tempfile.mkstemp(suffix=".json", prefix="cleanup_in_")
        os.close(in_fd)
        flag_fd, flag_path = tempfile.mkstemp(suffix=".flag", prefix="cleanup_cancel_")
        os.close(flag_fd)
        os.unlink(flag_path)
        self._cancel_flag = flag_path
        try:
            self.status.emit("Preparing audio cleanup…")
            language = self.language or audio_cleanup.detect_language(
                " ".join(
                    " ".join(str(it.get(k) or "") for k in ("prefix", "text", "suffix"))
                    for it in self.items
                )
            )

            payload: List[Dict] = []
            for it in self.items:
                idx = it["index"]
                if not language:
                    self._fail(summary, idx, "Could not detect the language of the text.")
                    continue
                text = audio_cleanup.build_text(it, self.convert_numbers, language)
                if not text:
                    self._fail(summary, idx, "Fragment has no text.")
                    continue
                payload.append({
                    "key": idx,
                    "audio_path": it["path"],
                    "text": text,
                    "language": language,
                })

            if not payload or self._cancelled:
                summary["cancelled"] = self._cancelled
                self.finished.emit(summary)
                return

            with open(in_path, "w", encoding="utf-8") as fh:
                json.dump({"items": payload}, fh, ensure_ascii=False)

            result = _run_asr_script(
                audio_cleanup.ALIGN_SCRIPT,
                [in_path, str(WHISPERX_ALIGN_DIR), flag_path],
                WHISPERX_TIMEOUT_S + 30 * len(payload),
                None,
                lambda m: self.status.emit(m),
            )

            by_key = {r.get("key"): r for r in result.get("results", [])}
            script_cancelled = bool(result.get("cancelled"))
            paths = {it["index"]: it["path"] for it in self.items}

            for entry in payload:
                idx = entry["key"]
                if self._cancelled and idx not in by_key:
                    summary["cancelled"] = True
                    break
                r = by_key.get(idx)
                if r is None:
                    if script_cancelled:
                        summary["cancelled"] = True
                        break
                    self._fail(summary, idx, "No alignment result returned.")
                    continue
                if not r.get("ok"):
                    self._fail(summary, idx, str(r.get("error") or "Alignment failed."))
                    continue

                path = paths[idx]
                tmp_path = ""
                try:
                    tmp_path, message = audio_cleanup.render_to_temp(
                        path, r, self.hold_ms, self.fade_ms
                    )
                    replaced = False
                    last_err: Optional[Exception] = None
                    for _ in range(20):
                        try:
                            os.replace(tmp_path, path)
                            replaced = True
                            break
                        except PermissionError as exc:
                            last_err = exc
                            time.sleep(0.25)
                    if not replaced:
                        raise PermissionError(
                            f"Output file is locked by another process: {path}"
                        ) from last_err
                    summary["ok"].append(idx)
                    self.item_done.emit(idx, True, message)
                except Exception as exc:
                    self._fail(summary, idx, str(exc))
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass

            if self._cancelled or script_cancelled:
                summary["cancelled"] = True
            self.finished.emit(summary)
        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            for tmp in (in_path, flag_path):
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass

class LektorExportThread(QThread):
    finished = pyqtSignal(bool, str)
    progress = pyqtSignal(str)

    def __init__(self, cmd: list, lektor_wav_path: str,
                 extra_tmp_paths: Optional[List[str]] = None):
        super().__init__()
        self.cmd              = cmd
        self.lektor_wav_path  = lektor_wav_path
        self.extra_tmp_paths  = extra_tmp_paths or []

    def _cleanup_tmp_files(self):
        try:
            if os.path.exists(self.lektor_wav_path):
                os.remove(self.lektor_wav_path)
        except Exception:
            pass

        for p in self.extra_tmp_paths:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass

    def run(self):
        try:
            result = subprocess.run(
                self.cmd, capture_output=True, timeout=3600,
            )
            stderr_text = result.stderr.decode(errors="replace")
            if stderr_text.strip():
                for line in stderr_text.strip().splitlines()[-20:]:
                    logger.info(f"[ffmpeg] {line}")

            if result.returncode == 0:
                self.finished.emit(True, "")
            else:
                self.finished.emit(False, stderr_text[-800:])
        except subprocess.TimeoutExpired:
            self.finished.emit(False, "Timeout — operation took too long.")
        except Exception as e:
            self.finished.emit(False, str(e))
        finally:
            self._cleanup_tmp_files()

class DubbingSpeechExtractWorker(BaseWorker):
    finished = pyqtSignal(str)

    def __init__(
        self,
        video_path: str,
        extract_speech: bool = False,
        speech_extractor_id: str = DEFAULT_ENGINE_ID,
        speech_extractor_model: str = DEFAULT_MODEL_ID,
    ):
        super().__init__()
        self.video_path = video_path
        self.extract_speech = bool(extract_speech)
        self.speech_extractor_id = str(speech_extractor_id or DEFAULT_ENGINE_ID)
        self.speech_extractor_model = str(speech_extractor_model or DEFAULT_MODEL_ID)

    def run(self):
        tmp_dir = Path(tempfile.mkdtemp(prefix="dubbing_"))
        try:
            audio_path = str(tmp_dir / "extracted_audio.wav")

            self.status.emit("Extracting audio from video (ffmpeg)…")
            r = subprocess.run(
                ["ffmpeg", "-y", "-i", self.video_path,
                 "-ac", "1", "-ar", "16000", "-vn", audio_path],
                capture_output=True, timeout=600,
            )
            if r.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg audio extraction failed:\n{r.stderr.decode(errors='replace')[-2000:]}"
                )

            self.status.emit("Converting audio to 16kHz mono PCM_16…")
            audio, sr = sf.read(str(audio_path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            if sr != 16000:
                try:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                except ImportError:
                    from scipy.signal import resample_poly
                    from math import gcd
                    g = gcd(sr, 16000)
                    audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)

            max_val = float(np.abs(audio).max())
            if max_val > 0:
                audio = audio / max_val * 0.92

            output_dir = OUTPUTS_DIR / "dubbing"
            output_dir.mkdir(parents=True, exist_ok=True)
            video_stem = Path(self.video_path).stem
            final_audio = output_dir / f"{video_stem}_audio.wav"
            sf.write(str(final_audio), audio, 16000, subtype="PCM_16")

            if self.extract_speech:
                separation_dir = tmp_dir / "speech_extraction"
                self.status.emit(
                    "Extracting speech before diarization "
                    f"({self.speech_extractor_id} / {self.speech_extractor_model})…"
                )
                result = extract_with_engine(
                    engine_id=self.speech_extractor_id,
                    model_id=self.speech_extractor_model,
                    input_path=str(final_audio),
                    output_dir=str(separation_dir),
                    device="auto",
                    status_cb=lambda message: self.status.emit(
                        f"Speech extraction: {message}"
                    ),
                    want_no_speech=False,
                )
                speech_source = result.get("speech")
                if not speech_source or not os.path.isfile(str(speech_source)):
                    raise RuntimeError(
                        "Speech extraction did not produce a valid speech audio file."
                    )
                if os.path.getsize(str(speech_source)) <= 44:
                    raise RuntimeError("The extracted speech audio file is empty.")

                speech_audio = output_dir / f"{video_stem}_speech.wav"
                shutil.copy2(str(speech_source), str(speech_audio))
                final_audio = speech_audio
                self.status.emit(
                    "Speech isolation completed. Starting speaker diarization…"
                )

            self.finished.emit(str(final_audio))
        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            shutil.rmtree(str(tmp_dir), ignore_errors=True)
            
class SpeechSuppressWorker(BaseWorker):
    finished = pyqtSignal(str, str)

    def __init__(
        self, video_path: str, output_dir: str, audio_path: Optional[str] = None,
        engine_id: str = DEFAULT_ENGINE_ID, model_id: str = DEFAULT_MODEL_ID,
    ):
        super().__init__()
        self.video_path = video_path
        self.output_dir = output_dir
        self.audio_path = audio_path
        self.engine_id = str(engine_id or DEFAULT_ENGINE_ID)
        self.model_id = str(model_id or DEFAULT_MODEL_ID)

    def run(self):
        tmp_dir = Path(tempfile.mkdtemp(prefix="speech_suppress_"))
        try:
            if self.audio_path and os.path.exists(self.audio_path):
                audio_path = self.audio_path
                self.status.emit("Speech suppression: using external audio file…")
            else:
                audio_path = str(tmp_dir / "extracted_audio.wav")
                self.status.emit("Speech suppression: extracting audio from video (ffmpeg)…")
                r = subprocess.run(
                    ["ffmpeg", "-y", "-i", self.video_path,
                     "-af", "aresample=async=1:first_pts=0",
                     "-ac", "2", "-ar", "44100", "-vn", audio_path],
                    capture_output=True, timeout=600,
                )
                if r.returncode != 0:
                    raise RuntimeError(
                        f"ffmpeg audio extraction failed:\n{r.stderr.decode(errors='replace')[-2000:]}"
                    )

            self.status.emit(
                f"Speech suppression: isolating speech with {self.engine_id} ({self.model_id})…"
            )
            separation_dir = str(tmp_dir / "separation")
            result = extract_with_engine(
                self.engine_id, self.model_id, audio_path, separation_dir,
                device="auto",
                status_cb=lambda message: self.status.emit(f"Speech suppression: {message}"),
                want_no_speech=True,
            )
            speech_src = result.get("speech")
            no_speech_src = result.get("no_speech")
            if not speech_src or not os.path.isfile(str(speech_src)):
                raise RuntimeError(f"{self.engine_id} did not produce speech.wav.")
            if not no_speech_src or not os.path.isfile(str(no_speech_src)):
                raise RuntimeError(f"{self.engine_id} did not produce no_speech.wav.")

            out_dir = Path(self.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            video_stem = Path(self.video_path).stem
            speech_dst = str(out_dir / f"_vsup_speech_{video_stem}.wav")
            no_speech_dst = str(out_dir / f"_vsup_no_speech_{video_stem}.wav")
            shutil.copy2(str(speech_src), speech_dst)
            shutil.copy2(str(no_speech_src), no_speech_dst)
            self.finished.emit(speech_dst, no_speech_dst)
        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            shutil.rmtree(str(tmp_dir), ignore_errors=True)

class VideoAudioExtractWorker(BaseWorker):
    finished = pyqtSignal(str)

    def __init__(self, video_path: str):
        super().__init__()
        self.video_path = video_path

    def run(self):
        try:
            tmp = tempfile.mktemp(suffix=".wav", prefix="vidwave_")
            self.status.emit("Extracting audio from video…")
            r = subprocess.run(
                ["ffmpeg", "-y", "-i", self.video_path,
                 "-af", "aresample=async=1:first_pts=0",
                 "-ac", "1", "-ar", "22050", "-vn", tmp],
                capture_output=True, timeout=600,
            )
            if r.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg failed:\n{r.stderr.decode(errors='replace')[-400:]}"
                )
            self.finished.emit(tmp)
        except Exception:
            self.error.emit(traceback.format_exc())
