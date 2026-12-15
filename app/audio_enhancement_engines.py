import json
import logging
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QDoubleSpinBox, QSpinBox, QCheckBox, QProgressBar, QMessageBox,
)

from config import C, ROOT_DIR, _btn, COL_STATUS
from widgets import CollapsibleSection

logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "nvidia/Real-time_RE-USE": {
        "label": "NVIDIA Real-time RE-USE",
        "backend": "re-use.py",
        "venv": "venv_audio_re_use",
        "env": "windows",
        "model_dir": ROOT_DIR / "models" / "audio_enhancement" / "Real-time_RE-USE",
        "description": "Streaming speech enhancement with configurable exit layer and look-ahead.",
        "type": "reuse",
        "supports_bandwidth_extension": True,
        "output_sample_rate": None,
    },
    "nvidia/NVIDIA-NemotronLabs-RE-USE": {
        "label": "NVIDIA NemotronLabs RE-USE",
        "backend": "re-use.py",
        "venv": "venv_audio_re_use",
        "env": "windows",
        "model_dir": ROOT_DIR / "models" / "audio_enhancement" / "NVIDIA-NemotronLabs-RE-USE",
        "description": "Universal speech enhancement. Uses the shared Audio Enhancement chunking settings; long unchunked inputs may require more GPU memory.",
        "type": "nemotron",
        "supports_bandwidth_extension": True,
        "output_sample_rate": None,
    },
    "TigreGotico/audiosronnx-lavasr": {
        "label": "AudioSRONNX — LAVASR",
        "backend": "lavasr.py",
        "venv": "venv_audio_lavasr",
        "env": "windows",
        "model_dir": ROOT_DIR / "models" / "audio_enhancement" / "audiosronnx-lavasr",
        "description": "DPDFNet removes noise first. Narrowband speech is then extended to 48 kHz with LAVASR; wideband TTS is denoised at 48 kHz without bandwidth extension.",
        "type": "lavasr",
        "output_sample_rate": 48000,
    },
    "cstr/Sidon-GGUF": {
        "label": "SaruLab Sidon v0.1 (GGUF)",
        "backend": "sidon.py",
        "venv": "venv_audio_sidon",
        "env": "windows",
        "model_dir": ROOT_DIR / "models" / "audio_enhancement" / "sidon",
        "runtime_dir": ROOT_DIR / "models" / "audio_enhancement" / "sidon_runtime",
        "description": "Multilingual speech restoration: noise and reverberation reduction with 16 kHz mono input and 48 kHz mono output. Choose a GGUF precision; only the selected variant is downloaded on first use. CrispASR automatically selects NVIDIA CUDA or CPU.",
        "type": "sidon",
        "output_sample_rate": 48000,
    },
    "mhavo/mossformer2-sr-48k-onnx": {
        "label": "MossFormer2 SR 48K (ONNX)",
        "backend": "mossformer2_sr.py",
        "venv": "venv_audio_mossformer2_sr",
        "env": "windows",
        "model_dir": ROOT_DIR / "models" / "audio_enhancement" / "mossformer2-sr-48k-onnx",
        "description": "Speech super-resolution from 16 kHz to 48 kHz. Reconstructs high-frequency detail; this model is not a denoiser. ONNX Runtime automatically uses NVIDIA CUDA when available, with CPU fallback.",
        "type": "mossformer2_sr",
        "output_sample_rate": 48000,
    },
}

BANDWIDTH_EXTENSION_OPTIONS = (
    ("Disabled (preserve original SR)", None),
    ("8 kHz", 8000),
    ("16 kHz", 16000),
    ("22.05 kHz", 22050),
    ("24 kHz", 24000),
    ("32 kHz", 32000),
    ("44.1 kHz", 44100),
    ("48 kHz (max)", 48000),
)

BANDWIDTH_EXTENSION_SAMPLE_RATES = frozenset(
    sample_rate
    for _, sample_rate in BANDWIDTH_EXTENSION_OPTIONS
    if sample_rate is not None
)

CHUNK_DEFAULTS = {
    "mode": "smart",
    "target_seconds": 18.0,
}

_CHUNK_OVERLAP_SECONDS = 0.5


def _python_for(spec: Dict) -> Path:
    return ROOT_DIR / "venvs" / spec["venv"] / "Scripts" / "python.exe"


def _model_environment_ready(spec: Dict) -> bool:
    return _python_for(spec).is_file()


def _dbfs(values: np.ndarray) -> np.ndarray:
    eps = 1e-10
    return 20.0 * np.log10(np.maximum(values, eps))


def _frame_rms(mono: np.ndarray, sample_rate: int, frame_ms: float = 20.0) -> Tuple[np.ndarray, int]:
    frame = max(1, int(sample_rate * frame_ms / 1000.0))
    count = int(np.ceil(len(mono) / frame))
    rms = np.zeros(count, dtype=np.float32)
    for i in range(count):
        part = mono[i * frame:min(len(mono), (i + 1) * frame)]
        if len(part):
            rms[i] = float(np.sqrt(np.mean(np.square(part, dtype=np.float64))))
    return rms, frame


def _adaptive_silence_threshold(levels: np.ndarray) -> float:
    finite = levels[np.isfinite(levels)]
    if finite.size == 0:
        return -42.0
    low = float(np.percentile(finite, 20))
    high = float(np.percentile(finite, 75))
    dynamic_range = max(0.0, high - low)
    threshold = low + min(10.0, max(5.0, dynamic_range * 0.18))
    threshold = min(threshold, high - 6.0)
    return float(np.clip(threshold, -75.0, -28.0))


def _vad_silence_mask(mono: np.ndarray, sample_rate: int, frame_samples: int) -> Optional[np.ndarray]:
    try:
        import webrtcvad
    except Exception:
        return None

    try:
        vad_rate = 16000
        vad_audio = _resample_audio(
            mono.astype(np.float32, copy=False).reshape(-1, 1),
            int(sample_rate), vad_rate,
        ).reshape(-1)
        vad_frame_samples = 320
        frame_bytes = vad_frame_samples * 2
        pcm = np.clip(vad_audio, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype("<i2").tobytes()
        vad = webrtcvad.Vad(2)
        vad_silence = []
        for start in range(0, len(pcm), frame_bytes):
            frame = pcm[start:start + frame_bytes]
            if len(frame) < frame_bytes:
                frame += b"\x00" * (frame_bytes - len(frame))
            try:
                vad_silence.append(not vad.is_speech(frame, vad_rate))
            except Exception:
                vad_silence.append(False)

        if not vad_silence:
            return None
        vad_silence = np.asarray(vad_silence, dtype=bool)
        original_count = int(np.ceil(len(mono) / max(1, frame_samples)))
        positions = np.arange(original_count, dtype=np.float64) * frame_samples / max(1, sample_rate)
        vad_indices = np.minimum((positions * 50.0).astype(int), len(vad_silence) - 1)
        return vad_silence[vad_indices]
    except Exception as exc:
        logger.debug("WebRTC VAD unavailable for this recording: %s", exc)
        return None


def _chunks_from_cuts(cuts: List[int], frames: int, overlap_samples: int) -> List[Dict]:
    chunks = []
    half_overlap = overlap_samples // 2
    for i, (core_start, core_end) in enumerate(zip(cuts[:-1], cuts[1:])):
        start = 0 if i == 0 else max(0, core_start - half_overlap)
        end = frames if i == len(cuts) - 2 else min(frames, core_end + (overlap_samples - half_overlap))
        chunks.append({
            "start": int(start),
            "end": int(end),
            "core_start": int(core_start),
            "core_end": int(core_end),
        })
    return chunks


def plan_smart_chunks(audio: np.ndarray, sample_rate: int, settings: Dict) -> List[Dict]:
    frames = int(audio.shape[0])
    if frames <= 0 or sample_rate <= 0:
        raise ValueError("The input audio is empty or has an invalid sample rate.")

    mode = str(settings.get("mode", "smart")).lower()
    if mode == "none":
        return [{"start": 0, "end": frames, "core_start": 0, "core_end": frames}]

    target = max(1.0, float(settings.get("target_seconds", 18.0)))
    target_samples = max(1, int(round(target * sample_rate)))
    overlap_seconds = min(_CHUNK_OVERLAP_SECONDS, target * 0.1)
    overlap_samples = int(round(overlap_seconds * sample_rate))

    if mode == "fixed":
        cuts = [0]
        cursor = 0
        while cursor + target_samples < frames:
            cursor += target_samples
            cuts.append(cursor)
        cuts.append(frames)
        return _chunks_from_cuts(cuts, frames, overlap_samples)

    if mode != "smart":
        mode = "smart"

    tolerance_seconds = min(3.0, max(0.5, target * 0.12))
    min_chunk_seconds = max(0.5, target * 0.5)
    max_chunk_seconds = max(target + tolerance_seconds, target * 1.5)
    tolerance_samples = int(round(tolerance_seconds * sample_rate))
    min_chunk_samples = max(1, int(round(min_chunk_seconds * sample_rate)))
    max_chunk_samples = max(min_chunk_samples, int(round(max_chunk_seconds * sample_rate)))

    if frames <= max_chunk_samples:
        return [{"start": 0, "end": frames, "core_start": 0, "core_end": frames}]

    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    rms, frame_samples = _frame_rms(mono.astype(np.float32, copy=False), sample_rate)
    levels = _dbfs(rms)
    threshold = _adaptive_silence_threshold(levels)
    silence = levels <= threshold

    vad_silence = _vad_silence_mask(mono.astype(np.float32, copy=False), sample_rate, frame_samples)
    if vad_silence is not None and len(vad_silence) == len(silence):
        silence &= vad_silence

    min_silence_seconds = min(0.35, max(0.12, target * 0.012))
    required_silence_frames = max(1, int(np.ceil(min_silence_seconds * sample_rate / frame_samples)))
    cuts = [0]
    cursor = 0

    while frames - cursor > max_chunk_samples:
        nominal = cursor + target_samples
        lower = max(cursor + min_chunk_samples, nominal - tolerance_samples)
        upper = min(cursor + max_chunk_samples, nominal + tolerance_samples, frames - min_chunk_samples)

        if upper <= lower:
            boundary = min(max(nominal, cursor + min_chunk_samples), frames - min_chunk_samples)
        else:
            first = max(0, lower // frame_samples)
            last = min(len(levels), int(np.ceil(upper / frame_samples)))
            runs = []
            run_start = None
            for i in range(first, last):
                if silence[i]:
                    if run_start is None:
                        run_start = i
                elif run_start is not None:
                    if i - run_start >= required_silence_frames:
                        runs.append(((run_start + i) // 2) * frame_samples)
                    run_start = None
            if run_start is not None and last - run_start >= required_silence_frames:
                runs.append(((run_start + last) // 2) * frame_samples)

            if runs:
                boundary = min(runs, key=lambda value: abs(value - nominal))
            elif last > first:
                candidates = np.arange(first, last, dtype=int)
                window_levels = levels[candidates]
                minimum_level = float(np.min(window_levels))
                near_minimum = candidates[window_levels <= minimum_level + 1.0]
                local = int(near_minimum[np.argmin(np.abs(near_minimum * frame_samples - nominal))])
                boundary = local * frame_samples + frame_samples // 2
                boundary = min(max(boundary, lower), upper)
            else:
                boundary = min(max(nominal, lower), upper)

        boundary = min(
            max(int(boundary), cursor + min_chunk_samples),
            min(cursor + max_chunk_samples, frames - min_chunk_samples),
        )
        if boundary <= cursor:
            boundary = min(cursor + target_samples, frames - min_chunk_samples)
        if boundary <= cursor:
            break
        cuts.append(boundary)
        cursor = boundary

    if cuts[-1] != frames:
        cuts.append(frames)
    return _chunks_from_cuts(cuts, frames, overlap_samples)


def _fit_audio_length(data: np.ndarray, target_frames: int) -> np.ndarray:
    if data.ndim == 1:
        data = data[:, None]
    if len(data) == target_frames:
        return data.astype(np.float32, copy=False)
    if target_frames <= 0 or len(data) <= 0:
        return np.zeros((max(0, target_frames), data.shape[1]), dtype=np.float32)
    old = np.linspace(0.0, 1.0, num=len(data), endpoint=True)
    new = np.linspace(0.0, 1.0, num=target_frames, endpoint=True)
    result = np.empty((target_frames, data.shape[1]), dtype=np.float32)
    for channel in range(data.shape[1]):
        result[:, channel] = np.interp(new, old, data[:, channel]).astype(np.float32)
    return result


def _resample_audio(data: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return data
    try:
        from scipy.signal import resample_poly
        from math import gcd
        divisor = gcd(int(source_rate), int(target_rate))
        up = int(target_rate) // divisor
        down = int(source_rate) // divisor
        return resample_poly(data, up, down, axis=0).astype(np.float32)
    except Exception:
        target_len = max(1, int(round(len(data) * target_rate / source_rate)))
        return _fit_audio_length(data, target_len)


_LIVE_WORKERS = weakref.WeakSet()


def is_audio_enhancement_running() -> bool:
    for worker in list(_LIVE_WORKERS):
        try:
            if worker.isRunning():
                return True
        except RuntimeError:
            continue
    return False

class AudioEnhancementWorker(QThread):
    progress = pyqtSignal(int, int, str)
    fragment_done = pyqtSignal(dict)
    completed = pyqtSignal(bool, str)

    def __init__(self, fragments: List[Dict], model_id: str, chunk_settings: Dict,
                 model_options: Dict, parent=None):
        super().__init__(parent)
        self.fragments = [dict(f) for f in fragments]
        self.model_id = model_id
        self.chunk_settings = dict(chunk_settings)
        self.model_options = dict(model_options)
        self._process = None
        self._temp_dir = None
        self._cancelled = False
        _LIVE_WORKERS.add(self)

    def cancel(self):
        self._cancelled = True
        self.requestInterruption()
        proc = self._process
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def _is_cancelled(self) -> bool:
        return self._cancelled or self.isInterruptionRequested()

    def _emit_progress(self, current: int, total: int, message: str):
        self.progress.emit(int(current), int(total), str(message))

    def _run_backend(self, manifest_path: Path, python_path: Path, script_path: Path,
                     total_tasks: int, poll_callback=None) -> None:
        if not python_path.is_file():
            raise RuntimeError(
                "The selected model environment is not installed. Run install\\install_audio_enhancement.bat and install this model."
            )
        if not script_path.is_file():
            raise RuntimeError(f"Audio enhancement backend is missing: {script_path}")
        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HOME"] = str(ROOT_DIR / "models" / "hf_cache")
        env["TORCH_HOME"] = str(ROOT_DIR / "models" / "torch_cache")
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        self._process = subprocess.Popen(
            [str(python_path), str(script_path), str(manifest_path)],
            cwd=str(ROOT_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            env=env, **kwargs,
        )
        lines = queue.Queue()

        def read_output():
            try:
                for line in self._process.stdout:
                    lines.put(line.rstrip("\r\n"))
            finally:
                lines.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        last_status = "Loading model..."
        completed_tasks = 0
        ended = False
        start_time = time.monotonic()
        last_poll = start_time
        while not ended:
            if self._is_cancelled() and self._process.poll() is None:
                self._process.kill()
            try:
                line = lines.get(timeout=0.15)
            except queue.Empty:
                line = ""
            if line is None:
                ended = True
            elif line:
                logger.info("Audio enhancement: %s", line)
                if line.startswith("[progress] "):
                    completed_tasks += 1
                    last_status = line[len("[progress] "):]
                    self._emit_progress(completed_tasks, total_tasks, last_status)
                    if poll_callback is not None:
                        poll_callback()
                        last_poll = time.monotonic()
                elif line.startswith("[status] "):
                    last_status = line[len("[status] "):]
                    self._emit_progress(completed_tasks, total_tasks, last_status)
                elif line.startswith("[error] "):
                    last_status = line[len("[error] "):]
                    self._emit_progress(completed_tasks, total_tasks, last_status)
            if poll_callback is not None and not ended and time.monotonic() - last_poll >= 1.0:
                poll_callback()
                last_poll = time.monotonic()
            if time.monotonic() - start_time > 43200 and self._process.poll() is None:
                self._process.kill()
                raise RuntimeError("Audio enhancement exceeded the 12-hour time limit.")
        return_code = self._process.wait()
        self._process = None
        if self._is_cancelled():
            raise InterruptedError("Audio enhancement was cancelled.")
        if return_code != 0:
            raise RuntimeError(f"The model backend exited with code {return_code}. Last status: {last_status}")

    def _prepare_tasks(self, temp_dir: Path) -> Tuple[List[Dict], Dict]:
        tasks = []
        fragment_meta = {}
        task_no = 0
        model_type = MODEL_REGISTRY[self.model_id]["type"]
        requested_bwe_sr = self.model_options.get("bandwidth_extension_sr")

        if model_type in ("reuse", "nemotron") and requested_bwe_sr not in (None, ""):
            try:
                requested_bwe_sr = int(requested_bwe_sr)
            except (TypeError, ValueError):
                raise ValueError("Invalid Bandwidth Extension sample rate.")

            if requested_bwe_sr not in BANDWIDTH_EXTENSION_SAMPLE_RATES:
                raise ValueError(
                    f"Unsupported Bandwidth Extension sample rate: {requested_bwe_sr} Hz."
                )
        else:
            requested_bwe_sr = None

        for frag_no, frag in enumerate(self.fragments):
            if self._is_cancelled():
                raise InterruptedError("Audio enhancement was cancelled.")

            source = Path(str(frag.get("output_path") or ""))

            if not source.is_file():
                self.fragment_done.emit({
                    "index": frag.get("index"),
                    "ok": False,
                    "error": f"Audio file not found: {source}",
                })
                continue

            try:
                audio, sr = sf.read(
                    str(source),
                    dtype="float32",
                    always_2d=True,
                )
            except Exception as exc:
                self.fragment_done.emit({
                    "index": frag.get("index"),
                    "ok": False,
                    "error": f"Could not read audio: {exc}",
                })
                continue

            if audio.size == 0 or int(sr) <= 0:
                self.fragment_done.emit({
                    "index": frag.get("index"),
                    "ok": False,
                    "error": "The audio file is empty or has an invalid sample rate.",
                })
                continue

            source_sr = int(sr)
            channel_count = int(audio.shape[1])
            mono = audio.mean(axis=1, dtype=np.float32)
            chunks = plan_smart_chunks(
                mono[:, None],
                source_sr,
                self.chunk_settings,
            )

            process_audio = audio
            process_sr = source_sr

            if model_type in ("reuse", "nemotron"):
                if requested_bwe_sr is None and not 8000 <= process_sr <= 48000:
                    target_sr = 48000 if process_sr > 48000 else 8000
                    process_audio = _resample_audio(
                        process_audio,
                        process_sr,
                        target_sr,
                    )
                    process_sr = target_sr

            elif model_type in ("sidon", "mossformer2_sr"):
                if process_sr < 16000:
                    self.fragment_done.emit({
                        "index": frag.get("index"),
                        "ok": False,
                        "error": (
                            f"{MODEL_REGISTRY[self.model_id]['label']} requires source audio "
                            f"at 16 kHz or higher; this fragment is {process_sr} Hz."
                        ),
                    })
                    continue

                if process_sr != 16000:
                    process_audio = _resample_audio(
                        process_audio,
                        process_sr,
                        16000,
                    )
                    process_sr = 16000

            elif model_type == "lavasr" and not 8000 <= process_sr <= 48000:
                target_sr = 48000 if process_sr > 48000 else 8000
                process_audio = _resample_audio(
                    process_audio,
                    process_sr,
                    target_sr,
                )
                process_sr = target_sr

            fragment_tasks = []
            channel_indices = list(range(channel_count))

            for chunk_no, chunk in enumerate(chunks):
                proc_start = int(round(chunk["start"] * process_sr / source_sr))
                proc_end = int(round(chunk["end"] * process_sr / source_sr))

                for channel in channel_indices:
                    channel_audio = process_audio[:, channel]
                    chunk_audio = channel_audio[proc_start:proc_end]
                    input_path = temp_dir / f"in_{task_no}.wav"
                    output_path = temp_dir / f"out_{task_no}.wav"

                    sf.write(
                        str(input_path),
                        chunk_audio,
                        process_sr,
                        subtype="PCM_16",
                    )

                    task = {
                        "task_id": task_no,
                        "fragment_index": int(frag.get("index", frag_no)),
                        "chunk_index": chunk_no,
                        "channel": channel,
                        "input_path": str(input_path),
                        "output_path": str(output_path),
                        "sample_rate": process_sr,
                        "start": chunk["start"],
                        "end": chunk["end"],
                        "core_start": chunk["core_start"],
                        "core_end": chunk["core_end"],
                    }

                    tasks.append(task)
                    fragment_tasks.append(task)
                    task_no += 1

            model_slug = re.sub(
                r"[^a-z0-9]+",
                "_",
                self.model_id.lower(),
            ).strip("_")

            out_dir = source.parent / "audio_enhanced" / model_slug
            out_dir.mkdir(parents=True, exist_ok=True)

            final_path = out_dir / f"{source.stem}_{uuid.uuid4().hex[:8]}_enhanced.wav"

            if model_type in ("reuse", "nemotron") and requested_bwe_sr is not None:
                output_sr = requested_bwe_sr
            else:
                output_sr = int(
                    MODEL_REGISTRY[self.model_id].get("output_sample_rate")
                    or source_sr
                )

            fragment_meta[int(frag.get("index", frag_no))] = {
                "index": int(frag.get("index", frag_no)),
                "source": str(source),
                "output": str(final_path),
                "source_sample_rate": source_sr,
                "output_sample_rate": output_sr,
                "frames": len(mono),
                "output_frames": max(
                    1,
                    int(round(len(mono) * output_sr / source_sr)),
                ),
                "channels": channel_count,
                "chunks": chunks,
                "tasks": fragment_tasks,
            }

        return tasks, fragment_meta

    def _reassemble(self, meta: Dict) -> np.ndarray:
        frames = int(meta["output_frames"])
        channels = int(meta["channels"])
        output_sr = int(meta["output_sample_rate"])
        source_sr = int(meta["source_sample_rate"])
        accum = np.zeros((frames, channels), dtype=np.float64)
        weights = np.zeros((frames, channels), dtype=np.float64)
        for task in meta["tasks"]:
            out_path = Path(task["output_path"])
            if not out_path.is_file() or out_path.stat().st_size <= 44:
                raise RuntimeError(f"Backend output is missing for chunk {task['chunk_index'] + 1}.")
            processed, out_sr = sf.read(str(out_path), dtype="float32", always_2d=True)
            if len(processed) == 0:
                raise RuntimeError(f"Backend returned an empty chunk: {out_path.name}")
            processed = _resample_audio(processed, int(out_sr), output_sr)
            expected = max(1, int(round((task["end"] - task["start"]) * output_sr / source_sr)))
            processed = _fit_audio_length(processed, expected)
            left_overlap = int(round((task["core_start"] - task["start"]) * output_sr / source_sr))
            right_overlap = int(round((task["end"] - task["core_end"]) * output_sr / source_sr))
            fade = np.ones(expected, dtype=np.float32)
            if left_overlap > 0:
                left_overlap = min(left_overlap, expected)
                fade[:left_overlap] = np.linspace(0.0, 1.0, left_overlap, endpoint=False, dtype=np.float32)
            if right_overlap > 0:
                right_overlap = min(right_overlap, expected)
                fade[-right_overlap:] = np.minimum(
                    fade[-right_overlap:],
                    np.linspace(1.0, 0.0, right_overlap, endpoint=False, dtype=np.float32),
                )
            start = int(round(task["start"] * output_sr / source_sr))
            end = min(frames, start + expected)
            valid = end - start
            channel = int(task["channel"])
            accum[start:end, channel] += processed[:valid, 0] * fade[:valid]
            weights[start:end, channel] += fade[:valid]
        result = np.zeros_like(accum, dtype=np.float32)
        for channel in range(channels):
            mask = weights[:, channel] > 1e-8
            result[mask, channel] = (accum[mask, channel] / weights[mask, channel]).astype(np.float32)
        return result

    def _finalize_ready_fragments(self, fragment_meta: Dict, finished: Dict[int, bool],
                                  final: bool = False) -> None:
        for index, meta in fragment_meta.items():
            if index in finished:
                continue
            if self._is_cancelled():
                if final:
                    raise InterruptedError("Audio enhancement was cancelled.")
                return
            if not final:
                if not meta["tasks"]:
                    continue
                now = time.time()
                ready = True
                for task in meta["tasks"]:
                    out_path = Path(task["output_path"])
                    try:
                        if (not out_path.is_file()
                                or out_path.stat().st_size <= 44
                                or now - out_path.stat().st_mtime < 0.5):
                            ready = False
                            break
                    except OSError:
                        ready = False
                        break
                if not ready:
                    continue
            try:
                result = self._reassemble(meta)
                sf.write(meta["output"], result, meta["output_sample_rate"], subtype="PCM_24")
            except Exception as exc:
                if final:
                    finished[index] = False
                    self.fragment_done.emit({"index": index, "ok": False, "error": str(exc)})
                continue
            finished[index] = True
            self.fragment_done.emit({
                "index": index, "ok": True,
                "output_path": meta["output"],
                "source_path": meta["source"],
                "model_id": self.model_id,
            })

    def run(self):
        self._temp_dir = Path(tempfile.mkdtemp(prefix="audio_enhancement_"))
        try:
            spec = MODEL_REGISTRY[self.model_id]
            tasks, fragment_meta = self._prepare_tasks(self._temp_dir)
            if not tasks:
                raise RuntimeError("No valid audio fragments were found.")
            model_dir = Path(spec["model_dir"])
            model_dir_value = str(model_dir)
            manifest = {
                "model_id": self.model_id,
                "model_dir": model_dir_value,
                "options": self.model_options,
                "tasks": tasks,
            }
            if spec.get("runtime_dir"):
                manifest["runtime_dir"] = str(spec["runtime_dir"])
            manifest_path = self._temp_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            script_path = Path(__file__).parent / "audio_enhancement_backends" / spec["backend"]
            self._emit_progress(0, len(tasks), "Loading model and preparing audio...")
            finished: Dict[int, bool] = {}
            self._run_backend(
                manifest_path, _python_for(spec), script_path, len(tasks),
                lambda: self._finalize_ready_fragments(fragment_meta, finished),
            )
            self._finalize_ready_fragments(fragment_meta, finished, final=True)
            successes = sum(1 for ok in finished.values() if ok)
            self.completed.emit(successes > 0, f"Audio enhancement completed: {successes}/{len(fragment_meta)} fragment(s).")
        except InterruptedError as exc:
            self.completed.emit(False, str(exc))
        except Exception as exc:
            logger.exception("Audio enhancement failed")
            self.completed.emit(False, str(exc))
        finally:
            if self._temp_dir is not None:
                import shutil
                shutil.rmtree(self._temp_dir, ignore_errors=True)


class AudioEnhancementPanel:
    def __init__(self, main_window):
        self.main = main_window
        self.section = CollapsibleSection("🎧 Audio Enhancement", C["accent"])
        self.section.setToolTip("Enhance completed TTS audio in the active Video or Ebook fragment list.")
        self.worker: Optional[AudioEnhancementWorker] = None
        self._active_fragments = {}
        self._active_tab = None

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)

        model_row = QHBoxLayout()
        model_label = QLabel("Model:")
        model_label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        model_label.setFixedWidth(72)
        self.model_combo = QComboBox()
        self.model_combo.setToolTip("Select the audio model. Model-specific controls are shown below.")
        for model_id, spec in MODEL_REGISTRY.items():
            self.model_combo.addItem(spec["label"], model_id)
        self.model_combo.currentIndexChanged.connect(self._update_model_ui)
        model_row.addWidget(model_label)
        model_row.addWidget(self.model_combo, 1)
        layout.addLayout(model_row)

        self.model_description = QLabel("")
        self.model_description.setWordWrap(True)
        self.model_description.setStyleSheet(f"color:{C['text3']};font-size:10px;")
        layout.addWidget(self.model_description)

        self.model_options_container = QWidget()
        self.model_options_layout = QVBoxLayout(self.model_options_container)
        self.model_options_layout.setContentsMargins(0, 0, 0, 0)
        self.model_options_layout.setSpacing(5)
        layout.addWidget(self.model_options_container)

        chunk_section = CollapsibleSection("🧩 Chunking", C["accent"])
        chunk_inner = QWidget()
        chunk_layout = QVBoxLayout(chunk_inner)
        chunk_layout.setContentsMargins(0, 0, 0, 0)
        chunk_layout.setSpacing(6)

        mode_row = QHBoxLayout()
        mode_label = QLabel("Mode:")
        mode_label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        mode_label.setFixedWidth(72)
        self.chunk_mode = QComboBox()
        self.chunk_mode.addItem("None — full file", "none")
        self.chunk_mode.addItem("Fixed", "fixed")
        self.chunk_mode.addItem("Smart", "smart")
        self.chunk_mode.setCurrentIndex(2)
        self.chunk_mode.setToolTip(
            "None processes the whole file. Fixed splits at equal intervals. "
            "Smart automatically looks for natural pauses near the target length."
        )
        self.chunk_mode.currentIndexChanged.connect(self._update_chunk_ui)
        mode_row.addWidget(mode_label)
        mode_row.addWidget(self.chunk_mode, 1)
        chunk_layout.addLayout(mode_row)

        self.chunk_length_row = QWidget()
        length_row = QHBoxLayout(self.chunk_length_row)
        length_row.setContentsMargins(0, 0, 0, 0)
        length_label = QLabel("Target length (s)")
        length_label.setStyleSheet(f"color:{C['text2']};font-size:10px;")
        length_label.setFixedWidth(150)
        self.chunk_length_label = length_label
        self.chunk_length = QDoubleSpinBox()
        self.chunk_length.setRange(1.0, 180.0)
        self.chunk_length.setDecimals(1)
        self.chunk_length.setSingleStep(1.0)
        self.chunk_length.setValue(CHUNK_DEFAULTS["target_seconds"])
        self.chunk_length.setToolTip(
            "Desired duration of each audio chunk. Smart mode adjusts boundaries to nearby natural pauses."
        )
        length_row.addWidget(length_label)
        length_row.addWidget(self.chunk_length, 1)
        chunk_layout.addWidget(self.chunk_length_row)

        chunk_section.add_widget(chunk_inner)
        chunk_section.expand()
        layout.addWidget(chunk_section)
        self.chunk_section = chunk_section
        self._update_chunk_ui()

        action_row = QHBoxLayout()
        self.start_button = QPushButton("✨ Enhance audio")
        self.start_button.setStyleSheet(_btn(C["accent"]))
        self.start_button.setToolTip("Choose whether to enhance all successfully generated fragments or only checked fragments.")
        self.start_button.clicked.connect(self._start)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setStyleSheet(_btn(C["error"]))
        self.cancel_button.setToolTip("Stop the current enhancement job after terminating the model process.")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        action_row.addWidget(self.start_button, 1)
        action_row.addWidget(self.cancel_button)
        layout.addLayout(action_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)
        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color:{C['text3']};font-size:10px;")
        layout.addWidget(self.status_label)

        self.section.add_widget(root)
        self._update_model_ui()

    def _update_chunk_ui(self, *_):
        mode = self.chunk_mode.currentData()
        visible = mode in ("fixed", "smart")
        self.chunk_length_row.setVisible(visible)
        if mode == "fixed":
            self.chunk_length_label.setText("Chunk length (s)")
            self.chunk_length.setToolTip("Split the audio into chunks of this duration. A shorter final chunk is kept.")
        else:
            self.chunk_length_label.setText("Target length (s)")
            self.chunk_length.setToolTip(
                "Smart mode searches automatically for natural pauses near this target duration."
            )

    def _add_model_control(self, label_text: str, widget, tooltip: str):
        row = QHBoxLayout()
        label = QLabel(label_text)
        label.setStyleSheet(f"color:{C['text2']};font-size:10px;")
        label.setFixedWidth(150)
        widget.setToolTip(tooltip)
        row.addWidget(label)
        row.addWidget(widget, 1)
        self.model_options_layout.addLayout(row)

    def _clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            child_layout = item.layout()
            if widget is not None:
                widget.deleteLater()
            elif child_layout is not None:
                self._clear_layout(child_layout)
                child_layout.deleteLater()

    def _model_assets_ready(self, spec: Dict) -> bool:
        model_dir = Path(spec["model_dir"])
        state_dir = ROOT_DIR / "state"
        if spec["type"] in ("reuse", "nemotron"):
            return (model_dir / "config.json").is_file() and (model_dir / "model.safetensors").is_file()
        if spec["type"] == "lavasr":
            marker = state_dir / "audio_enhancement_lavasr.ok"
            return marker.is_file() and model_dir.is_dir()
        if spec["type"] == "sidon":
            marker = state_dir / "audio_enhancement_sidon.ok"
            runtime_dir = Path(spec["runtime_dir"])
            runtime_ready = any(runtime_dir.rglob("crispasr.exe")) if runtime_dir.is_dir() else False
            return marker.is_file() and runtime_ready
        if spec["type"] == "mossformer2_sr":
            marker = state_dir / "audio_enhancement_mossformer2_sr.ok"
            return marker.is_file() and (model_dir / "mossformer2_sr_48k.onnx").is_file()
        return False

    def _update_model_ui(self, *_):
        self._clear_layout(self.model_options_layout)
        self.model_controls = {}
        model_id = self.model_combo.currentData()
        spec = MODEL_REGISTRY[model_id]
        self.model_description.setText(spec["description"])
        self.model_description.setToolTip(spec["description"])
        kind = spec["type"]

        if spec.get("supports_bandwidth_extension"):
            bandwidth_combo = QComboBox()
            for label, sample_rate in BANDWIDTH_EXTENSION_OPTIONS:
                bandwidth_combo.addItem(label, sample_rate)
            bandwidth_combo.setCurrentIndex(0)
            self.model_controls["bandwidth_extension_sr"] = bandwidth_combo
            self._add_model_control(
                "Bandwidth extension",
                bandwidth_combo,
                "Select the sample rate used before RE-USE inference. "
                "The enhanced output is saved at the selected rate. "
                "Disabled preserves the source sample rate.",
            )

        if kind == "reuse":
            exit_layer = QSpinBox()
            exit_layer.setRange(3, 12)
            exit_layer.setValue(6)
            self.model_controls["exit_layer"] = exit_layer
            self._add_model_control(
                "Exit layer",
                exit_layer,
                "Select the decoder exit layer used by the official offline inference path. Higher layers may improve quality at increased latency.",
            )

            look_ahead = QSpinBox()
            look_ahead.setRange(0, 2)
            look_ahead.setValue(1)
            self.model_controls["look_ahead_frames"] = look_ahead
            self._add_model_control(
                "Look-ahead frames",
                look_ahead,
                "Number of future frames used by the streaming decoder. More look-ahead increases latency.",
            )

            warning = QLabel(
                "Research and development use only. Check the NVIDIA model license before commercial deployment."
            )
            warning.setWordWrap(True)
            warning.setStyleSheet(f"color:{C['warning']};font-size:10px;")
            warning.setToolTip(
                "NVIDIA Real-time RE-USE is distributed under NVIDIA's non-commercial research license."
            )
            self.model_options_layout.addWidget(warning)

        elif kind == "nemotron":
            info = QLabel(
                "Uses the shared Audio Enhancement chunking settings above. "
                "For long recordings, Smart or Fixed chunking is recommended to keep GPU memory usage controlled."
            )
            info.setWordWrap(True)
            info.setStyleSheet(f"color:{C['text3']};font-size:10px;")
            info.setToolTip(
                "The model processes each shared chunk in one inference pass. "
                "The model-specific 8-second windows and hop controls have been removed. "
                "Very long inputs processed with None may require substantial GPU memory."
            )
            self.model_options_layout.addWidget(info)

            warning = QLabel(
                "Windows execution uses the included pure-PyTorch Mamba compatibility shim. "
                "The upstream model card currently lists Linux as the supported operating system."
            )
            warning.setWordWrap(True)
            warning.setStyleSheet(f"color:{C['warning']};font-size:10px;")
            warning.setToolTip(
                "Native Windows inference is provided as a compatibility path and is not listed as an officially supported platform by NVIDIA."
            )
            self.model_options_layout.addWidget(warning)

        elif kind == "sidon":
            quantization = QComboBox()
            quantization.addItem("Choose model precision...", "")
            quantization.addItem("Q8_0 — highest-fidelity quantization (320 MiB)", "q8_0")
            quantization.addItem("Q6_K — balanced quality and size (281 MiB)", "q6_k")
            quantization.addItem("Q4_K — smallest download (240 MiB)", "q4_k")
            quantization.addItem("F16 — reference precision (470 MiB)", "f16")
            quantization.setCurrentIndex(0)
            self.model_controls["quantization"] = quantization
            self._add_model_control(
                "Model precision",
                quantization,
                "Choose which GGUF file to use. Only the selected variant is downloaded the first time you process audio with Sidon. Downloaded variants are kept for future use. Q8_0 is the high-fidelity quantization; F16 is the reference file.",
            )

            info = QLabel(
                "Multilingual speech restoration. Reduces noise and reverberation and restores bandwidth. "
                "Input: 16 kHz mono. Output: 48 kHz mono. CrispASR automatically selects NVIDIA CUDA or CPU. "
                "The selected model file is downloaded on first use, not during environment installation."
            )
            info.setWordWrap(True)
            info.setToolTip(
                "Sidon runs through CrispASR without PyTorch. You can keep multiple quantizations and switch between them. "
                "Each selected file is downloaded once and cached in the model directory."
            )
            self.model_options_layout.addWidget(info)

        elif kind == "mossformer2_sr":
            info = QLabel(
                "Speech super-resolution from 16 kHz to 48 kHz. Reconstructs high-frequency detail; "
                "it does not remove noise or reverberation. GPU acceleration is selected automatically by ONNX Runtime."
            )
            info.setWordWrap(True)
            info.setStyleSheet(f"color:{C['warning']};font-size:10px;")
            info.setToolTip(
                "This ONNX export uses fixed 8-second inference windows with internal overlap. "
                "A GPU is strongly recommended; CPU fallback is available but can be much slower and memory intensive."
            )
            self.model_options_layout.addWidget(info)

        elif kind == "lavasr":
            info = QLabel(
                "DPDFNet removes noise first. Narrowband input (below 22.05 kHz) is then extended "
                "to 48 kHz with LAVASR. Wideband TTS is denoised at 48 kHz without bandwidth "
                "extension, because LAVASR can add high-frequency noise to already-wideband speech."
            )
            info.setWordWrap(True)
            info.setStyleSheet(f"color:{C['warning']};font-size:10px;")
            info.setToolTip(
                "AudioSRONNX recommends DPDFNet denoising before bandwidth extension. "
                "Its LAVASR engine can add audible high-frequency noise to already-wideband TTS, so "
                "this application automatically bypasses LAVASR for input sample rates of 22.05 kHz "
                "or higher and applies full-band DPDFNet denoising instead."
            )
            self.model_options_layout.addWidget(info)

        self.model_options_layout.addStretch(1)

    def _chunk_settings(self) -> Dict:
        return {
            "mode": self.chunk_mode.currentData(),
            "target_seconds": self.chunk_length.value(),
        }

    def _model_settings(self) -> Dict:
        values = {}
        for key, widget in self.model_controls.items():
            if isinstance(widget, QComboBox):
                values[key] = widget.currentData()
            elif isinstance(widget, QCheckBox):
                values[key] = widget.isChecked()
            else:
                values[key] = widget.value()
        return values

    def _get_active_tab(self):
        return self.main._tabs.currentIndex()

    def _start(self):
        if self.worker is not None and self.worker.isRunning():
            return
        tab_index = self._get_active_tab()
        tab = self.main.srt_tab if tab_index == 0 else self.main.ebook_tab if tab_index == 1 else None
        if tab is None:
            QMessageBox.information(self.main, "Audio Enhancement", "Select Video Fragments or Ebook Fragments first.")
            return
        if tab_index == 0:
            fragments = list(tab._fragments)
            checked = {f.get("index") for f in tab._get_checked_fragments()}
        else:
            fragments = list(tab._ebook_fragments)
            checked = {f.get("index") for f in tab._get_checked_ebook_fragments()}
        eligible = [f for f in fragments if f.get("status") == "done" and f.get("output_path")]
        if not eligible:
            QMessageBox.information(self.main, "Audio Enhancement", "There are no successfully generated audio fragments in the active list.")
            return
        successful = [f for f in eligible if not f.get("audio_enhanced")]
        if not successful:
            QMessageBox.information(self.main, "Audio Enhancement", "All successfully generated fragments have already been enhanced.")
            return
        prompt = QMessageBox(self.main)
        prompt.setWindowTitle("Choose fragments")
        prompt.setText("Which successfully generated fragments should be enhanced?")
        prompt.setInformativeText("Only fragments with completed TTS audio that have not been enhanced yet are eligible.")
        all_button = prompt.addButton("All successful fragments", QMessageBox.ButtonRole.AcceptRole)
        selected_button = prompt.addButton("Checked fragments only", QMessageBox.ButtonRole.AcceptRole)
        prompt.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        prompt.exec()
        clicked = prompt.clickedButton()
        if clicked is all_button:
            chosen = successful
        elif clicked is selected_button:
            chosen = [f for f in successful if f.get("index") in checked]
        else:
            return
        if not chosen:
            QMessageBox.information(self.main, "Audio Enhancement", "No checked fragments that still need enhancement were found.")
            return
        model_id = self.model_combo.currentData()
        spec = MODEL_REGISTRY[model_id]
        model_settings = self._model_settings()
        if spec["type"] == "sidon" and model_settings.get("quantization") not in ("q8_0", "q6_k", "q4_k", "f16"):
            QMessageBox.information(
                self.main, "Choose Sidon model precision",
                "Select a GGUF precision before starting Audio Enhancement. "
                "The selected variant will be downloaded on first use."
            )
            return
        python_path = _python_for(spec)
        if not _model_environment_ready(spec):
            QMessageBox.warning(
                self.main, "Model environment missing",
                f"The environment for {spec['label']} is not installed.\n\nRun install\\install_audio_enhancement.bat and select this model.",
            )
            return
        if not self._model_assets_ready(spec):
            QMessageBox.warning(
                self.main, "Model files missing",
                f"The model files for {spec['label']} are missing or incomplete.\n\nRun install\\install_audio_enhancement.bat and install this model.",
            )
            return
        main = self.main
        synthesis_active = bool(getattr(main, "_is_running", False)) or any(
            getattr(t, "_is_running", False) for t in (main.srt_tab, main.ebook_tab)
        )
        if not synthesis_active and main._is_backend_loaded(main._backend):
            box = QMessageBox(main)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Unload TTS model")
            box.setText(f"The TTS model {main._backend.display_name} is still loaded in memory.")
            box.setInformativeText(
                "Unload it before running Audio Enhancement to free GPU memory?\n"
                "You will need to reload it before generating speech again."
            )
            unload_button = box.addButton("Unload and continue", QMessageBox.ButtonRole.AcceptRole)
            keep_button = box.addButton("Keep loaded and continue", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            answer = box.clickedButton()
            if answer is unload_button:
                self.start_button.setEnabled(False)
                self.model_combo.setEnabled(False)
                self.status_label.setText("Unloading TTS model...")
                main._unload_model_async(
                    lambda error: self._after_tts_unload(tab, chosen, model_id, model_settings, error)
                )
                return
            if answer is not keep_button:
                return
        self._launch(tab, chosen, model_id, model_settings)

    def _after_tts_unload(self, tab, chosen, model_id, model_settings, error):
        self.start_button.setEnabled(True)
        self.model_combo.setEnabled(True)
        if error:
            self.status_label.setText(f"TTS model unload failed: {error}")
            return
        self._launch(tab, chosen, model_id, model_settings)

    def _launch(self, tab, chosen, model_id, model_settings):
        if self.worker is not None and self.worker.isRunning():
            return
        self._active_fragments = {int(f["index"]): f for f in chosen}
        self._active_tab = tab
        self._eta_start_time = None
        self._eta_start_done = 0
        self._eta_last_time = None
        self._eta_last_done = 0
        before = tab._undo_begin()
        self.worker = AudioEnhancementWorker(
            chosen, model_id, self._chunk_settings(), model_settings, self.main
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.fragment_done.connect(self._on_fragment_done)
        self.worker.completed.connect(self._on_completed)
        self.worker.finished.connect(self._on_worker_thread_finished)
        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.model_combo.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(100)
        self.status_label.setText(f"Preparing {len(chosen)} fragment(s)...")
        self.worker.start()
        tab._undo_commit("audio enhancement", before)

    def _on_progress(self, current: int, total: int, message: str):
        if total > 0:
            self.progress_bar.setValue(int(100 * min(current, total) / total))
        text = message
        if total > 0 and current >= 1:
            now = time.monotonic()
            if self._eta_start_time is None:
                self._eta_start_time = now
                self._eta_start_done = current
                self._eta_last_time = now
                self._eta_last_done = current
            elif current > self._eta_last_done:
                self._eta_last_time = now
                self._eta_last_done = current
            finished = self._eta_last_done - self._eta_start_done
            remaining = total - self._eta_last_done
            if finished >= 1 and remaining > 0:
                eta_seconds = int((self._eta_last_time - self._eta_start_time) / finished * remaining)
                hours, rest = divmod(eta_seconds, 3600)
                minutes, seconds = divmod(rest, 60)
                text = f"{message}  ~{hours:02d}:{minutes:02d}:{seconds:02d} left"
        self.status_label.setText(text)

    def _save_active_session(self, include_manual: bool = False):
        tab = self._active_tab
        if tab is self.main.srt_tab:
            auto_path_getter = getattr(tab, "_auto_session_path", None)
            auto_writer = getattr(tab, "_write_session_to", None)
            manual_path_getter = getattr(tab, "_user_session_path", None)
            manual_writer = getattr(tab, "_write_manual_session_to", None)
            label = "Video Fragments"
        elif tab is self.main.ebook_tab:
            auto_path_getter = getattr(tab, "_auto_ebook_session_path", None)
            auto_writer = getattr(tab, "_write_ebook_session_to", None)
            manual_path_getter = getattr(tab, "_user_ebook_session_path", None)
            manual_writer = getattr(tab, "_write_manual_ebook_session_to", None)
            label = "Ebook Fragments"
        else:
            return

        def norm_path(value):
            if not value:
                return None
            return os.path.normcase(os.path.abspath(str(value)))

        try:
            auto_path = auto_path_getter() if callable(auto_path_getter) else None
            if auto_path and callable(auto_writer):
                auto_writer(str(auto_path))

            if not include_manual or not callable(manual_writer):
                return

            candidates = []
            active_path = getattr(tab, "_active_session_path", None)
            if active_path:
                candidates.append(str(active_path))
            user_path = manual_path_getter() if callable(manual_path_getter) else None
            if user_path and os.path.isfile(str(user_path)):
                candidates.append(str(user_path))

            auto_key = norm_path(auto_path)
            seen = set()
            for candidate in candidates:
                key = norm_path(candidate)
                if not key or key in seen or key == auto_key:
                    continue
                seen.add(key)
                if os.path.isfile(candidate):
                    if manual_writer(candidate):
                        logger.info("Updated saved %s session after Audio Enhancement: %s", label, candidate)
        except Exception:
            logger.exception("Could not save %s session after Audio Enhancement", label)

    def _on_fragment_done(self, result: Dict):
        index = result.get("index")
        frag = self._active_fragments.get(index)
        if frag is None:
            return
        if result.get("ok"):
            if not frag.get("audio_enhancement_original_path"):
                frag["audio_enhancement_original_path"] = frag.get("output_path")
            frag["audio_enhancement_previous_path"] = frag.get("output_path")
            frag["output_path"] = result["output_path"]
            frag["audio_enhanced"] = True
            frag["audio_enhancement_model"] = result.get("model_id", self.model_combo.currentData())
            frag["audio_enhancement_error"] = None
            frag["_checked"] = False
            if self._active_tab is self.main.srt_tab:
                tree = self.main.srt_tab._tree
                item = self.main.srt_tab._frag_items.get(index)
            elif self._active_tab is self.main.ebook_tab:
                tree = self.main.ebook_tab._ebook_tree
                item = self.main.ebook_tab._ebook_frag_items.get(index)
            else:
                tree = None
                item = None
            if tree is not None and item is not None:
                was_blocked = tree.blockSignals(True)
                try:
                    item.setCheckState(COL_STATUS, Qt.CheckState.Unchecked)
                finally:
                    tree.blockSignals(was_blocked)
        else:
            frag["audio_enhancement_error"] = result.get("error", "Enhancement failed")
        if self._active_tab is self.main.srt_tab:
            self.main.srt_tab._update_tree_item(index)
        elif self._active_tab is self.main.ebook_tab:
            self.main.ebook_tab._update_ebook_tree_item(index)
        self._save_active_session()

    def _on_completed(self, success: bool, message: str):
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.model_combo.setEnabled(True)
        self.progress_bar.setValue(100 if success else 0)
        self.status_label.setText(message)
        color = C["success"] if success else C["warning"]
        self.status_label.setStyleSheet(f"color:{color};font-size:10px;")
        self.main._set_status(message, color)
        self._save_active_session(include_manual=True)

    def _on_worker_thread_finished(self):
        self.worker = None
        self._active_fragments = {}
        self._active_tab = None

    def _cancel(self):
        if self.worker is not None and self.worker.isRunning():
            self.cancel_button.setEnabled(False)
            self.status_label.setText("Stopping current enhancement process...")
            self.worker.cancel()
