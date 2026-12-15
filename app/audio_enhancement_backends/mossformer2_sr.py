import gc
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt


INPUT_RATE = 16000
MODEL_RATE = 48000
WINDOW_SECONDS = 8.0
WINDOW_SAMPLES = 384000
HOP_SIZE = 256
MEL_BINS = 80
FFT_SIZE = 1024
OVERLAP_SECONDS = 1.5


def _get_mel_basis():
    import librosa

    return librosa.filters.mel(
        sr=MODEL_RATE,
        n_fft=FFT_SIZE,
        n_mels=MEL_BINS,
        fmin=0,
        fmax=8000,
        htk=False,
        norm="slaney",
        dtype=np.float32,
    )


def _make_mel(audio_48k: np.ndarray, mel_basis: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio_48k, dtype=np.float32).reshape(-1)
    if len(audio) != WINDOW_SAMPLES:
        raise ValueError(f"MossFormer2 expects an 8-second window ({WINDOW_SAMPLES} samples at 48 kHz).")

    padded = np.pad(audio, (384, 384), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP_SIZE]
    if frames.shape[0] != 1500:
        raise RuntimeError(f"MossFormer2 mel frontend created {frames.shape[0]} frames; expected 1500.")

    window = np.hanning(FFT_SIZE + 1)[:-1].astype(np.float32)
    spectrum = np.fft.rfft(frames * window[None, :], n=FFT_SIZE, axis=1)
    magnitude = np.sqrt(
        spectrum.real.astype(np.float32) ** 2
        + spectrum.imag.astype(np.float32) ** 2
        + np.float32(1e-9)
    )
    mel = mel_basis @ magnitude.T
    mel = np.log(np.maximum(mel, np.float32(1e-5)))
    return np.asarray(mel[None, :, :], dtype=np.float32)


def _resample_to_48k(audio: np.ndarray) -> np.ndarray:
    return np.asarray(resample_poly(np.asarray(audio, dtype=np.float32), 3, 1), dtype=np.float32)


def _window_starts(length: int) -> list[int]:
    window = WINDOW_SAMPLES
    step = int(round((WINDOW_SECONDS - OVERLAP_SECONDS) * MODEL_RATE))
    if length <= window:
        return [0]
    return list(range(0, length, step))


def _new_session(model_path: Path, use_cuda: bool):
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(directory="")
        except TypeError:
            try:
                ort.preload_dlls()
            except Exception as exc:
                print(f"[warning] CUDA runtime DLL preload was not available: {exc}", flush=True)
        except Exception as exc:
            print(f"[warning] CUDA runtime DLL preload was not available: {exc}", flush=True)

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    available = set(ort.get_available_providers())
    if use_cuda and "CUDAExecutionProvider" in available:
        try:
            session = ort.InferenceSession(
                str(model_path),
                sess_options=options,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            if "CUDAExecutionProvider" in session.get_providers():
                return session, "CUDA"
        except Exception as exc:
            print(f"[warning] CUDA session initialization failed; using CPU: {exc}", flush=True)

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return session, "CPU"


def _run_model(session, mel: np.ndarray) -> np.ndarray:
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    result = session.run([output_name], {input_name: mel})[0]
    result = np.asarray(result, dtype=np.float32).reshape(-1)
    if len(result) != WINDOW_SAMPLES or not np.isfinite(result).all():
        raise RuntimeError("MossFormer2 returned an invalid waveform tensor.")
    return result


def _predict_windows(audio_48k: np.ndarray, runner, mel_basis: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio_48k, dtype=np.float32).reshape(-1)
    starts = _window_starts(len(audio))
    output = np.zeros(len(audio), dtype=np.float64)
    weights = np.zeros(len(audio), dtype=np.float64)
    ranges = []
    for start in starts:
        end = min(len(audio), start + WINDOW_SAMPLES)
        ranges.append((start, end))

    for number, (start, end) in enumerate(ranges):
        segment = audio[start:end]
        if len(segment) < WINDOW_SAMPLES:
            if len(segment) > 1:
                segment = np.pad(segment, (0, WINDOW_SAMPLES - len(segment)), mode="reflect")
            else:
                segment = np.pad(segment, (0, WINDOW_SAMPLES - len(segment)))
        mel = _make_mel(segment, mel_basis)
        restored = runner.run(mel)[:end - start]

        left_overlap = max(0, ranges[number - 1][1] - start) if number else 0
        right_overlap = max(0, end - ranges[number + 1][0]) if number + 1 < len(ranges) else 0
        fade = np.ones(end - start, dtype=np.float32)
        left = min(len(fade), left_overlap)
        right = min(len(fade), right_overlap)
        if left:
            fade[:left] = np.linspace(0.0, 1.0, left, endpoint=False, dtype=np.float32)
        if right:
            fade[-right:] = np.minimum(
                fade[-right:],
                np.linspace(1.0, 0.0, right, endpoint=False, dtype=np.float32),
            )
        output[start:end] += restored * fade
        weights[start:end] += fade

    valid = weights > 1e-8
    output[valid] /= weights[valid]
    return output.astype(np.float32)


def _band_substitute(original_48k: np.ndarray, generated_48k: np.ndarray) -> np.ndarray:
    if len(original_48k) != len(generated_48k):
        raise ValueError("Source and generated audio lengths do not match.")
    sos = butter(8, 8000, btype="lowpass", fs=MODEL_RATE, output="sos")
    try:
        original_low = sosfiltfilt(sos, original_48k).astype(np.float32)
        generated_low = sosfiltfilt(sos, generated_48k).astype(np.float32)
    except ValueError:
        original_low = sosfilt(sos, original_48k).astype(np.float32)
        generated_low = sosfilt(sos, generated_48k).astype(np.float32)
    generated_high = generated_48k - generated_low
    return np.asarray(original_low + generated_high, dtype=np.float32)


class ModelRunner:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.session, self.provider = _new_session(model_path, use_cuda=True)
        print(f"[status] MossFormer2 ONNX loaded with {self.provider}ExecutionProvider.", flush=True)

    def run(self, mel: np.ndarray) -> np.ndarray:
        try:
            return _run_model(self.session, mel)
        except Exception as exc:
            if self.provider != "CUDA":
                raise
            print(f"[warning] CUDA inference failed; retrying with CPU: {exc}", flush=True)
            self.session = None
            gc.collect()
            self.session, self.provider = _new_session(self.model_path, use_cuda=False)
            print("[status] MossFormer2 switched to CPUExecutionProvider.", flush=True)
            return _run_model(self.session, mel)


def _process_audio(audio_16k: np.ndarray, runner: ModelRunner, mel_basis: np.ndarray) -> np.ndarray:
    audio_16k = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if len(audio_16k) == 0:
        raise ValueError("Input audio is empty.")
    source_48k = _resample_to_48k(audio_16k)
    generated_48k = _predict_windows(source_48k, runner, mel_basis)
    return _band_substitute(source_48k, generated_48k)


def main(manifest_path: str) -> int:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    model_path = Path(manifest["model_dir"]) / "mossformer2_sr_48k.onnx"
    if not model_path.is_file():
        raise FileNotFoundError(f"MossFormer2 ONNX weights not found: {model_path}")

    print("[status] Loading MossFormer2 SR 48K ONNX...", flush=True)
    runner = ModelRunner(model_path)
    mel_basis = _get_mel_basis()
    tasks = manifest.get("tasks", [])

    for number, task in enumerate(tasks, start=1):
        source = Path(task["input_path"])
        target = Path(task["output_path"])
        if not source.is_file():
            raise FileNotFoundError(f"Input audio not found: {source}")
        audio, sample_rate = sf.read(str(source), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1, dtype=np.float32)
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(audio) == 0:
            raise RuntimeError(f"Input audio is empty: {source.name}")
        if int(sample_rate) != INPUT_RATE:
            raise RuntimeError(f"MossFormer2 backend expects {INPUT_RATE} Hz input, received {sample_rate} Hz.")
        restored = _process_audio(audio, runner, mel_basis)
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(target), restored, MODEL_RATE, subtype="PCM_24")
        print(f"[progress] Enhanced MossFormer2 task {number}/{len(tasks)}.", flush=True)

    return 0


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise SystemExit("Usage: mossformer2_sr.py manifest.json")
        raise SystemExit(main(sys.argv[1]))
    except Exception as exc:
        print(f"[error] {exc}", flush=True)
        traceback.print_exc()
        raise SystemExit(1)
