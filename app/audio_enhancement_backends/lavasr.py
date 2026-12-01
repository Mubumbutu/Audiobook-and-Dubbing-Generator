import json
import sys
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf


WIDEBAND_TTS_RATE = 22050
OUTPUT_RATE = 48000


def _execution_providers():
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        available = set(ort.get_available_providers())
    except Exception as exc:
        print(f"[warning] ONNX Runtime GPU initialization failed ({exc}); using CPU.", flush=True)
        return ["CPUExecutionProvider"], False

    if "CUDAExecutionProvider" in available:
        print("[status] NVIDIA CUDA provider detected. CUDA is prioritized; CPU remains available as fallback.", flush=True)
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], True

    print("[status] NVIDIA CUDA provider is unavailable. Using CPU.", flush=True)
    return ["CPUExecutionProvider"], False


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if int(source_rate) == int(target_rate):
        return audio
    from math import gcd
    from scipy.signal import resample_poly

    divisor = gcd(int(source_rate), int(target_rate))
    result = resample_poly(
        audio,
        int(target_rate) // divisor,
        int(source_rate) // divisor,
    )
    return np.asarray(result, dtype=np.float32)


def _denoiser_config(sample_rate: int) -> tuple[int, str, bool]:
    if int(sample_rate) >= WIDEBAND_TTS_RATE:
        return OUTPUT_RATE, "dpdfnet8_48khz", False
    if int(sample_rate) <= 8000:
        return 8000, "dpdfnet8_8khz", True
    return 16000, "dpdfnet8", True


def _load_denoiser(load_denoise, model_name: str, cache_dir: Path, providers: list[str]):
    cache = cache_dir / "dpdfnet" / model_name
    cache.mkdir(parents=True, exist_ok=True)
    return load_denoise(
        "dpdfnet",
        model=model_name,
        providers=providers,
        cache_dir=str(cache),
    )


def _load_sr(load_sr, cache_dir: Path, providers: list[str]):
    cache_dir.mkdir(parents=True, exist_ok=True)
    return load_sr(
        "lavasr",
        providers=providers,
        cache_dir=str(cache_dir),
        denoise=False,
        cutoff_hz=None,
    )


def _validated_audio(audio: np.ndarray, label: str) -> np.ndarray:
    result = np.asarray(audio, dtype=np.float32).reshape(-1)
    if result.size == 0 or not np.isfinite(result).all():
        raise RuntimeError(f"{label} returned empty or non-finite audio.")
    return np.clip(result, -1.0, 1.0)


def _run_pipeline(
    audio: np.ndarray,
    sample_rate: int,
    load_denoise,
    load_sr,
    cache_dir: Path,
    providers: list[str],
    denoisers: dict,
    sr_holder: dict,
) -> tuple[np.ndarray, str]:
    denoise_rate, denoise_model, needs_upscale = _denoiser_config(sample_rate)
    denoiser = denoisers.get(denoise_model)
    if denoiser is None:
        print(f"[status] Loading DPDFNet ({denoise_model})...", flush=True)
        denoiser = _load_denoiser(load_denoise, denoise_model, cache_dir, providers)
        denoisers[denoise_model] = denoiser

    prepared = _resample(audio, sample_rate, denoise_rate)
    cleaned, cleaned_rate = denoiser.denoise(prepared, denoise_rate)
    cleaned = _validated_audio(cleaned, "DPDFNet")
    if int(cleaned_rate) != denoise_rate:
        raise RuntimeError(
            f"DPDFNet returned {cleaned_rate} Hz; expected {denoise_rate} Hz for {denoise_model}."
        )

    if not needs_upscale:
        output = _resample(cleaned, cleaned_rate, OUTPUT_RATE)
        return _validated_audio(output, "DPDFNet resampling"), "DPDFNet full-band denoising (LAVASR bypassed)"

    sr_engine = sr_holder.get("engine")
    if sr_engine is None:
        print("[status] Loading LAVASR bandwidth-extension model...", flush=True)
        sr_engine = _load_sr(load_sr, cache_dir, providers)
        sr_holder["engine"] = sr_engine

    # The required order is denoising first, then bandwidth extension.
    output, output_rate = sr_engine.upscale(cleaned, cleaned_rate)
    output = _validated_audio(output, "LAVASR")
    if int(output_rate) != OUTPUT_RATE:
        raise RuntimeError(f"LAVASR returned {output_rate} Hz; expected {OUTPUT_RATE} Hz.")
    return output, "DPDFNet denoising -> LAVASR 48 kHz bandwidth extension"


def main(manifest_path: str) -> int:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    cache_dir = Path(manifest["model_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        from audiosronnx import load_denoise, load_sr
    except Exception as exc:
        raise RuntimeError(
            "The installed AudioSRONNX package does not expose load_denoise/load_sr. "
            "Run install\\lavasr.bat to update the LAVASR environment."
        ) from exc

    providers, cuda_requested = _execution_providers()
    denoisers = {}
    sr_holder = {"engine": None}
    tasks = manifest.get("tasks", [])

    for number, task in enumerate(tasks, start=1):
        source = Path(task["input_path"])
        target = Path(task["output_path"])
        if not source.is_file():
            raise FileNotFoundError(f"Input audio not found: {source}")

        audio, sample_rate = sf.read(str(source), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            if audio.shape[1] > 1:
                audio = audio.mean(axis=1, dtype=np.float32)
            else:
                audio = audio[:, 0]
        audio = _validated_audio(audio, source.name)
        sample_rate = int(sample_rate)
        if sample_rate < 8000 or sample_rate > 48000:
            raise RuntimeError(f"LAVASR input must be 8–48 kHz; received {sample_rate} Hz.")

        wideband = sample_rate >= WIDEBAND_TTS_RATE
        if wideband:
            print(
                f"[status] Wideband input ({sample_rate} Hz): DPDFNet full-band denoising; LAVASR is bypassed.",
                flush=True,
            )
        else:
            print(
                f"[status] Narrowband input ({sample_rate} Hz): DPDFNet denoising before LAVASR upscaling.",
                flush=True,
            )

        try:
            output, method = _run_pipeline(
                audio, sample_rate, load_denoise, load_sr, cache_dir,
                providers, denoisers, sr_holder,
            )
        except Exception as exc:
            if not cuda_requested:
                raise
            print(
                f"[warning] CUDA inference failed ({exc}); switching this task to CPU and retrying.",
                flush=True,
            )
            providers = ["CPUExecutionProvider"]
            cuda_requested = False
            denoisers.clear()
            sr_holder["engine"] = None
            output, method = _run_pipeline(
                audio, sample_rate, load_denoise, load_sr, cache_dir,
                providers, denoisers, sr_holder,
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(target), output, OUTPUT_RATE, subtype="PCM_24")
        print(f"[progress] Processed task {number}/{len(tasks)} with {method}.", flush=True)

    return 0


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise SystemExit("Usage: lavasr.py manifest.json")
        raise SystemExit(main(sys.argv[1]))
    except Exception as exc:
        print(f"[error] {exc}", flush=True)
        traceback.print_exc()
        raise SystemExit(1)
