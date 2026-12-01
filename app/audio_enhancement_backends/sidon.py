import json
import math
import subprocess
import sys
import tempfile
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


INPUT_RATE = 16000
OUTPUT_RATE = 48000
MAX_WINDOW_SECONDS = 55.0
WINDOW_OVERLAP_SECONDS = 1.5

SIDON_REPO = "cstr/Sidon-GGUF"
SIDON_VARIANTS = {
    "q8_0": {"filename": "sidon-v0.1-q8_0.gguf", "minimum_size": 300_000_000, "display": "Q8_0"},
    "q6_k": {"filename": "sidon-v0.1-q6_k.gguf", "minimum_size": 260_000_000, "display": "Q6_K"},
    "q4_k": {"filename": "sidon-v0.1-q4_k.gguf", "minimum_size": 220_000_000, "display": "Q4_K"},
    "f16": {"filename": "sidon-v0.1-f16.gguf", "minimum_size": 440_000_000, "display": "F16"},
}

def _download_model(model_dir: Path, quantization: str) -> Path:
    variant = SIDON_VARIANTS.get(str(quantization or "").lower())
    if variant is None:
        raise ValueError("Select a valid Sidon model precision in the Audio Enhancement panel.")

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / variant["filename"]
    minimum_size = int(variant["minimum_size"])
    if model_path.is_file() and model_path.stat().st_size >= minimum_size:
        print(f"[status] Using cached Sidon {variant['display']} model.", flush=True)
        return model_path
    if model_path.exists():
        model_path.unlink()

    partial_path = model_path.with_name(model_path.name + ".part")
    if partial_path.exists():
        partial_path.unlink()

    url = (
        f"https://huggingface.co/{SIDON_REPO}/resolve/main/"
        f"{variant['filename']}?download=true"
    )
    print(
        f"[status] Downloading Sidon {variant['display']} model from Hugging Face "
        "(only the selected variant is downloaded)...",
        flush=True,
    )
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AudioEnhancement/1.0", "Accept": "application/octet-stream"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            raw_length = response.headers.get("Content-Length")
            total = int(raw_length) if raw_length and raw_length.isdigit() else 0
            downloaded = 0
            last_reported = -1
            with partial_path.open("wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    downloaded += len(block)
                    if total:
                        percent = int(downloaded * 100 / total)
                        if percent >= last_reported + 5 or downloaded == total:
                            last_reported = percent
                            print(
                                f"[status] Sidon {variant['display']} download: {percent}% "
                                f"({downloaded / 1048576:.1f}/{total / 1048576:.1f} MiB).",
                                flush=True,
                            )
                    elif downloaded // (25 * 1024 * 1024) > last_reported:
                        last_reported = downloaded // (25 * 1024 * 1024)
                        print(
                            f"[status] Sidon {variant['display']} downloaded "
                            f"{downloaded / 1048576:.1f} MiB...",
                            flush=True,
                        )
            actual_size = partial_path.stat().st_size
            if total and actual_size != total:
                raise RuntimeError(
                    f"Incomplete Sidon download: received {actual_size} of {total} bytes."
                )
            if actual_size < minimum_size:
                raise RuntimeError(
                    f"Downloaded Sidon {variant['display']} file is too small "
                    f"({actual_size} bytes); the download may be incomplete."
                )
        partial_path.replace(model_path)
        print(f"[status] Sidon {variant['display']} model is ready.", flush=True)
        return model_path
    except Exception:
        try:
            partial_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if int(source_rate) == int(target_rate):
        return np.asarray(audio, dtype=np.float32)
    divisor = math.gcd(int(source_rate), int(target_rate))
    result = resample_poly(
        np.asarray(audio, dtype=np.float32),
        int(target_rate) // divisor,
        int(source_rate) // divisor,
    )
    return np.asarray(result, dtype=np.float32)


def _fit_length(audio: np.ndarray, length: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) > length:
        return audio[:length]
    if len(audio) < length:
        return np.pad(audio, (0, length - len(audio)))
    return audio


def _find_crispasr(runtime_dir: Path) -> Path:
    if not runtime_dir.is_dir():
        raise FileNotFoundError(f"CrispASR runtime directory is missing: {runtime_dir}")
    candidates = list(runtime_dir.rglob("crispasr.exe"))
    if not candidates:
        raise FileNotFoundError(f"crispasr.exe was not found inside: {runtime_dir}")
    return candidates[0]


def _segment_starts(length: int) -> list[int]:
    window = int(round(MAX_WINDOW_SECONDS * INPUT_RATE))
    step = int(round((MAX_WINDOW_SECONDS - WINDOW_OVERLAP_SECONDS) * INPUT_RATE))
    if length <= window:
        return [0]
    return list(range(0, length, step))


def _run_crispasr(executable: Path, model_path: Path, source: Path, target: Path) -> None:
    command = [
        str(executable),
        "--s2s",
        "-m", str(model_path),
        "-f", str(source),
        "--s2s-output", str(target),
    ]
    completed = subprocess.run(
        command,
        cwd=str(executable.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stdout or "").strip()[-4000:]
        raise RuntimeError(
            f"CrispASR failed with exit code {completed.returncode}. {detail}"
        )
    if not target.is_file() or target.stat().st_size <= 44:
        detail = (completed.stdout or "").strip()[-2000:]
        raise RuntimeError(f"CrispASR did not create an output WAV. {detail}")


def _restore_task(
    executable: Path,
    model_path: Path,
    input_path: Path,
    output_path: Path,
) -> None:
    audio, sr = sf.read(str(input_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise RuntimeError(f"Input audio is empty: {input_path.name}")
    if int(sr) != INPUT_RATE:
        raise RuntimeError(f"Sidon backend expects {INPUT_RATE} Hz input, received {sr} Hz.")

    starts = _segment_starts(len(audio))
    max_samples = int(round(MAX_WINDOW_SECONDS * INPUT_RATE))
    total_output_frames = int(round(len(audio) * OUTPUT_RATE / INPUT_RATE))
    accumulated = np.zeros(total_output_frames, dtype=np.float64)
    weights = np.zeros(total_output_frames, dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="sidon_task_") as temporary:
        temporary_dir = Path(temporary)
        segment_ranges = []
        for start in starts:
            end = min(len(audio), start + max_samples)
            segment_ranges.append((start, end))

        for number, (start, end) in enumerate(segment_ranges):
            segment = audio[start:end]
            source_segment = temporary_dir / f"sidon_input_{number:03d}.wav"
            output_segment = temporary_dir / f"sidon_output_{number:03d}.wav"
            sf.write(str(source_segment), segment, INPUT_RATE, subtype="PCM_16")
            _run_crispasr(executable, model_path, source_segment, output_segment)

            restored, restored_rate = sf.read(
                str(output_segment), dtype="float32", always_2d=False
            )
            if restored.ndim == 2:
                restored = restored.mean(axis=1, dtype=np.float32)
            restored = np.asarray(restored, dtype=np.float32).reshape(-1)
            if int(restored_rate) != OUTPUT_RATE:
                restored = _resample(restored, int(restored_rate), OUTPUT_RATE)
            expected = int(round((end - start) * OUTPUT_RATE / INPUT_RATE))
            restored = _fit_length(restored, expected)

            left_overlap = 0
            right_overlap = 0
            if number > 0:
                left_overlap = max(0, segment_ranges[number - 1][1] - start)
            if number + 1 < len(segment_ranges):
                right_overlap = max(0, end - segment_ranges[number + 1][0])

            fade = np.ones(expected, dtype=np.float32)
            left_frames = min(expected, int(round(left_overlap * OUTPUT_RATE / INPUT_RATE)))
            right_frames = min(expected, int(round(right_overlap * OUTPUT_RATE / INPUT_RATE)))
            if left_frames:
                fade[:left_frames] = np.linspace(0.0, 1.0, left_frames, endpoint=False)
            if right_frames:
                fade[-right_frames:] = np.minimum(
                    fade[-right_frames:],
                    np.linspace(1.0, 0.0, right_frames, endpoint=False),
                )

            output_start = int(round(start * OUTPUT_RATE / INPUT_RATE))
            output_end = min(total_output_frames, output_start + expected)
            valid = output_end - output_start
            accumulated[output_start:output_end] += restored[:valid] * fade[:valid]
            weights[output_start:output_end] += fade[:valid]

    result = np.zeros(total_output_frames, dtype=np.float32)
    valid = weights > 1e-8
    result[valid] = (accumulated[valid] / weights[valid]).astype(np.float32)
    sf.write(str(output_path), result, OUTPUT_RATE, subtype="PCM_24")


def main(manifest_path: str) -> int:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    model_dir = Path(manifest["model_dir"])
    runtime_dir = Path(manifest["runtime_dir"])
    options = manifest.get("options") or {}
    quantization = options.get("quantization")
    model_path = _download_model(model_dir, quantization)
    executable = _find_crispasr(runtime_dir)

    print("[status] Loading Sidon GGUF through CrispASR (automatic GPU selection)...", flush=True)
    print("[status] CrispASR prioritizes CUDA when available and otherwise uses CPU.", flush=True)
    tasks = manifest.get("tasks", [])
    for number, task in enumerate(tasks, start=1):
        source = Path(task["input_path"])
        target = Path(task["output_path"])
        if not source.is_file():
            raise FileNotFoundError(f"Input audio not found: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        _restore_task(
            executable, model_path, source, target,
        )
        print(f"[progress] Restored Sidon task {number}/{len(tasks)}.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise SystemExit("Usage: sidon.py manifest.json")
        raise SystemExit(main(sys.argv[1]))
    except Exception as exc:
        print(f"[error] {exc}", flush=True)
        traceback.print_exc()
        raise SystemExit(1)
