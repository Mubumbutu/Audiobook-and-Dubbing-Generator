from __future__ import annotations

from tts_backends import (
    TTSBackend, SynthesisRequest, SynthesisResult, InferenceError, register_backend,
)

import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

# Must be set before huggingface_hub / transformers are imported (lazily, below).
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).parent.parent.parent

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Hugging Face "transformers" port of ZONOS3-Mini (language model + codec decoder +
# speaker encoder + tokenizer + 27 release voices in one repo, remote code).
MODEL_REPO = "Zyphra/ZONOS3-Mini-hf"
DEFAULT_SR = 44100
DEFAULT_VOICE = "Savannah"

# Optional override: ZONOS3_DEVICE=cpu | cuda | cuda:1
DEVICE_ENV = "ZONOS3_DEVICE"

# Longest reference clip (seconds) sent to the speaker encoder.
MAX_REFERENCE_S = 60.0

# Safety cap on the number of generated codec frames (15 frames = 1 s).
# Prevents runaway generation if the model never emits EOS.
FRAMES_PER_SECOND = 15
MIN_AUDIO_BUDGET_S = 20.0
AUDIO_SECONDS_PER_TEXT_BYTE = 0.5     # very generous: ~2 UTF-8 bytes per second
MAX_AUDIO_BUDGET_S = 600.0

# Languages that have a NeMo text normalizer in zyphra_textnorm (others pass through as written).
_ZONOS3_NORMALIZER_LANGUAGES = frozenset(
    {"en_us", "en_gb", "fr_fr", "de", "es", "it", "pt_br", "ja", "cmn", "ko"}
)

# Extra generate() options that may be supplied through SynthesisRequest.extra / **kwargs.
_PASSTHROUGH_OPTIONS = (
    "min_p", "repetition_window", "repetition_codebooks", "silence_prefill_frames",
    "decode_context", "decode_context_frames", "speaker_cfg_scale", "speaker_mode",
    "condition_values", "condition_buckets", "headroom_db", "fade_out_ms",
    "text_normalization", "max_new_frames",
)

# ---------------------------------------------------------------------------
# Generation parameters (UI) — unchanged from the previous backend
# ---------------------------------------------------------------------------

_ZONOS3_VOICES: List[Tuple[str, str]] = [
    ("AmericanFemale", "AmericanFemale — English (US), female"),
    ("AmericanMale", "AmericanMale — English (US), male"),
    ("BritishFemale", "BritishFemale — English (UK), female"),
    ("Savannah en American F 1", "Savannah — English (US), female"),
    ("Wyatt en American M 1", "Wyatt — English (US), male"),
    ("Imogen en British F 1", "Imogen — English (UK), female"),
    ("Rupert en British M 1", "Rupert — English (UK), male"),
    ("Cillian en Irish M 1", "Cillian — English (Irish), male"),
    ("Jett en energetic M 1", "Jett — English, energetic male"),
    ("Thaddeus en announcervoice M 1", "Thaddeus — English, announcer male"),
    ("Morgana en witch F 1", "Morgana — English, witch female"),
    ("Sakura en anime F 1", "Sakura — English, anime female"),
    ("Willow en asrm F 1", "Willow — English, ASMR female"),
    ("Liesel de F 1", "Liesel — German, female"),
    ("Wolfgang de M 1", "Wolfgang — German, male"),
    ("Gaspard fr M 1", "Gaspard — French, male"),
    ("Ginevra it F 1", "Ginevra — Italian, female"),
    ("Lorenzo it M 1", "Lorenzo — Italian, male"),
    ("Rodrigo es M 1", "Rodrigo — Spanish, male"),
    ("Ximena es F 1", "Ximena — Spanish, female"),
    ("Leonor pt F 1", "Leonor — Portuguese, female"),
    ("Thiago pt M 1", "Thiago — Portuguese, male"),
    ("Haoran zh energetic M 1", "Haoran — Chinese, energetic male"),
    ("Meilin zh energetic F 1", "Meilin — Chinese, energetic female"),
    ("Minjun ko M 1", "Minjun — Korean, male"),
    ("Seoyeon ko F 1", "Seoyeon — Korean, female"),
    ("Ananya hi F 1", "Ananya — Hindi, female"),
    ("Arjun hi M 1", "Arjun — Hindi, male"),
    ("Chaitanya te M 1", "Chaitanya — Telugu, male"),
    ("Sravya te F 1", "Sravya — Telugu, female"),
]

# The 27 release voices shipped inside the HF checkpoint (case-insensitive lookup below).
_RELEASE_VOICES: List[str] = [
    "Cillian", "Imogen", "Jett", "Morgana", "Rupert", "Sakura", "Savannah",
    "Thaddeus", "Willow", "Wyatt", "Gaspard", "Liesel", "Wolfgang", "Ananya",
    "Arjun", "Ginevra", "Lorenzo", "Minjun", "Seoyeon", "Haoran", "Meilin",
    "Leonor", "Thiago", "Rodrigo", "Ximena", "Chaitanya", "Sravya",
]
_RELEASE_VOICES_LC: Dict[str, str] = {v.lower(): v for v in _RELEASE_VOICES}

# Generic voice ids of the old SGLang server that have no 1:1 release voice in the HF checkpoint.
_VOICE_ALIASES: Dict[str, str] = {
    "americanfemale": "Savannah",
    "americanmale": "Wyatt",
    "britishfemale": "Imogen",
}

_ZONOS3_LANGUAGES: List[Tuple[str, str]] = [
    ("en_us", "English (US)"), ("en_gb", "English (UK)"), ("fr_fr", "French"),
    ("es", "Spanish"), ("de", "German"), ("it", "Italian"), ("pt_br", "Portuguese"),
    ("cmn", "Mandarin Chinese"), ("ja", "Japanese"), ("ko", "Korean"),
    ("nl", "Dutch"), ("el", "Greek"), ("sv", "Swedish"), ("da", "Danish"),
    ("no", "Norwegian"), ("fi", "Finnish"), ("pl", "Polish"), ("cs", "Czech"),
    ("sk", "Slovak"), ("hu", "Hungarian"), ("ro", "Romanian"),
    ("bg", "Bulgarian"), ("ru", "Russian"), ("uk", "Ukrainian"),
    ("tr", "Turkish"), ("ar", "Arabic"), ("he", "Hebrew"), ("ka", "Georgian"),
    ("vi", "Vietnamese"), ("id", "Indonesian"), ("ms", "Malay"), ("th", "Thai"),
    ("tl", "Tagalog"), ("hi", "Hindi"), ("bn", "Bengali"), ("ta", "Tamil"),
    ("te", "Telugu"), ("mr", "Marathi"), ("gu", "Gujarati"), ("kn", "Kannada"),
    ("ml", "Malayalam"), ("pa", "Punjabi"), ("or", "Odia"), ("ur", "Urdu"),
]

_ZONOS3_PARAMS: List[Dict[str, Any]] = [
    {
        "key": "zonos3_voice", "type": "combo", "label": "Built-in voice",
        "options": _ZONOS3_VOICES, "default": "AmericanFemale",
        "tip": "Default voice used when no reference audio is loaded",
    },
    {
        "key": "zonos3_language", "type": "combo", "label": "Language",
        "options": _ZONOS3_LANGUAGES, "default": "en_us",
        "tip": "Language of the synthesized text",
    },
    {
        "key": "zonos3_temperature", "type": "slider", "label": "Temperature",
        "min": 0.1, "max": 1.5, "default": 0.75,
        "tip": "Sampling temperature",
    },
    {
        "key": "zonos3_top_p", "type": "slider", "label": "Top-P",
        "min": 0.1, "max": 1.0, "default": 0.70,
        "tip": "Nucleus sampling threshold",
    },
    {
        "key": "zonos3_topk", "type": "spinbox", "label": "Top-K",
        "min": 1, "max": 200, "default": 80, "step": 1,
        "tip": "Top-k sampling",
    },
    {
        "key": "zonos3_repetition_penalty", "type": "slider", "label": "Repetition penalty",
        "min": 1.0, "max": 4.0, "default": 2.4,
        "tip": "Penalty for repeated audio codes",
    },
    {
        "key": "zonos3_seed", "type": "spinbox", "label": "Seed (0=random)",
        "min": 0, "max": 99999, "default": 0, "step": 1,
        "tip": "Random seed (0 = random each time)",
    },
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_voice(wanted: str, status: Callable[[str], None]) -> str:
    """Map a UI voice id (e.g. 'Savannah en American F 1', 'AmericanFemale')
    to the voice name understood by the HF checkpoint (e.g. 'Savannah')."""
    w = (wanted or "").strip()
    if not w:
        return DEFAULT_VOICE

    first = w.split()[0].lower()
    if first in _VOICE_ALIASES:
        return _VOICE_ALIASES[first]
    if first in _RELEASE_VOICES_LC:
        return _RELEASE_VOICES_LC[first]

    low = w.lower()
    for name in _RELEASE_VOICES:
        if name.lower() in low:
            return name

    status(
        f"Voice '{wanted}' not found — using '{DEFAULT_VOICE}'. "
        f"Available: {', '.join(_RELEASE_VOICES)}"
    )
    return DEFAULT_VOICE


def _estimate_max_frames(text: str) -> int:
    n_bytes = len(text.encode("utf-8"))
    seconds = min(MAX_AUDIO_BUDGET_S, max(MIN_AUDIO_BUDGET_S, n_bytes * AUDIO_SECONDS_PER_TEXT_BYTE))
    return int(seconds * FRAMES_PER_SECOND)


def _load_reference_audio(path: str) -> Tuple[np.ndarray, int]:
    """Returns (mono float32 array shaped [1, samples], sample_rate)."""
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)   # [samples, channels]
        wav = data.T
    except Exception as primary:
        try:
            import librosa
            wav, sr = librosa.load(path, sr=None, mono=False)
            wav = np.asarray(wav, dtype=np.float32)
            if wav.ndim == 1:
                wav = wav[None, :]
        except Exception as secondary:
            raise InferenceError(
                f"Could not read the reference audio '{Path(path).name}':\n"
                f"{primary}\n{secondary}"
            )

    if wav.ndim == 2 and wav.shape[0] > 1:
        wav = wav.mean(axis=0, keepdims=True)
    wav = np.ascontiguousarray(np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)

    if wav.shape[-1] < int(sr * 0.5):
        raise InferenceError(
            f"The reference audio is too short ({wav.shape[-1] / max(sr, 1):.2f}s). "
            "Use a clip of at least a few seconds."
        )

    max_samples = int(sr * MAX_REFERENCE_S)
    if wav.shape[-1] > max_samples:
        wav = np.ascontiguousarray(wav[:, :max_samples])
    return wav, int(sr)


def _make_download_tqdm(status: Callable[[str, float], None]):
    """tqdm subclass that turns huggingface_hub download bars into progress callbacks."""
    from tqdm.auto import tqdm

    devnull = open(os.devnull, "w")
    bars: Dict[int, List[float]] = {}
    state = {"last": 0.0, "p": 0.05}

    class _Bar(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)          # newer huggingface_hub passes name=
            kwargs["file"] = devnull          # no console needed (GUI app)
            super().__init__(*args, **kwargs)
            if getattr(self, "unit", "") == "B" and self.total:
                bars[id(self)] = [0.0, float(self.total)]

        def update(self, n=1):
            result = super().update(n)
            try:
                entry = bars.get(id(self))
                if entry is not None:
                    entry[0] = float(self.n)
                    now = time.monotonic()
                    if now - state["last"] >= 0.5:
                        state["last"] = now
                        done = sum(v[0] for v in bars.values())
                        total = sum(v[1] for v in bars.values())
                        if total > 0:
                            frac = min(1.0, done / total)
                            state["p"] = max(state["p"], 0.05 + 0.92 * frac)
                            status(
                                f"Downloading model weights… {done / 1e9:.2f} / {total / 1e9:.2f} GB",
                                state["p"],
                            )
            except Exception:
                pass
            return result

    return _Bar


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


@register_backend
class Zonos3MiniBackend(TTSBackend):
    """
    ZONOS3-Mini (Zyphra) running natively on Windows through the Hugging Face
    `transformers` port (Zyphra/ZONOS3-Mini-hf, trust_remote_code=True).
    No WSL2, Docker, SGLang or HTTP server involved — the model lives in this process.
    """

    def __init__(self):
        self.device = "cpu"
        self._loaded = False
        self._model: Any = None
        self._dtype_name = "float32"
        self._gpu_name = ""
        self._lock = threading.Lock()

    # -- metadata ----------------------------------------------------------

    @property
    def name(self) -> str:
        return "ZONOS3-Mini (Transformers)"

    @property
    def model_id(self) -> str:
        return "zonos3_mini"

    @property
    def display_name(self) -> str:
        return "🗣 ZONOS3-Mini"

    @property
    def default_sample_rate(self) -> int:
        return DEFAULT_SR

    @property
    def auth_required(self) -> bool:
        return False

    @property
    def venv_names(self) -> List[str]:
        return ["venv_zonos3_mini"]

    @property
    def download_repo(self) -> str:
        return MODEL_REPO

    @property
    def download_size(self) -> str:
        return "~3-4 GB (model weights, tokenizer and voices)"

    @property
    def header_icon(self) -> str:
        return "🗣"

    @property
    def header_title(self) -> str:
        return "ZONOS3-Mini"

    @property
    def reference_text_supported(self) -> bool:
        return False

    @property
    def generation_params(self) -> List[Dict[str, Any]]:
        return _ZONOS3_PARAMS

    # -- state ---------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device_info(self) -> str:
        if self._loaded:
            if self.device.startswith("cuda"):
                gpu = f" — {self._gpu_name}" if self._gpu_name else ""
                return f"CUDA{gpu} ({self._dtype_name}) — Transformers"
            return f"CPU ({self._dtype_name}) — Transformers"
        return "Transformers (not loaded)"

    @property
    def model_dir(self) -> Path:
        return _ROOT_DIR / "models" / "zonos3_mini"

    @property
    def _marker(self) -> Path:
        return _ROOT_DIR / "models" / ".zonos3_mini_hf_ok"

    def _weights_dir(self) -> Path:
        """Directory the weights were downloaded to (recorded in the marker), else model_dir."""
        try:
            if self._marker.exists():
                recorded = self._marker.read_text(encoding="utf-8").strip()
                if recorded:
                    return Path(recorded)
        except Exception:
            pass
        return self.model_dir

    def is_available(self) -> bool:
        return self._marker.exists() and (self._weights_dir() / "config.json").exists()

    # -- device selection --------------------------------------------------

    def _select_device(self, torch) -> Tuple[str, Any, str]:
        """Returns (device, dtype, dtype_name)."""
        forced = os.environ.get(DEVICE_ENV, "").strip().lower()
        if forced:
            device = forced
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise InferenceError(
                    f"{DEVICE_ENV}={forced} was requested, but CUDA is not available in this "
                    "Python environment (PyTorch CPU build or missing NVIDIA driver)."
                )
            try:
                bf16_ok = bool(torch.cuda.is_bf16_supported())
            except Exception:
                bf16_ok = False
            if bf16_ok:
                return device, torch.bfloat16, "bfloat16"
            return device, torch.float32, "float32"

        # CPU: float32 gives the reference numerics.
        return "cpu", torch.float32, "float32"

    # -- load / unload -----------------------------------------------------

    def load(self, progress_cb: Optional[Callable] = None) -> None:
        self.load_model(progress_cb)

    def unload(self) -> None:
        self.unload_model()

    def load_model(self, progress_cb: Optional[Callable] = None) -> None:
        def status(msg: str):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        if self._loaded and self._model is not None:
            status("✓ ZONOS3-Mini is already loaded.")
            return

        if not self.is_available():
            raise InferenceError(
                "Model has not been downloaded yet.\n"
                "Use the 'Download model' button to download the ZONOS3-Mini weights "
                f"({MODEL_REPO})."
            )

        status("Importing PyTorch and Transformers…")
        try:
            import torch
        except ImportError as e:
            raise InferenceError(
                f"PyTorch is not installed in this environment:\n{e}\n"
                "Re-run the ZONOS3-Mini installer."
            )
        try:
            import transformers
            from transformers import AutoModel
        except ImportError as e:
            raise InferenceError(
                f"The 'transformers' package is not installed in this environment:\n{e}\n"
                "Re-run the ZONOS3-Mini installer (transformers>=4.57 is required)."
            )

        device, dtype, dtype_name = self._select_device(torch)
        weights_dir = self._weights_dir()
        gpu_name = ""
        if device.startswith("cuda"):
            try:
                gpu_name = torch.cuda.get_device_name(torch.device(device))
            except Exception:
                gpu_name = ""
        status(
            f"Loading ZONOS3-Mini (transformers {transformers.__version__}) on "
            f"{device}{' — ' + gpu_name if gpu_name else ''} as {dtype_name}…"
        )

        t0 = time.monotonic()
        with self._lock:
            model = None
            try:
                load_kwargs: Dict[str, Any] = dict(trust_remote_code=True, local_files_only=True)
                try:
                    model = AutoModel.from_pretrained(str(weights_dir), dtype=dtype, **load_kwargs)
                except TypeError:
                    # transformers 4.x builds that only know the old argument name
                    model = AutoModel.from_pretrained(str(weights_dir), torch_dtype=dtype, **load_kwargs)

                status(f"Moving the model to {device}…")
                model = model.to(device)
                model.eval()
            except InferenceError:
                self._free(model)
                raise
            except Exception as e:
                self._free(model)
                if _is_oom(e):
                    raise InferenceError(
                        "Not enough GPU memory to load ZONOS3-Mini.\n"
                        "Close other GPU-heavy applications and try again, or force the CPU with "
                        f"the environment variable {DEVICE_ENV}=cpu.\n\n{e}"
                    )
                raise InferenceError(
                    f"Failed to load ZONOS3-Mini from '{weights_dir}':\n{type(e).__name__}: {e}\n"
                    "If the files look incomplete, delete the model folder and use "
                    "'Download model' again."
                )

            self._model = model
            self.device = device
            self._dtype_name = dtype_name
            self._gpu_name = gpu_name
            self._loaded = True

        status(f"✓ ZONOS3-Mini loaded and ready ({time.monotonic() - t0:.0f}s)")

    def unload_model(self, progress_cb: Optional[Callable] = None) -> None:
        def status(msg: str):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        if not self._loaded and self._model is None:
            status("Model is not loaded — nothing to release.")
            return

        status("Releasing ZONOS3-Mini from memory…")
        with self._lock:
            model, self._model = self._model, None
            self._loaded = False
            self._free(model)
        self.device = "cpu"
        status("✓ ZONOS3-Mini released")

    @staticmethod
    def _free(model: Any) -> None:
        try:
            del model
        except Exception:
            pass
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # -- download ------------------------------------------------------------

    def download(
        self,
        model_dir: Path,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        def status(msg: str, p: float = 0.0):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg, p)

        status("Preparing download…", 0.0)
        try:
            # hf_transfer only if it is actually installed (otherwise huggingface_hub errors out).
            try:
                import hf_transfer  # noqa: F401
                os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
            except ImportError:
                os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise InferenceError(
                f"'huggingface_hub' is not installed in this environment:\n{e}\n"
                "Re-run the ZONOS3-Mini installer."
            )

        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

        status(f"Downloading {MODEL_REPO} (~3-4 GB)…", 0.05)
        try:
            snapshot_download(
                repo_id=MODEL_REPO,
                local_dir=str(model_dir),
                token=token,
                max_workers=4,
                tqdm_class=_make_download_tqdm(status),
            )
        except Exception as e:
            raise InferenceError(
                f"Download of {MODEL_REPO} failed:\n{type(e).__name__}: {e}\n"
                "Check your internet connection and free disk space, then try again "
                "(already downloaded files are reused)."
            )

        if not (model_dir / "config.json").exists():
            raise InferenceError(
                f"The download finished, but '{model_dir / 'config.json'}' is missing — "
                "the model folder looks incomplete. Try 'Download model' again."
            )

        self._marker.parent.mkdir(parents=True, exist_ok=True)
        self._marker.write_text(str(model_dir.resolve()), encoding="utf-8")
        status("✓ ZONOS3-Mini weights are ready!", 1.0)

    # -- generation ----------------------------------------------------------

    def generate(
        self,
        text: str,
        reference_audio_path: Optional[str] = None,
        reference_text: Optional[str] = None,
        zonos3_voice: str = "",
        zonos3_language: str = "en_us",
        zonos3_temperature: float = 0.75,
        zonos3_top_p: float = 0.70,
        zonos3_topk: int = 80,
        zonos3_repetition_penalty: float = 2.4,
        zonos3_seed: int = 0,
        progress_cb: Optional[Callable] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int]:
        def status(msg: str):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        if not self._loaded or self._model is None:
            raise InferenceError("Model is not loaded. Click 'Load model' first.")

        text = (text or "").strip()
        if not text:
            raise InferenceError("There is no text to synthesize.")

        import torch

        language = (zonos3_language or "en_us").strip() or "en_us"

        gen_kwargs: Dict[str, Any] = {
            "language": language,
            "temperature": float(zonos3_temperature),
            "top_p": float(zonos3_top_p),
            "topk": int(zonos3_topk),
            "repetition_penalty": float(zonos3_repetition_penalty),
            "max_new_frames": _estimate_max_frames(text),
        }

        if language.lower().replace("-", "_") not in _ZONOS3_NORMALIZER_LANGUAGES:
            status(
                f"Language '{language}' has no text normalizer — the text is spoken as written."
            )

        if zonos3_seed and int(zonos3_seed) > 0:
            gen_kwargs["seed"] = int(zonos3_seed)

        for key in _PASSTHROUGH_OPTIONS:
            value = kwargs.get(key)
            if value is not None:
                gen_kwargs[key] = value

        if reference_audio_path and os.path.exists(reference_audio_path):
            status(f"Voice Cloning — ref: {Path(reference_audio_path).name}")
            wav, ref_sr = _load_reference_audio(reference_audio_path)
            gen_kwargs["speaker_audio"] = wav
            gen_kwargs["speaker_sample_rate"] = ref_sr
        else:
            voice = _resolve_voice(zonos3_voice, status)
            status(f"Built-in voice: {voice}")
            gen_kwargs["voice"] = voice

        status("Generating speech…")
        t0 = time.monotonic()
        try:
            with self._lock, torch.no_grad():
                out = self._model.generate(text, **gen_kwargs)
                audio = out.waveform.detach().float().cpu().numpy()
                sr = int(out.sampling_rate)
                used_seed = getattr(out, "seed", None)
        except InferenceError:
            raise
        except Exception as e:
            if _is_oom(e):
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                raise InferenceError(
                    "Out of GPU memory during generation. Try shorter text, close other "
                    f"GPU applications, or run on the CPU ({DEVICE_ENV}=cpu).\n\n{e}"
                )
            raise InferenceError(f"ZONOS3-Mini generation failed:\n{type(e).__name__}: {e}")

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            # waveform should be [samples]; if channels slipped in, average the short axis
            audio = audio.mean(axis=0) if audio.shape[0] < audio.shape[-1] else audio.mean(axis=-1)
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

        min_samples = int(sr * 0.05)
        if audio.size < min_samples:
            raise InferenceError(
                f"ZONOS3-Mini returned audio that is too short "
                f"({audio.size} samples / {audio.size / sr:.3f}s)."
            )

        seed_info = f", seed {used_seed}" if used_seed is not None else ""
        status(
            f"✓ Generated {len(audio) / sr:.1f}s of audio in {time.monotonic() - t0:.1f}s{seed_info}"
        )
        return audio.astype(np.float32), sr

    def synthesize(
        self,
        request: SynthesisRequest,
        progress_cb: Optional[Callable] = None,
    ) -> SynthesisResult:
        extra = request.extra or {}
        passthrough = {k: extra[k] for k in _PASSTHROUGH_OPTIONS if k in extra}

        audio, sr = self.generate(
            text=request.text,
            reference_audio_path=request.reference_audio,
            reference_text=request.reference_text,
            zonos3_voice=request.speaker_id or "",
            zonos3_language=extra.get("language", "en_us"),
            zonos3_temperature=request.temperature,
            zonos3_top_p=request.top_p,
            zonos3_topk=extra.get("topk", 80),
            zonos3_repetition_penalty=request.repetition_penalty,
            zonos3_seed=extra.get("seed", 0),
            progress_cb=progress_cb,
            **passthrough,
        )

        return SynthesisResult(
            audio=audio,
            sample_rate=sr,
            duration_s=len(audio) / sr,
        )


def _is_oom(exc: BaseException) -> bool:
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg
