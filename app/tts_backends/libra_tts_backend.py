from __future__ import annotations

from dataclasses import replace
import gc
import importlib.util
import logging
import platform
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from tts_backends import TTSBackend, SynthesisRequest, SynthesisResult, register_backend

logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).parent.parent.parent
_MODEL_DIR = _ROOT_DIR / "models" / "libra_tts"
_HF_REPO = "Ekam/Libra-TTS"
_REPO_URL = "https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip"
DEFAULT_SR = 24000

LIBRA_VOICES: List[Tuple[str, str]] = [
    ("nina", "Nina"),
    ("sofia", "Sofia"),
    ("aliya", "Aliya"),
    ("maya", "Maya"),
    ("omar", "Omar"),
    ("jon", "Jon"),
    ("bob", "Bob"),
    ("sam", "Sam"),
]

LIBRA_LANGUAGES: List[Tuple[str, str]] = [
    ("auto", "Auto-detect"),
    ("en", "English"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("pa", "Punjabi"),
    ("bn", "Bengali"),
    ("ur", "Urdu"),
    ("id", "Indonesian"),
]

LIBRA_STYLES: List[Tuple[str, str]] = [
    ("", "Default"),
    ("warm", "Warm"),
    ("cheerful", "Cheerful"),
    ("excited", "Excited"),
    ("sad", "Sad"),
    ("frightened", "Frightened"),
    ("calm", "Calm"),
    ("serious", "Serious"),
    ("wry", "Wry"),
    ("tender", "Tender"),
    ("whispering", "Whispering"),
    ("dramatic", "Dramatic"),
    ("documentary", "Documentary"),
]

LIBRA_PACES: List[Tuple[str, str]] = [
    ("", "Default"),
    ("slow", "Slow"),
    ("fast", "Fast"),
]

_LIBRA_PARAMS: List[Dict[str, Any]] = [
    {
        "key": "libra_voice",
        "type": "combo",
        "label": "Voice",
        "options": LIBRA_VOICES,
        "default": "nina",
    },
    {
        "key": "libra_lang",
        "type": "combo",
        "label": "Language",
        "options": LIBRA_LANGUAGES,
        "default": "auto",
        "tip": "Auto detects the language by script. Select a language for Latin-script text other than English.",
    },
    {
        "key": "libra_style",
        "type": "combo",
        "label": "Speaking style",
        "options": LIBRA_STYLES,
        "default": "",
    },
    {
        "key": "libra_pace",
        "type": "combo",
        "label": "Pace",
        "options": LIBRA_PACES,
        "default": "",
        "tip": "Slow and fast pace require a speaking style.",
    },
    {
        "key": "libra_seed",
        "type": "spinbox",
        "label": "Seed",
        "min": 0,
        "max": 2147483647,
        "default": 0,
        "step": 1,
    },
    {
        "key": "libra_temperature",
        "type": "slider",
        "label": "Temperature",
        "min": 0.1,
        "max": 1.5,
        "default": 0.5,
        "tip": "Sampling temperature for the main and residual codebooks.",
    },
    {
        "key": "libra_gap",
        "type": "slider",
        "label": "Sentence pause",
        "min": 0.0,
        "max": 1.5,
        "default": 0.3,
        "tip": "Pause inserted between sentences, in seconds.",
    },
]


def _report(progress_cb: Optional[Callable], message: str) -> None:
    logger.info(message)
    if progress_cb:
        progress_cb(message)


def _runtime_backend() -> Optional[str]:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            if importlib.util.find_spec("mlx.core") is not None:
                return "mlx"
        except (ImportError, ModuleNotFoundError, ValueError):
            pass

    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass

    try:
        if importlib.util.find_spec("onnxruntime") is not None:
            return "onnx"
    except (ImportError, ModuleNotFoundError, ValueError):
        pass
    return None


def _model_patterns(runtime: str) -> List[str]:
    patterns = ["config.json", "tokenizer.json", "frontend/*"]
    if runtime == "onnx":
        patterns.append("onnx/*")
    else:
        patterns.extend(("model.safetensors", "codec.safetensors"))
    return patterns


@register_backend
class LibraTTSBackend(TTSBackend):

    def __init__(self):
        self.model_dir = _MODEL_DIR
        self._tts = None
        self._loaded = False
        self._runtime = _runtime_backend()

    @property
    def name(self) -> str:
        return "Libra TTS"

    @property
    def model_id(self) -> str:
        return "libra_tts"

    @property
    def display_name(self) -> str:
        return "🌐 Libra TTS"

    @property
    def default_sample_rate(self) -> int:
        return DEFAULT_SR

    @property
    def auth_required(self) -> bool:
        return False

    @property
    def reference_text_supported(self) -> bool:
        return False

    @property
    def venv_names(self) -> List[str]:
        return ["venv_libra_tts"]

    @property
    def download_repo(self) -> str:
        return _HF_REPO

    @property
    def download_size(self) -> str:
        return "~1 GB"

    @property
    def header_icon(self) -> str:
        return "🌐"

    @property
    def header_title(self) -> str:
        return "Libra TTS"

    @property
    def generation_params(self) -> List[Dict[str, Any]]:
        return _LIBRA_PARAMS

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._tts is not None

    @property
    def device_info(self) -> str:
        runtime = self._runtime or _runtime_backend()
        if runtime == "cuda":
            try:
                import torch
                name = torch.cuda.get_device_name(0)
                memory = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
                return f"CUDA — {name} ({memory} GB)"
            except Exception:
                return "CUDA"
        if runtime == "mlx":
            return "Apple silicon GPU (MLX)"
        if runtime == "onnx":
            return "CPU (ONNX Runtime)"
        return "Runtime not installed"

    def _runtime_or_raise(self) -> str:
        runtime = self._runtime or _runtime_backend()
        if runtime is None:
            raise RuntimeError(
                "No Libra TTS runtime is installed. Run install/libra_tts_install.bat."
            )
        self._runtime = runtime
        return runtime

    def is_available(self) -> bool:
        runtime = self._runtime or _runtime_backend()
        if runtime is None:
            return False
        if not (self.model_dir / "config.json").is_file():
            return False
        if not (self.model_dir / "tokenizer.json").is_file():
            return False
        frontend_dir = self.model_dir / "frontend"
        frontend_files = ("en_lexicon.tsv", "en_acronyms.txt", "zh_rare_tokens.json")
        if not all((frontend_dir / name).is_file() for name in frontend_files):
            return False
        if runtime == "onnx":
            onnx_dir = self.model_dir / "onnx"
            return all((onnx_dir / name).is_file() for name in ("talker.onnx", "predictor.onnx", "decoder.onnx"))
        return (
            (self.model_dir / "model.safetensors").is_file()
            and (self.model_dir / "codec.safetensors").is_file()
        )

    def load(self, progress_cb: Optional[Callable] = None) -> None:
        self.load_model(progress_cb)

    def unload(self) -> None:
        self.unload_model()

    def synthesize(
        self,
        request: SynthesisRequest,
        progress_cb: Optional[Callable] = None,
    ) -> SynthesisResult:
        audio, sample_rate = self.generate(
            text=request.text,
            progress_cb=progress_cb,
        )
        return SynthesisResult(
            audio=audio,
            sample_rate=sample_rate,
            duration_s=len(audio) / sample_rate if sample_rate else 0.0,
        )

    def download(self, model_dir: Path, progress_cb: Optional[Callable] = None) -> None:
        runtime = self._runtime_or_raise()
        model_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir = model_dir
        _report(progress_cb, f"Downloading {_HF_REPO} for {runtime.upper()}…")
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=_HF_REPO,
            local_dir=str(model_dir),
            allow_patterns=_model_patterns(runtime),
        )
        _report(progress_cb, f"Libra TTS model downloaded to {model_dir}.")

    def load_model(self, progress_cb: Optional[Callable] = None) -> None:
        if self.is_loaded:
            _report(progress_cb, "Libra TTS is already loaded.")
            return

        runtime = self._runtime_or_raise()
        if not self.is_available():
            raise RuntimeError(
                f"Libra TTS model files are missing from:\n{self.model_dir}\n"
                "Download the model first."
            )

        _report(progress_cb, f"Loading Libra TTS ({runtime.upper()})…")
        try:
            from libra_tts import LibraTTS
        except ImportError as exc:
            raise RuntimeError(
                f"Could not import libra_tts: {exc}\n"
                "Run install/libra_tts_install.bat in the Libra TTS environment."
            ) from exc

        self._tts = LibraTTS(
            model=str(self.model_dir),
            backend=runtime,
            compile=False,
        )
        self._loaded = True
        _report(progress_cb, f"Libra TTS loaded ({self.device_info}).")

    def unload_model(self, progress_cb: Optional[Callable] = None) -> None:
        if not self._loaded and self._tts is None:
            return
        _report(progress_cb, "Releasing Libra TTS…")
        self._tts = None
        self._loaded = False
        gc.collect()
        if self._runtime == "cuda":
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        _report(progress_cb, "Libra TTS unloaded.")

    def generate(
        self,
        text: str,
        reference_audio_path: Optional[str] = None,
        reference_text: Optional[str] = None,
        progress_cb: Optional[Callable] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int]:
        if not self.is_loaded:
            raise RuntimeError("Libra TTS is not loaded. Load the model first.")

        text = str(text or "").strip()
        if not text:
            raise ValueError("Empty text passed to Libra TTS.")

        from libra_tts import Sampling

        voice = str(kwargs.get("libra_voice") or "nina").strip().lower()
        language = str(kwargs.get("libra_lang") or "auto").strip().lower()
        style = str(kwargs.get("libra_style") or "").strip().lower() or None
        pace = str(kwargs.get("libra_pace") or "").strip().lower() or None
        seed = int(kwargs.get("libra_seed", 0))
        temperature = float(kwargs.get("libra_temperature", 0.5))
        temperature = min(1.5, max(0.1, temperature))
        gap = min(1.5, max(0.0, float(kwargs.get("libra_gap", 0.3))))
        sampling = replace(
            self._tts.cfg.sampling,
            temperature=temperature,
            sub_temperature=temperature,
        )
        if not isinstance(sampling, Sampling):
            sampling = Sampling(
                temperature=temperature,
                sub_temperature=temperature,
            )

        _report(progress_cb, f"Synthesizing with Libra TTS — {voice}, {language}…")
        audio = self._tts.synthesize(
            text,
            voice=voice,
            lang=language,
            style=style,
            pace=pace,
            seed=seed,
            sampling=sampling,
            gap=gap,
        )
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            raise RuntimeError("Libra TTS returned empty audio.")

        sample_rate = int(getattr(self._tts, "sample_rate", DEFAULT_SR) or DEFAULT_SR)
        _report(progress_cb, f"Generated {audio.size / sample_rate:.1f}s of audio.")
        return audio, sample_rate
