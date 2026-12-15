from __future__ import annotations

from tts_backends import TTSBackend, SynthesisRequest, SynthesisResult, register_backend

import gc
import logging
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).parent.parent.parent
_MODEL_DIR = _ROOT_DIR / "models" / "ogg_tts"
_SHARED_OMNIVOICE_DIR = _ROOT_DIR / "models" / "omnivoice"
_REPO_DIR = _ROOT_DIR / "repo" / "ogg-tts"
_SRC_DIR = _REPO_DIR / "ogg_tts"
_FISH_DIR = _SRC_DIR / "fish-speech"
MODEL_REPO = "FashionFlora/ogg-tts"
OMNIVOICE_REPO = "k2-fsa/OmniVoice"
CODEC_REPO = "fishaudio/drama-3"
DEFAULT_SR = 44100
_MAX_REF_SECONDS = 15.0
_MAX_CONTEXT_LINES = 2
_MAX_SPEAKER = 3156

OGG_LANGUAGES: List[Tuple[str, str]] = [
    ("en", "English"),
    ("pl", "Polish"),
    ("es", "Spanish"),
    ("de", "German"),
    ("ru", "Russian"),
    ("fr", "French"),
    ("pt", "Portuguese"),
    ("it", "Italian"),
]

_OGG_PARAMS: List[Dict[str, Any]] = [
    {
        "key": "ogg_language",
        "type": "combo",
        "label": "Language",
        "options": OGG_LANGUAGES,
        "default": "en",
        "tip": "Language of the text to synthesize (Italian and Portuguese have the least training data).",
    },
    {
        "key": "ogg_cfg",
        "type": "slider",
        "label": "CFG",
        "min": 1.0,
        "max": 3.0,
        "default": 1.5,
        "tip": "Guidance. 1.0-1.5 keeps the natural pace of the voice, 2.0 and more speaks faster and more pointedly.",
    },
    {
        "key": "ogg_temperature",
        "type": "slider",
        "label": "Temperature",
        "min": 0.0,
        "max": 1.5,
        "default": 0.8,
        "tip": "Sampling temperature of the semantic tokens (0 = deterministic).",
    },
    {
        "key": "ogg_steps",
        "type": "spinbox",
        "label": "Unmasking steps",
        "min": 2,
        "max": 16,
        "default": 6,
        "step": 1,
        "tip": "Unmasking iterations per 0.74 s block (6 = trained value, fewer = faster).",
    },
    {
        "key": "ogg_speaker",
        "type": "spinbox",
        "label": "Built-in speaker (-1 = off)",
        "min": -1,
        "max": _MAX_SPEAKER,
        "default": -1,
        "step": 1,
        "tip": (
            "Built-in speaker identity spk_N, used only when no reference audio is provided.\n"
            "With reference audio the voice is always cloned from it."
        ),
    },
    {
        "key": "ogg_context_before",
        "type": "text",
        "label": "Context before",
        "default": "",
        "tip": (
            "Optional preceding lines (one per line, last 2 used). They are not spoken, "
            "they only set the delivery. Used with reference audio or a built-in speaker."
        ),
    },
    {
        "key": "ogg_context_after",
        "type": "text",
        "label": "Context after",
        "default": "",
        "tip": "Optional following lines (one per line, first 2 used). They are not spoken, they only set the delivery.",
    },
    {
        "key": "ogg_seed",
        "type": "spinbox",
        "label": "Seed (-1 = random)",
        "min": -1,
        "max": 2147483647,
        "default": -1,
        "step": 1,
        "tip": (
            "Fixed seed for reproducible output.\n"
            "Inline tags in the text: [angry] [frustrated] [excited] [tired] [playful] [sad] [scared] [shouting] "
            "[whispering] [softly] [voice breaking] [singing] [pause] [slowly] [laughing] [sighing] [gasping] "
            "[panting] [coughing] [clears throat] [sniffling] [scoffing] [yawning] [humming]"
        ),
    },
]


def _report(cb: Optional[Callable], msg: str, frac: Optional[float] = None) -> None:
    if not cb:
        return
    try:
        if frac is None:
            cb(msg)
        else:
            cb(msg, frac)
    except TypeError:
        cb(msg)


def _context_lines(value: Any) -> List[str]:
    return [line.strip() for line in str(value or "").splitlines() if line.strip()]


def _fit_transcript(text: str, total_samples: int) -> str:
    limit = int(_MAX_REF_SECONDS * DEFAULT_SR)
    if total_samples <= limit:
        return text
    words = text.split()
    keep = max(1, int(round(len(words) * limit / total_samples)))
    return " ".join(words[:keep])


@register_backend
class OggTTSBackend(TTSBackend):

    def __init__(self):
        self.model_dir = _MODEL_DIR
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = None
        self._tok = None
        self._codec = None
        self._inf = None
        self._fc = None
        self._of = None
        self._ref_cache: Optional[Tuple[Tuple[str, float], Any, int]] = None
        self._loaded = False

    @property
    def name(self) -> str:
        return "OGG TTS"

    @property
    def model_id(self) -> str:
        return "ogg_tts"

    @property
    def display_name(self) -> str:
        return "👹 OGG TTS"

    @property
    def default_sample_rate(self) -> int:
        return DEFAULT_SR

    @property
    def auth_required(self) -> bool:
        return False

    @property
    def venv_names(self) -> List[str]:
        return ["venv_ogg_tts"]

    @property
    def download_repo(self) -> str:
        return MODEL_REPO

    @property
    def download_size(self) -> str:
        return "~7 GB"

    @property
    def header_icon(self) -> str:
        return "👹"

    @property
    def header_title(self) -> str:
        return "OGG TTS"

    @property
    def generation_params(self) -> List[Dict[str, Any]]:
        return _OGG_PARAMS

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    @property
    def device_info(self) -> str:
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                name = torch.cuda.get_device_name(0)
                mem = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
                return f"CUDA — {name} ({mem} GB)"
            except Exception:
                return "CUDA"
        return "CPU (no GPU — generation will be very slow)"

    def _omnivoice_path(self) -> Path:
        for path in (self.model_dir / "omnivoice", _SHARED_OMNIVOICE_DIR):
            if (path / "config.json").exists() and (path / "model.safetensors").exists():
                return path
        return self.model_dir / "omnivoice"

    def is_available(self) -> bool:
        omni = self._omnivoice_path()
        return (
            (self.model_dir / "model.safetensors").exists()
            and (self.model_dir / "codec.pth").exists()
            and (omni / "config.json").exists()
            and (omni / "model.safetensors").exists()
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
        audio, sr = self.generate(
            text=request.text,
            reference_audio_path=request.reference_audio,
            reference_text=request.reference_text,
            progress_cb=progress_cb,
            **(request.extra or {}),
        )
        return SynthesisResult(audio=audio, sample_rate=sr, duration_s=len(audio) / sr)

    def download(self, model_dir: Path, progress_cb: Optional[Callable] = None) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)

        if not (model_dir / "model.safetensors").exists():
            _report(progress_cb, f"Downloading {MODEL_REPO}…", 0.0)
            hf_hub_download(repo_id=MODEL_REPO, filename="model.safetensors", local_dir=str(model_dir))

        omni = self._omnivoice_path()
        if not ((omni / "config.json").exists() and (omni / "model.safetensors").exists()):
            _report(progress_cb, f"Downloading {OMNIVOICE_REPO}…", 0.35)
            snapshot_download(repo_id=OMNIVOICE_REPO, local_dir=str(model_dir / "omnivoice"))

        if not (model_dir / "codec.pth").exists():
            _report(progress_cb, f"Downloading Fish codec ({CODEC_REPO})…", 0.8)
            try:
                hf_hub_download(repo_id=CODEC_REPO, filename="codec.pth", local_dir=str(model_dir))
            except Exception as e:
                raise RuntimeError(
                    f"Failed to download codec.pth from {CODEC_REPO}:\n{e}\n\n"
                    f"If the repository requires accepting a license, accept it on huggingface.co/{CODEC_REPO} "
                    f"and sign in with 'huggingface-cli login', or copy codec.pth manually to:\n{model_dir}"
                )

        _report(progress_cb, "Model downloaded successfully!", 1.0)

    def load_model(self, progress_cb: Optional[Callable] = None) -> None:
        def status(msg):
            logger.info(msg)
            _report(progress_cb, msg)

        if self.is_loaded:
            return

        if not self.is_available():
            raise RuntimeError(
                f"OGG TTS files not found in:\n{self.model_dir}\n\n"
                "Download the model using the 'Download model' button."
            )
        if not (_SRC_DIR / "infer_omnifish.py").exists() or not (_FISH_DIR / "fish_speech").exists():
            raise RuntimeError(
                f"OGG TTS inference code not found in:\n{_REPO_DIR}\n\n"
                "Run install\\ogg_tts_install.bat to download it."
            )

        os.environ["OMNIVOICE_PATH"] = str(self._omnivoice_path())
        os.environ["FISH_CODEC_PATH"] = str(self.model_dir / "codec.pth")
        src = str(_SRC_DIR)
        if src not in sys.path:
            sys.path.insert(0, src)

        status("Importing OGG TTS…")
        try:
            import infer_omnifish as inf
            import fish_codec as fc
            import omnifish as of
        except ImportError as e:
            raise RuntimeError(
                f"Failed to import OGG TTS modules:\n{e}\n\n"
                "Make sure the installation finished without errors (install\\ogg_tts_install.bat)."
            )

        status(f"Loading OGG TTS weights on {self.device}…")
        status("  (first load may take 1–3 min)")
        try:
            model, tok = inf.load_model(str(self.model_dir / "model.safetensors"), self.device)
        except Exception as e:
            logger.error(f"OGG TTS load error: {e}", exc_info=True)
            raise RuntimeError(f"Failed to load OGG TTS model:\n{e}")

        status("Loading Fish codec…")
        try:
            codec = fc.load_codec(self.device)
        except Exception as e:
            logger.error(f"Fish codec load error: {e}", exc_info=True)
            raise RuntimeError(f"Failed to load Fish codec:\n{e}")

        self._inf, self._fc, self._of = inf, fc, of
        self._model, self._tok, self._codec = model, tok, codec
        self._ref_cache = None
        self._loaded = True
        status("✓ OGG TTS model loaded!")

    def unload_model(self, progress_cb: Optional[Callable] = None) -> None:
        def status(msg):
            logger.info(msg)
            _report(progress_cb, msg)

        if not self._loaded:
            return

        status("Releasing OGG TTS from memory…")
        self._model = None
        self._tok = None
        self._codec = None
        self._ref_cache = None
        self._loaded = False

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        status("✓ OGG TTS unloaded")

    def _reference_codes(self, path: str, status: Callable[[str], None]) -> Tuple[Any, int]:
        stamp = (path, os.path.getmtime(path))
        if self._ref_cache is not None and self._ref_cache[0] == stamp:
            status("Using cached reference codes…")
            return self._ref_cache[1], self._ref_cache[2]

        status(f"Encoding reference audio {Path(path).name}…")
        try:
            audio, sr = sf.read(path, dtype="float32", always_2d=True)
        except Exception as e:
            raise RuntimeError(f"Cannot read reference audio:\n{e}")

        audio = audio.mean(axis=1)
        if int(sr) != DEFAULT_SR:
            g = math.gcd(int(sr), DEFAULT_SR)
            audio = resample_poly(audio, DEFAULT_SR // g, int(sr) // g).astype(np.float32)

        total = int(audio.shape[0])
        if total < DEFAULT_SR // 2:
            raise RuntimeError("Reference audio is too short — use at least a few seconds of clean speech.")

        audio = audio[: int(_MAX_REF_SECONDS * DEFAULT_SR)]
        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None].to(self.device)
        try:
            codes, _ = self._fc.encode(self._codec, wav)
        except Exception as e:
            logger.error(f"Fish codec encode error: {e}", exc_info=True)
            raise RuntimeError(f"Failed to encode reference audio:\n{e}")

        prompt = codes[0].cpu().long()
        self._ref_cache = (stamp, prompt, total)
        return prompt, total

    def generate(
        self,
        text: str,
        reference_audio_path: Optional[str] = None,
        reference_text: Optional[str] = None,
        ogg_language: str = "en",
        ogg_cfg: float = 1.5,
        ogg_temperature: float = 0.8,
        ogg_steps: int = 6,
        ogg_speaker: int = -1,
        ogg_context_before: str = "",
        ogg_context_after: str = "",
        ogg_seed: int = -1,
        progress_cb: Optional[Callable] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int]:
        if not self.is_loaded:
            raise RuntimeError("OGG TTS model not loaded. Click 'Load model' first.")

        def status(msg):
            logger.info(msg)
            _report(progress_cb, msg)

        text = (text or "").strip()
        if not text:
            raise RuntimeError("OGG TTS received empty text.")

        language = ogg_language if ogg_language in {code for code, _ in OGG_LANGUAGES} else "en"
        ref_text = (reference_text or "").strip()
        has_ref = bool(reference_audio_path) and os.path.exists(reference_audio_path)

        prompt_codes = None
        prompt_text = ""
        speaker = None

        if has_ref:
            if not ref_text:
                raise RuntimeError(
                    "OGG TTS needs the exact transcript of the reference audio. "
                    "Fill in the reference audio transcription field."
                )
            prompt_codes, total_samples = self._reference_codes(reference_audio_path, status)
            prompt_text = _fit_transcript(ref_text, total_samples)
            if total_samples > int(_MAX_REF_SECONDS * DEFAULT_SR):
                status(
                    f"Reference is longer than {_MAX_REF_SECONDS:.0f} s — "
                    "using its first part and the matching part of the transcript."
                )
        elif int(ogg_speaker) >= 0:
            speaker = f"spk_{int(ogg_speaker)}"
            if speaker not in self._of.ID_INDEX:
                raise RuntimeError(f"Unknown built-in speaker: {speaker}")
            status(f"Using built-in speaker {speaker}")
        else:
            raise RuntimeError(
                "OGG TTS needs a reference audio file with its exact transcript, "
                "or a built-in speaker number (Generation parameters)."
            )

        before = _context_lines(ogg_context_before)[-_MAX_CONTEXT_LINES:]
        after = _context_lines(ogg_context_after)[:_MAX_CONTEXT_LINES]

        seed = int(ogg_seed)
        if seed < 0:
            seed = random.randint(0, 2147483647)

        status(f"Synthesizing ({language}, seed {seed})…")
        try:
            codes = self._inf.generate_cached(
                self._model,
                self._tok,
                prompt_codes,
                prompt_text,
                text,
                language,
                steps=int(ogg_steps),
                cfg=float(ogg_cfg),
                temperature=float(ogg_temperature),
                seed=seed,
                after=after,
                semantic_left=tuple(before),
                speaker=speaker,
            )
            if codes.shape[1] == 0:
                raise RuntimeError("OGG TTS returned no audio frames.")
            wav = self._fc.decode(self._codec, codes[None].to(self.device))[0]
            audio = wav.float().cpu().numpy()
        except Exception as e:
            logger.error(f"OGG TTS inference error: {e}", exc_info=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise RuntimeError(f"Inference failed:\n{e}")

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size < int(DEFAULT_SR * 0.05):
            raise RuntimeError(
                f"OGG TTS returned audio that is too short "
                f"({audio.size} samples / {audio.size / DEFAULT_SR:.3f}s)."
            )

        status(f"✓ Generated {len(audio) / DEFAULT_SR:.1f}s of audio")
        return audio, DEFAULT_SR
