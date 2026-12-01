from __future__ import annotations

from tts_backends import (
    TTSBackend, SynthesisRequest, SynthesisResult, register_backend,
)

import gc
import logging
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import snapshot_download

logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).parent.parent.parent
MODEL_REPO = "software-mansion/Reverb-TTS"
MODEL_DIR = _ROOT_DIR / "models" / "reverb-tts"
DEFAULT_SR = 24000

REVERB_LANGUAGES: List[Tuple[str, str]] = [
    ("en", "English"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
]

_REVERB_PARAMS: List[Dict[str, Any]] = [
    {
        "key": "reverb_language",
        "type": "combo",
        "label": "Text language",
        "options": REVERB_LANGUAGES,
        "default": "en",
        "tip": "Language of the text to synthesize. It can differ from the language of the voice.",
    },
    {
        "key": "reverb_ref_language",
        "type": "combo",
        "label": "Reference language",
        "options": REVERB_LANGUAGES,
        "default": "en",
        "tip": "Language spoken in the reference audio (used for voice cloning).",
    },
    {
        "key": "reverb_preset",
        "type": "text",
        "label": "Preset voice",
        "default": "en_male_narrator_1",
        "tip": (
            "Used only when no reference audio is provided.\n"
            "Names start with the voice language, e.g. en_male_narrator_1, de_female_standard, pl_male_standard."
        ),
    },
    {
        "key": "reverb_seed",
        "type": "spinbox",
        "label": "Seed (0=random)",
        "min": 0,
        "max": 99999,
        "default": 0,
        "step": 1,
        "tip": "Random seed for reproducibility (0 = random each time).",
    },
]


class InferenceError(Exception):
    pass


def _to_numpy(audio: Any) -> np.ndarray:
    if isinstance(audio, torch.Tensor):
        arr = audio.detach().float().cpu().numpy()
    else:
        arr = np.asarray(audio, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr.astype(np.float32)


class _ReverbBase(TTSBackend):

    _VARIANT: str = "int8"

    def __init__(self):
        self.model_dir = MODEL_DIR
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tts = None
        self._loaded = False
        self._voice_key: Optional[Tuple] = None
        self._voice = None

    @property
    def default_sample_rate(self) -> int:
        return DEFAULT_SR

    @property
    def auth_required(self) -> bool:
        return False

    @property
    def venv_names(self) -> List[str]:
        return ["venv_reverb"]

    @property
    def download_repo(self) -> str:
        return MODEL_REPO

    @property
    def header_icon(self) -> str:
        return "🔊"

    @property
    def header_title(self) -> str:
        return "Reverb TTS"

    @property
    def generation_params(self) -> List[Dict[str, Any]]:
        return _REVERB_PARAMS

    @property
    def _marker(self) -> Path:
        return self.model_dir.parent / ".reverb_tts_ok"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device_info(self) -> str:
        if self.device == "cuda":
            try:
                name = torch.cuda.get_device_name(0)
                mem = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
                return f"CUDA — {name} ({mem} GB)"
            except Exception:
                return "CUDA"
        return "CPU"

    def is_available(self) -> bool:
        return self._marker.exists()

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

    def download(
        self,
        model_dir: Path,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(f"Downloading {MODEL_REPO}…", 0.0)
        try:
            snapshot_download(
                repo_id=MODEL_REPO,
                local_dir=str(model_dir),
                ignore_patterns=["*.pte"],
            )
        except Exception as e:
            raise InferenceError(f"Failed to download {MODEL_REPO}:\n{e}")
        self._marker.touch(exist_ok=True)
        if progress_cb:
            progress_cb("Model downloaded successfully!", 1.0)

    def load_model(self, progress_cb: Optional[Callable] = None) -> None:
        def status(msg):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        if self._loaded:
            return

        if not self.model_dir.exists():
            raise InferenceError(
                f"Model directory does not exist:\n{self.model_dir}\n"
                "Download the model using the 'Download model' button."
            )

        status("Importing reverb_tts…")
        try:
            from reverb_tts import TTS
        except ImportError as e:
            raise InferenceError(
                f"Failed to import reverb_tts:\n{e}\n\nRun: pip install reverb-tts"
            )

        status(f"Loading {self.name} from {self.model_dir} | variant: {self._VARIANT}")
        status("  (first load may take a minute)")
        try:
            try:
                self._tts = TTS.from_pretrained(str(self.model_dir), variant=self._VARIANT)
            except Exception as local_error:
                logger.warning(f"Loading from local directory failed: {local_error}")
                status("Local load failed - loading from Hugging Face cache…")
                self._tts = TTS.from_pretrained(MODEL_REPO, variant=self._VARIANT)
        except Exception as e:
            raise InferenceError(f"Failed to load Reverb TTS model:\n{e}")

        self._voice_key = None
        self._voice = None
        self._loaded = True
        status("✓ Reverb TTS model loaded!")

    def unload_model(self, progress_cb: Optional[Callable] = None) -> None:
        def status(msg):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        if not self._loaded:
            return

        status("Releasing Reverb TTS model from memory…")
        self._tts = None
        self._voice = None
        self._voice_key = None
        self._loaded = False

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        status("✓ Reverb TTS model unloaded")

    def _resolve_voice(
        self,
        reference_audio_path: Optional[str],
        reference_text: Optional[str],
        ref_language: str,
        preset: str,
        status: Callable[[str], None],
    ):
        has_ref_audio = bool(reference_audio_path) and os.path.exists(reference_audio_path)
        ref_text = (reference_text or "").strip()

        if has_ref_audio:
            if not ref_text:
                raise InferenceError(
                    "Reverb TTS requires the exact transcript of the reference audio "
                    "to clone a voice. Provide the reference text or remove the "
                    "reference audio to use a preset voice."
                )
            key = (
                "clone",
                reference_audio_path,
                os.path.getmtime(reference_audio_path),
                ref_text,
                ref_language,
            )
            if key != self._voice_key:
                status(f"Voice Cloning mode — ref: {Path(reference_audio_path).name}")
                try:
                    self._voice = self._tts.voice(
                        reference_audio_path, ref_text, language=ref_language
                    )
                except Exception as e:
                    raise InferenceError(f"Failed to encode reference voice:\n{e}")
                self._voice_key = key
            return self._voice

        preset = (preset or "").strip()
        if not preset:
            raise InferenceError(
                "Provide a reference audio with its transcript or a preset voice name."
            )
        key = ("preset", preset)
        if key != self._voice_key:
            status(f"Preset voice: {preset}")
            try:
                self._voice = self._tts.preset_voice(preset)
            except Exception as e:
                raise InferenceError(f"Failed to load preset voice '{preset}':\n{e}")
            self._voice_key = key
        return self._voice

    def generate(
        self,
        text: str,
        reference_audio_path: Optional[str] = None,
        reference_text: Optional[str] = None,
        reverb_language: str = "en",
        reverb_ref_language: str = "en",
        reverb_preset: str = "en_male_narrator_1",
        reverb_seed: int = 0,
        progress_cb: Optional[Callable] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int]:
        if not self._loaded or self._tts is None:
            raise InferenceError("Model is not loaded. Call load_model() first.")

        def status(msg):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        voice = self._resolve_voice(
            reference_audio_path,
            reference_text,
            reverb_ref_language or "en",
            reverb_preset,
            status,
        )

        seed = int(reverb_seed) if reverb_seed and int(reverb_seed) > 0 else random.randint(1, 99999)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        status("Generating speech…")
        try:
            with torch.inference_mode():
                raw = self._tts.generate(text, voice, language=reverb_language or "en")
        except Exception as e:
            logger.error(f"Reverb TTS inference error: {e}", exc_info=True)
            raise InferenceError(f"Inference failed:\n{e}")

        try:
            arr = _to_numpy(raw)
        except Exception as e:
            raise InferenceError(f"Failed to decode generated audio:\n{e}")

        sample_rate = int(getattr(self._tts, "sample_rate", DEFAULT_SR))

        if arr.size < int(sample_rate * 0.05):
            raise InferenceError(
                f"Reverb TTS returned audio that is too short "
                f"({arr.size} samples / {arr.size / sample_rate:.3f}s). "
                f"Try a different seed or check the reference transcript."
            )

        status(f"✓ Generated {len(arr) / sample_rate:.1f}s of audio")
        return arr, sample_rate


@register_backend
class ReverbInt8Backend(_ReverbBase):

    _VARIANT = "int8"

    @property
    def name(self) -> str:
        return "Reverb TTS 297M int8"

    @property
    def model_id(self) -> str:
        return "reverb_int8"

    @property
    def display_name(self) -> str:
        return "🔊 Reverb TTS int8"

    @property
    def download_size(self) -> str:
        return "~2.6 GB"


@register_backend
class ReverbFp16Backend(_ReverbBase):

    _VARIANT = "fp16"

    @property
    def name(self) -> str:
        return "Reverb TTS 297M fp16"

    @property
    def model_id(self) -> str:
        return "reverb_fp16"

    @property
    def display_name(self) -> str:
        return "🔉 Reverb TTS fp16"

    @property
    def download_size(self) -> str:
        return "~2.6 GB"


@register_backend
class ReverbFp32Backend(_ReverbBase):

    _VARIANT = "fp32"

    @property
    def name(self) -> str:
        return "Reverb TTS 297M float32"

    @property
    def model_id(self) -> str:
        return "reverb_fp32"

    @property
    def display_name(self) -> str:
        return "🔵 Reverb TTS float32"

    @property
    def download_size(self) -> str:
        return "~2.6 GB"
