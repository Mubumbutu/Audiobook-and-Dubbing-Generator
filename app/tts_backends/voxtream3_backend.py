from __future__ import annotations

from tts_backends import TTSBackend, SynthesisRequest, SynthesisResult, register_backend

import gc
import importlib.util
import json
import logging
import os
from itertools import repeat
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import snapshot_download

logger = logging.getLogger(__name__)

# moshi compiles some layers with torch.compile, which needs Triton for CUDA. Without
# Triton (the usual case on Windows) run them uncompiled. moshi reads this variable
# when it is imported, so it has to be set before voxtream is loaded.
if importlib.util.find_spec("triton") is None:
    os.environ["NO_TORCH_COMPILE"] = "1"

_ROOT_DIR = Path(__file__).parent.parent.parent
_MODEL_DIR = _ROOT_DIR / "models" / "voxtream3"
_MODEL_REPO = "herimor/voxtream3"
DEFAULT_SR = 24000

_LANGUAGES: List[Tuple[str, str]] = [
    ("af", "Afrikaans"),
    ("sq", "Albanian"),
    ("am", "Amharic"),
    ("ar", "Arabic"),
    ("hy", "Armenian"),
    ("as", "Assamese"),
    ("az", "Azerbaijani"),
    ("ba", "Bashkir"),
    ("eu", "Basque"),
    ("be", "Belarusian"),
    ("bn", "Bengali"),
    ("bs", "Bosnian"),
    ("bg", "Bulgarian"),
    ("yue", "Cantonese"),
    ("ca", "Catalan"),
    ("hr", "Croatian"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("nl", "Dutch"),
    ("en", "English"),
    ("et", "Estonian"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("ka", "Georgian"),
    ("de", "German"),
    ("el", "Greek"),
    ("gn", "Guarani"),
    ("gu", "Gujarati"),
    ("he", "Hebrew"),
    ("hi", "Hindi"),
    ("hu", "Hungarian"),
    ("is", "Icelandic"),
    ("id", "Indonesian"),
    ("ga", "Irish"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("kn", "Kannada"),
    ("kk", "Kazakh"),
    ("ko", "Korean"),
    ("ku", "Kurdish (Kurmanji)"),
    ("ky", "Kyrgyz"),
    ("lv", "Latvian"),
    ("lt", "Lithuanian"),
    ("mk", "Macedonian"),
    ("ms", "Malay"),
    ("ml", "Malayalam"),
    ("mt", "Maltese"),
    ("cmn", "Mandarin"),
    ("mi", "Maori"),
    ("mr", "Marathi"),
    ("mn", "Mongolian"),
    ("ne", "Nepali"),
    ("nb", "Norwegian Bokmal"),
    ("or", "Odia"),
    ("om", "Oromo"),
    ("fa", "Persian"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("pa", "Punjabi"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("sr", "Serbian"),
    ("sd", "Sindhi"),
    ("sk", "Slovak"),
    ("sl", "Slovenian"),
    ("es", "Spanish"),
    ("sw", "Swahili"),
    ("sv", "Swedish"),
    ("ta", "Tamil"),
    ("tt", "Tatar"),
    ("te", "Telugu"),
    ("th", "Thai"),
    ("ti", "Tigrinya"),
    ("tr", "Turkish"),
    ("uk", "Ukrainian"),
    ("ur", "Urdu"),
    ("ug", "Uyghur"),
    ("uz", "Uzbek"),
    ("vi", "Vietnamese"),
    ("cy", "Welsh"),
]

_GENERATION_PARAMS: List[Dict[str, Any]] = [
    {
        "key": "language",
        "type": "combo",
        "label": "Language",
        "options": [("Auto", "Auto / mixed languages")] + _LANGUAGES,
        "default": "Auto",
        "tip": "VoXtream3 supports 80 languages. Auto detects the language and language changes in text.",
    },
    {
        "key": "rate_mode",
        "type": "combo",
        "label": "Speaking rate",
        "options": [("default", "Model default"), ("fixed", "Fixed rate")],
        "default": "default",
    },
    {
        "key": "speaking_rate",
        "type": "dspinbox",
        "label": "Rate (syllables/s)",
        "min": 2.0,
        "max": 6.0,
        "default": 4.0,
        "step": 0.1,
        "tip": "Used when Speaking rate is set to Fixed rate. Supported range: 2–6 syllables per second.",
    },
]


def _use_bundled_espeak() -> None:
    """Fall back to the espeak-ng library from the espeakng-loader wheel.

    voxtream 0.3.0 looks only for a system-wide library, which it may not find on
    Windows even when the espeak-ng program itself is installed.
    """
    from voxtream.utils.text.phonemizer import _LibESpeak

    if _LibESpeak.find() is not None:
        return
    library = _LibESpeak.bundled()
    if library is None:
        logger.warning("espeakng-loader is not installed; run voxtream3_install.bat.")
        return
    _LibESpeak._shared = library
    logger.info("Using the bundled espeak-ng library: %s", library.path)


@register_backend
class VoXtream3Backend(TTSBackend):
    def __init__(self):
        self.model_dir = _MODEL_DIR
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._generator = None
        self._language_detector = None
        self._loaded = False
        self._sample_rate = DEFAULT_SR
        self._languages: set[str] = set()

    @property
    def name(self) -> str:
        return "VoXtream3"

    @property
    def model_id(self) -> str:
        return "voxtream3"

    @property
    def display_name(self) -> str:
        return "🌐 VoXtream3 — 80 languages"

    @property
    def default_sample_rate(self) -> int:
        return self._sample_rate

    @property
    def auth_required(self) -> bool:
        return False

    @property
    def venv_names(self) -> List[str]:
        return ["venv_voxtream3"]

    @property
    def download_repo(self) -> str:
        return _MODEL_REPO

    @property
    def download_size(self) -> str:
        return "Several GB (GPU and CPU inference files)"

    @property
    def header_icon(self) -> str:
        return "🌐"

    @property
    def header_title(self) -> str:
        return "VoXtream3"

    @property
    def generation_params(self) -> List[Dict[str, Any]]:
        return _GENERATION_PARAMS

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._generator is not None

    @property
    def reference_text_supported(self) -> bool:
        return False

    @property
    def device_info(self) -> str:
        if torch.cuda.is_available():
            try:
                name = torch.cuda.get_device_name(0)
                memory = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
                return f"CUDA — {name} ({memory} GB)"
            except Exception:
                return "CUDA"
        return "CPU (GGUF / llama.cpp)"

    def is_available(self) -> bool:
        required = (
            self.model_dir / "config.json",
            self.model_dir / "model.safetensors",
            self.model_dir / "model_cpu.safetensors",
            self.model_dir / "phoneme_vocab.json",
            self.model_dir / "voxtream_gguf.json",
        )
        return all(path.is_file() for path in required) and any(
            self.model_dir.glob("*-q8_0.gguf")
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
            reference_audio_path=request.reference_audio,
            reference_text=request.reference_text,
            progress_cb=progress_cb,
            **(request.extra or {}),
        )
        return SynthesisResult(
            audio=audio,
            sample_rate=sample_rate,
            duration_s=len(audio) / sample_rate,
        )

    def download(
        self,
        model_dir: Path,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(f"Downloading {_MODEL_REPO}…")
        snapshot_download(repo_id=_MODEL_REPO, local_dir=str(model_dir))
        if progress_cb:
            progress_cb("VoXtream3 model files downloaded.")

    def load_model(self, progress_cb: Optional[Callable] = None) -> None:
        def status(message: str) -> None:
            logger.info(message)
            if progress_cb:
                progress_cb(message)

        if self.is_loaded:
            return
        if not self.is_available():
            raise RuntimeError(
                f"VoXtream3 model files are missing from:\n{self.model_dir}\n"
                "Download the model before loading it."
            )

        status("Importing VoXtream3…")
        try:
            from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig
            from voxtream.resources import find_file
            from voxtream.utils.generator import set_seed
            from voxtream.utils.text.language_detection import LanguageDetector
        except ImportError as error:
            raise RuntimeError(
                f"VoXtream3 dependencies could not be imported: {error}\n"
                "Run voxtream3_install.bat to repair the environment."
            ) from error

        status("Preparing VoXtream3 configuration…")
        with open(find_file("configs/generator.json"), "r", encoding="utf-8") as file:
            generator_data = json.load(file)
        generator_data["model_repo"] = str(self.model_dir.resolve())
        config = SpeechGeneratorConfig(**generator_data)

        with open(find_file("configs/speaking_rate.json"), "r", encoding="utf-8") as file:
            speaking_rate_config = json.load(file)

        status("Loading VoXtream3 model…")
        set_seed()
        _use_bundled_espeak()
        self._generator = SpeechGenerator(config, speaking_rate_config)
        self._sample_rate = int(config.mimi_sr)
        self._languages = set(self._generator.languages)
        self._language_detector = LanguageDetector(self._generator.languages)
        self._loaded = True
        status(f"VoXtream3 loaded on {'CUDA' if torch.cuda.is_available() else 'CPU'}.")

    def unload_model(self, progress_cb: Optional[Callable] = None) -> None:
        def status(message: str) -> None:
            logger.info(message)
            if progress_cb:
                progress_cb(message)

        if not self._loaded:
            return

        status("Releasing VoXtream3 model…")
        self._generator = None
        self._language_detector = None
        self._languages.clear()
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        status("VoXtream3 unloaded.")

    def generate(
        self,
        text: str,
        reference_audio_path: Optional[str] = None,
        reference_text: Optional[str] = None,
        language: str = "Auto",
        rate_mode: str = "default",
        speaking_rate: float = 4.0,
        progress_cb: Optional[Callable] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int]:
        if not self.is_loaded:
            raise RuntimeError("VoXtream3 is not loaded. Click 'Load model' first.")

        text = str(text or "").strip()
        if not text:
            raise ValueError("Text for VoXtream3 synthesis is empty.")

        if reference_audio_path:
            prompt_path = Path(reference_audio_path).expanduser()
        else:
            try:
                from voxtream.resources import find_file
                prompt_path = Path(find_file("assets/audio/english_male.flac"))
            except Exception as error:
                raise RuntimeError(
                    "No reference audio was selected and the bundled example voice is unavailable."
                ) from error

        if not prompt_path.is_file():
            raise FileNotFoundError(f"Reference audio was not found: {prompt_path}")

        generation_kwargs: Dict[str, Any] = {
            "prompt_audio_path": prompt_path,
            "text": text,
        }

        selected_language = str(language or "Auto")
        if selected_language == "Auto":
            try:
                detection = self._language_detector.detect(text)
                if detection.error:
                    raise ValueError(detection.error)
                if detection.spans:
                    generation_kwargs["text"] = detection.spans
                if detection.language:
                    selected_language = detection.language
                else:
                    selected_language = "en"
                for warning in detection.warnings:
                    logger.warning("VoXtream3 language detection: %s", warning)
            except Exception as error:
                raise RuntimeError(
                    f"Automatic language detection failed: {error}"
                ) from error
        elif selected_language not in self._languages:
            raise ValueError(f"Unsupported VoXtream3 language code: {selected_language}")

        generation_kwargs["language"] = selected_language

        if str(rate_mode) == "fixed":
            rate = float(speaking_rate)
            if not 2.0 <= rate <= 6.0:
                raise ValueError(
                    "VoXtream3 fixed speaking rate must be between 2.0 and 6.0 syllables per second."
                )
            generation_kwargs["speaking_rate"] = repeat(rate)

        if progress_cb:
            progress_cb(f"Synthesizing with VoXtream3 ({selected_language})…")

        try:
            frames = [
                np.asarray(audio_frame, dtype=np.float32)
                for audio_frame, _ in self._generator.generate_stream(**generation_kwargs)
            ]
        except Exception as error:
            raise RuntimeError(f"VoXtream3 synthesis failed: {error}") from error

        if not frames:
            raise RuntimeError("VoXtream3 returned no audio frames.")

        audio = np.concatenate(frames, axis=0).astype(np.float32, copy=False).reshape(-1)
        if audio.size == 0:
            raise RuntimeError("VoXtream3 returned empty audio.")

        if progress_cb:
            progress_cb(f"Generated {audio.size / self._sample_rate:.1f}s of audio.")
        return audio, self._sample_rate
