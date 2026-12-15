# config.py
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import math

from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtCore import Qt

# --- import for backend detection (added) ---
from tts_backends import detect_active_backends, load_active_backend_modules, get_loaded_module

APP_NAME = "SRT Lektor/Dubbing Studio"

APP_DIR     = Path(__file__).parent
ROOT_DIR    = APP_DIR.parent
WHISPER_DIR = ROOT_DIR / "models" / "whisper"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PROC_DIR    = ROOT_DIR / "outputs" / "preprocessed"
HF_TOKEN_FILE = ROOT_DIR / ".hf_token"
WHISPERX_VENV_DIR     = ROOT_DIR / "venvs" / "venv_whisperx"
WHISPERX_PYTHON       = WHISPERX_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
WHISPERX_ALIGN_DIR    = ROOT_DIR / "models" / "whisperx_align"
HF_CACHE_DIR          = ROOT_DIR / "models" / "hf_cache"
DIARIZATION_REPO      = "pyannote/speaker-diarization-3.1"
WHISPERX_TIMEOUT_S    = 1800
DIARIZATION_TIMEOUT_S = 3600
MOSS_REPO             = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
MOSS_MODEL_ID         = "moss-transcribe-diarize-0.9b"
MOSS_VENV_DIR         = ROOT_DIR / "venvs" / "venv_moss"
MOSS_PYTHON           = MOSS_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MOSS_DIR              = ROOT_DIR / "models" / "moss_transcribe_diarize"
MOSS_SIZE_MB          = "~1.9 GB"
MOSS_TIMEOUT_S        = 7200
MOSS_SECONDS_PER_ITEM = 120
MOSS_MAX_NEW_TOKENS   = 65536
PARAKEET_REPO         = "nvidia/parakeet-tdt-0.6b-v3"
PARAKEET_MODEL_ID     = "parakeet-tdt-0.6b-v3"
PARAKEET_VENV_DIR     = ROOT_DIR / "venvs" / "venv_parakeet"
PARAKEET_PYTHON       = PARAKEET_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PARAKEET_DIR          = ROOT_DIR / "models" / "parakeet_tdt_0_6b_v3"
PARAKEET_SIZE_MB      = "~2.5 GB"
PARAKEET_TIMEOUT_S    = 1800
PARAKEET_SECONDS_PER_ITEM = 60
# Speech model backends
CRISPERWHISPER_2_0_REPO = "nyralabs/CrisperWhisper2.0_large"
CRISPERWHISPER_2_0_MODEL_ID = "CrisperWhisper2.0_large"
CRISPERWHISPER_2_0_VENV_DIR = ROOT_DIR / "venvs" / "venv_crisperwhisper_2_0"
CRISPERWHISPER_2_0_PYTHON = CRISPERWHISPER_2_0_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CRISPERWHISPER_2_0_DIR = ROOT_DIR / "models" / "crisperwhisper_2_0_large"
CRISPERWHISPER_2_0_TIMEOUT_S = 7200
CRISPERWHISPER_2_0_SECONDS_PER_ITEM = 240
GRANITE_SPEECH_4_1_2B_PLUS_REPO = "ibm-granite/granite-speech-4.1-2b-plus"
GRANITE_SPEECH_4_1_2B_PLUS_MODEL_ID = "granite-speech-4.1-2b-plus"
GRANITE_SPEECH_4_1_2B_PLUS_VENV_DIR = ROOT_DIR / "venvs" / "venv_granite_speech_4_1_2b_plus"
GRANITE_SPEECH_4_1_2B_PLUS_PYTHON = GRANITE_SPEECH_4_1_2B_PLUS_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
GRANITE_SPEECH_4_1_2B_PLUS_DIR = ROOT_DIR / "models" / "granite_speech_4_1_2b_plus"
GRANITE_SPEECH_4_1_2B_PLUS_TIMEOUT_S = 7200
GRANITE_SPEECH_4_1_2B_PLUS_SECONDS_PER_ITEM = 240

VIBEVOICE_REPO        = "microsoft/VibeVoice-ASR-HF"
VIBEVOICE_MODEL_ID    = "microsoft/VibeVoice-ASR-HF"
VIBEVOICE_VENV_DIR    = ROOT_DIR / "venvs" / "venv_vibevoice"
VIBEVOICE_PYTHON      = VIBEVOICE_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
VIBEVOICE_DIR         = ROOT_DIR / "models" / "vibevoice_asr_hf"
VIBEVOICE_SIZE_MB     = "~16.7 GB"
VIBEVOICE_TIMEOUT_S   = 14400
VIBEVOICE_MAX_NEW_TOKENS = 32768
VIBEVOICE_TOKENIZER_CHUNK_SIZE = 64000
SPEECH_EXTRACTOR_MODELS = ROOT_DIR / "models" / "speech_extractors"
SPEECH_EXTRACTOR_MIN_TIMEOUT_S = 7200
SPEECH_EXTRACTOR_MAX_TIMEOUT_S = 43200
DBS_TIGER_DNR_REPO = "JusperLee/DBS-TIGER-DnR"
DBS_TIGER_DNR_VENV_DIR = ROOT_DIR / "venvs" / "venv_dbs_tiger_dnr"
DBS_TIGER_DNR_PYTHON = DBS_TIGER_DNR_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
DBS_TIGER_DNR_DIR = SPEECH_EXTRACTOR_MODELS / "DBS-TIGER-DnR"
CANARY_1B_V2_REPO = "nvidia/canary-1b-v2"
CANARY_1B_V2_MODEL_ID = "nvidia/canary-1b-v2"
CANARY_1B_V2_VENV_DIR = ROOT_DIR / "venvs" / "venv_canary_1b_v2"
CANARY_1B_V2_PYTHON = CANARY_1B_V2_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CANARY_1B_V2_DIR = ROOT_DIR / "models" / "canary_1b_v2"
CANARY_1B_V2_TIMEOUT_S = 7200
CANARY_1B_V2_SECONDS_PER_ITEM = 180
COHERE_TRANSCRIBE_2_REPO = "CohereLabs/cohere-transcribe-2.0"
COHERE_TRANSCRIBE_2_MODEL_ID = "cohere-transcribe-2.0"
COHERE_TRANSCRIBE_2_VENV_DIR = ROOT_DIR / "venvs" / "venv_cohere_transcribe_2"
COHERE_TRANSCRIBE_2_PYTHON = COHERE_TRANSCRIBE_2_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
COHERE_TRANSCRIBE_2_DIR = ROOT_DIR / "models" / "cohere_transcribe_2"
COHERE_TRANSCRIBE_2_SIZE_MB = "~4.32 GB"
COHERE_TRANSCRIBE_2_TIMEOUT_S = 14400
COHERE_TRANSCRIBE_2_SECONDS_PER_ITEM = 240

STATE_DIR = ROOT_DIR / "state"
PER_VENV_DIR = ROOT_DIR / "venvs" / "venv_wav2vec2_lv_60_espeak_cv_ft"
PER_PYTHON = str(PER_VENV_DIR / "Scripts" / "python.exe")
PER_MODELS_DIR = ROOT_DIR / "models" / "per"
PER_ENVIRONMENTS = {
    "wav2vec2_ipa": "venv_wav2vec2_lv_60_espeak_cv_ft",
    "powsm": "venv_powsm",
    "zipa_large_crctc_ns_800k": "venv_zipa_large_crctc_ns_800k",
}
PER_TIMEOUT_S = 300
PER_SECONDS_PER_ITEM = 15

C = {
    "bg":         "#141414",
    "surface":    "#1e1e1e",
    "panel":      "#252525",
    "border":     "#333333",
    "border2":    "#444444",
    "accent":     "#2a6aaa",
    "accent2":    "#1a4a7a",
    "accent_dim": "#2a6aaa22",
    "text":       "#cccccc",
    "text2":      "#888888",
    "text3":      "#555555",
    "success":    "#4a9aff",
    "warning":    "#ffb300",
    "error":      "#ff5555",
    "tag_bg":     "#1e1e1e",
    "tag_hover":  "#2a2a2a",
    "player":     "#161616",
    "whisper":    "#7c4dff",
    "whisper_dim":"#7c4dff22",
    "proc":       "#ff6d00",
    "proc_dim":   "#ff6d0022",
}

STYLE = f"""
QMainWindow, QWidget {{
    background-color: {C["bg"]};
    color: {C["text"]};
    font-family: "Segoe UI","Ubuntu",sans-serif;
    font-size: 13px;
}}
QGroupBox {{
    border: 1px solid {C["border"]};
    border-radius: 5px;
    margin-top: 18px;
    padding: 12px 10px 10px 10px;
    background: {C["panel"]};
    font-weight: bold;
    color: #aaaaaa;
    font-size: 11px;
    letter-spacing: 1px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px; top: 4px;
    padding: 0 6px;
    background: {C["panel"]};
    color: #888888;
    font-size: 11px;
}}
QTreeWidget {{
    background: {C["surface"]};
    border: 1px solid {C["border"]};
    border-radius: 4px;
    color: {C["text"]};
    alternate-background-color: {C["panel"]};
}}
QTreeWidget::item:selected {{
    background: {C["accent2"]};
    color: {C["text"]};
}}
QTreeWidget::item:hover {{ background: {C["accent_dim"]}; }}
QHeaderView::section {{
    background: {C["panel"]};
    color: {C["text2"]};
    border: none;
    border-right: 1px solid {C["border"]};
    padding: 4px 8px;
    font-size: 11px;
}}
QTextEdit, QPlainTextEdit {{
    background: {C["surface"]};
    border: 1px solid {C["border"]};
    border-radius: 4px;
    color: {C["text"]};
    padding: 8px;
    selection-background-color: {C["accent2"]};
}}
QTextEdit:focus, QPlainTextEdit:focus {{ border-color: {C["accent"]}; }}
QPushButton {{
    background: {C["surface"]};
    border: 1px solid {C["border2"]};
    border-radius: 4px;
    color: {C["text"]};
    padding: 5px 14px;
    font-size: 12px;
}}
QPushButton:hover {{
    background: #333333;
    border-color: #666666;
    color: white;
}}
QPushButton:pressed {{ background: #1a1a1a; }}
QPushButton:disabled {{ color: {C["text3"]}; border-color: {C["border"]}; }}
QCheckBox {{
    color: {C["text2"]};
    font-size: 12px;
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border: 2px solid #555555;
    border-radius: 3px;
    background: {C["surface"]};
}}
QCheckBox::indicator:hover {{
    border-color: {C["accent"]};
    background: #252535;
}}
QCheckBox::indicator:checked {{
    background: {C["accent2"]};
    border-color: {C["accent"]};
}}
QCheckBox::indicator:checked:hover {{
    background: #2a5a9a;
}}
QSlider::groove:horizontal {{
    height: 4px; background: {C["border2"]}; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {C["accent"]}; border: none;
    width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
}}
QSlider::sub-page:horizontal {{ background: {C["accent"]}; border-radius: 2px; }}
QSpinBox, QComboBox, QLineEdit {{
    background: {C["surface"]};
    border: 1px solid {C["border"]};
    border-radius: 3px;
    color: {C["text"]};
    padding: 4px 8px;
    min-height: 24px;
}}
QSpinBox:focus, QComboBox:focus, QLineEdit:focus {{ border-color: {C["accent"]}; }}
QComboBox::drop-down {{ border: none; padding-right: 8px; }}
QComboBox QAbstractItemView {{
    background: {C["panel"]};
    color: {C["text"]};
    selection-background-color: {C["accent2"]};
    border: 1px solid {C["border2"]};
}}
QScrollBar:vertical {{
    background: {C["surface"]}; width: 8px; border-radius: 4px;
}}
QScrollBar::handle:vertical {{
    background: {C["border2"]}; border-radius: 4px; min-height: 20px;
}}
QScrollBar::handle:vertical:hover {{ background: {C["accent"]}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ height: 0; }}
QProgressBar {{
    background: {C["surface"]};
    border: 1px solid {C["border"]};
    border-radius: 3px;
    text-align: center; color: transparent; height: 8px;
}}
QProgressBar::chunk {{
    background: {C["accent"]};
    border-radius: 2px;
}}
QStatusBar {{
    background: {C["surface"]};
    border-top: 1px solid {C["border"]};
    color: {C["text2"]}; font-size: 11px;
}}
QLabel {{ color: {C["text"]}; }}
QSplitter::handle {{ background: {C["border"]}; width: 2px; }}
QScrollArea {{ border: none; background: transparent; }}
QTabWidget::pane {{
    border: 1px solid {C["border"]};
    border-radius: 0 3px 3px 3px;
    background: {C["panel"]};
}}
QTabBar::tab {{
    background: {C["surface"]};
    border: 1px solid {C["border"]};
    border-bottom: none;
    border-top-left-radius: 3px;
    border-top-right-radius: 3px;
    color: #777777;
    padding: 5px 14px;
    font-size: 12px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    background: {C["panel"]};
    color: #cccccc;
    border-color: {C["border2"]};
}}
QTabBar::tab:hover {{ color: #aaaaaa; background: #2a2a2a; }}
"""

def _btn(color):
    return f"""
QPushButton {{
    background:#2a2a2a; border:1px solid {color};
    border-radius:4px; color:{color}; font-size:12px; font-weight:600; padding:6px 14px;
}}
QPushButton:hover{{ background:#333333; border-color:{color}; color:white; }}
QPushButton:disabled{{ color:{C["text3"]}; border-color:{C["border"]}; }}
"""

SYNTH_BTN_STYLE = f"""
QPushButton {{
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #1e5fa8,stop:1 #133f74);
    border: 1px solid #2a6aaa; border-radius: 5px; color: white;
    font-size: 14px; font-weight: 700; padding: 12px 32px;
}}
QPushButton:hover {{
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #2a72c8,stop:1 #1a4e8c);
    border-color: #4a8acc;
}}
QPushButton:pressed {{ background: #0e3060; }}
QPushButton:disabled {{ background: #1a2a35; color: #555; border-color: #333; }}
"""

TAG_BTN = f"""
QPushButton {{
    background:{C["tag_bg"]}; border:1px solid {C["border"]};
    border-radius:4px; color:{C["accent"]};
    font-size:11px; font-family:"Consolas","Courier New",monospace; padding:3px 8px;
}}
QPushButton:hover{{ background:{C["tag_hover"]}; border-color:{C["accent"]}; }}
"""

WHISPER_REPOS: Dict[str, str] = {
    "tiny":     "Systran/faster-whisper-tiny",
    "base":     "Systran/faster-whisper-base",
    "small":    "Systran/faster-whisper-small",
    "medium":   "Systran/faster-whisper-medium",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
}

WHISPER_SIZES = ["tiny","base","small","medium","large-v2","large-v3"]
WHISPER_SIZE_MB = {"tiny":"~75 MB","base":"~150 MB","small":"~490 MB",
                   "medium":"~1.5 GB","large-v2":"~2.9 GB","large-v3":"~2.9 GB"}
WHISPER_SIZE_MB[MOSS_MODEL_ID] = MOSS_SIZE_MB
WHISPER_SIZE_MB[PARAKEET_MODEL_ID] = PARAKEET_SIZE_MB
WHISPER_SIZE_MB[VIBEVOICE_MODEL_ID] = VIBEVOICE_SIZE_MB
WHISPER_SIZE_MB[COHERE_TRANSCRIBE_2_MODEL_ID] = COHERE_TRANSCRIBE_2_SIZE_MB
WHISPER_LANGS = [
    ("auto","🌐 Auto-detect"),("en","🇬🇧 English"),("pl","🇵🇱 Polish"),
    ("ja","🇯🇵 Japanese"),("zh","🇨🇳 Chinese"),("ko","🇰🇷 Korean"),
    ("de","🇩🇪 German"),("fr","🇫🇷 French"),("es","🇪🇸 Spanish"),
    ("ru","🇷🇺 Russian"),("ar","🇸🇦 Arabic"),("pt","🇧🇷 Portuguese"),
    ("it","🇮🇹 Italian"),("tr","🇹🇷 Turkish"),("nl","🇳🇱 Dutch"),
    ("uk","🇺🇦 Ukrainian"),("sv","🇸🇪 Swedish"),("fi","🇫🇮 Finnish"),
]

TARGET_SR_OPTIONS = [
    (None,  "Keep original sample rate"),
    (8000,  "8 kHz"),
    (16000, "16 kHz"),
    (22000, "22 kHz"),
    (24000, "24 kHz"),
    (32000, "32 kHz"),
    (44100, "44.1 kHz"),
    (48000, "48 kHz"),
]

STATUS_WAITING = "⬜"
STATUS_RUNNING = "🔄"
STATUS_DONE    = "✓"
STATUS_ENHANCED = "✦"
STATUS_ERROR   = "❌"


def _make_fragment_status_icon(kind: str) -> QIcon:
    size = 22
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    fill = QColor("#239B62" if kind == "done" else "#7656D6")
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fill)
    painter.drawEllipse(1, 1, size - 2, size - 2)

    pen = QPen(QColor("#FFFFFF"), 2.3)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    path = QPainterPath()
    if kind == "done":
        path.moveTo(5.5, 11.5)
        path.lineTo(9.0, 15.0)
        path.lineTo(16.5, 7.0)
    else:
        cx = cy = size / 2.0
        outer = 6.0
        inner = 2.65
        for point in range(10):
            radius = outer if point % 2 == 0 else inner
            angle = -math.pi / 2.0 + point * math.pi / 5.0
            x = cx + math.cos(angle) * radius
            y = cy + math.sin(angle) * radius
            if point == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        path.closeSubpath()
    painter.drawPath(path)
    painter.end()
    return QIcon(pixmap)


_FRAGMENT_STATUS_ICONS = None

def get_fragment_status_icon(kind: str) -> QIcon:
    global _FRAGMENT_STATUS_ICONS
    if _FRAGMENT_STATUS_ICONS is None:
        from PyQt6.QtWidgets import QApplication
        if QApplication.instance() is None:
            return QIcon()
        _FRAGMENT_STATUS_ICONS = {
            "done": _make_fragment_status_icon("done"),
            "enhanced": _make_fragment_status_icon("enhanced"),
            "empty": QIcon(),
        }
    return _FRAGMENT_STATUS_ICONS.get(kind, _FRAGMENT_STATUS_ICONS["empty"])

COL_STATUS   = 0
COL_FRAGMENT = 1
COL_SPEAKER  = 2
COL_TIMING   = 3

# ----------------------------------------------------------------------
# Active TTS backends and voice lists
# ----------------------------------------------------------------------

load_active_backend_modules()

_ACTIVE_BACKEND_CLASSES = detect_active_backends()
MODEL_OPTIONS = [
    (cls().model_id, cls().display_name)
    for cls in _ACTIVE_BACKEND_CLASSES
]

SUPERTONIC_VOICES = getattr(get_loaded_module("supertonic_backend"), "SUPERTONIC_VOICES", [])
_piper_voice_options = getattr(get_loaded_module("piper_backend"), "_voice_options", lambda *a, **k: [])

def _fmt(seconds: float) -> str:
    """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    millis = int((secs - int(secs)) * 1000)
    secs_int = int(secs)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs_int:02d},{millis:03d}"
    return f"{minutes:02d}:{secs_int:02d},{millis:03d}"


def _fmt_ms(ms: int) -> str:
    """Format milliseconds as SRT timestamp: HH:MM:SS,mmm"""
    if ms < 0:
        ms = 0
    seconds = ms / 1000.0
    return _fmt(seconds)


def _open_file(path: str) -> None:
    """Open file with default system application"""
    import os
    import subprocess
    import sys
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.run(["open", path], check=True)
    else:
        subprocess.run(["xdg-open", path], check=True)


def _check_ffmpeg() -> bool:
    """Check if ffmpeg is available in PATH"""
    import shutil
    import subprocess
    if shutil.which("ffmpeg") is None:
        return False
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except Exception:
        return False


def _get_wav_duration(path: str) -> Optional[float]:
    """Get duration of WAV file in seconds, or None on error"""
    try:
        import soundfile as sf
        info = sf.info(path)
        return info.duration
    except Exception:
        return None


def _detect_srt_language(text) -> str:
    from utils import _detect_srt_language as detect
    return detect(text)


def _convert_numbers_in_text(text: str, lang: str = "en", options: Optional[Dict[str, bool]] = None) -> str:
    from utils import _convert_numbers_in_text as convert
    return convert(text, lang, options)


def _normalize_text_for_tts(text: str, lang: str = "en") -> str:
    import re
    from utils import _convert_numbers_in_text as convert, _normalize_text_for_tts as normalize
    text = re.sub(r"\s+", " ", text).strip()
    return normalize(convert(text, lang))


def _compute_trim_bounds(audio: np.ndarray, sr: int, aggressiveness: float) -> Tuple[int, int]:
    """
    Compute start and end sample indices for trimming silence.
    aggressiveness: 0.0 = none, 1.0 = aggressive, values beyond 1.0 possible.
    """
    import numpy as np
    if audio is None or len(audio) == 0:
        return 0, len(audio)
    window_ms = 20
    window_samples = int(sr * window_ms / 1000)
    if window_samples < 1:
        window_samples = 1
    n_windows = len(audio) // window_samples
    if n_windows == 0:
        return 0, len(audio)
    rms = np.array([
        np.sqrt(np.mean(audio[i*window_samples:(i+1)*window_samples]**2))
        for i in range(n_windows)
    ])
    threshold = np.mean(rms) * (0.02 + 0.08 * aggressiveness)
    threshold = max(threshold, 1e-6)
    above = np.where(rms > threshold)[0]
    if len(above) == 0:
        return 0, len(audio)
    start_idx = above[0] * window_samples
    end_idx = (above[-1] + 1) * window_samples
    start_idx = max(0, start_idx)
    end_idx = min(len(audio), end_idx)
    return int(start_idx), int(end_idx)


def _trim_silence_wav(path: str, aggressiveness: float) -> Optional[str]:
    """
    Trim silence from WAV file and save as new file with '_trimmed' suffix.
    Returns path to trimmed file or None on error.
    """
    import os
    import tempfile
    import soundfile as sf
    import numpy as np
    try:
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        start, end = _compute_trim_bounds(audio, sr, aggressiveness)
        if start >= end:
            return None
        trimmed = audio[start:end]
        base, ext = os.path.splitext(path)
        out_path = f"{base}_trimmed.wav"
        sf.write(out_path, trimmed, sr, subtype='PCM_16')
        return out_path
    except Exception:
        return None


# Cache of the last used directories per category
_last_dirs_cache: Dict[str, str] = {}
_last_dirs_file = APP_DIR / "last_dirs.json"


def _get_last_dir(category: str) -> str:
    """Get last directory for a category, falls back to str(ROOT_DIR)"""
    import json
    global _last_dirs_cache
    if category not in _last_dirs_cache:
        try:
            if _last_dirs_file.exists():
                with open(_last_dirs_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    _last_dirs_cache.update(data)
        except Exception:
            pass
    return _last_dirs_cache.get(category, str(ROOT_DIR))


def _set_last_dir(category: str, path: str) -> None:
    """Save last directory for a category"""
    import json
    global _last_dirs_cache
    _last_dirs_cache[category] = path
    try:
        with open(_last_dirs_file, 'w', encoding='utf-8') as f:
            json.dump(_last_dirs_cache, f, indent=2)
    except Exception:
        pass
