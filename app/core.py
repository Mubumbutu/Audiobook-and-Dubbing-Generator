# core.py
"""
SRT Lektor/Dubbing Studio - Main Window
"""

import sys
import os
import re
import json
import time
import gc
import shutil
import logging
import tempfile
import subprocess
import traceback
import threading
import hashlib
import warnings
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Callable

import numpy as np
import soundfile as sf
import sounddevice as sd

try:
    import torch
    import torchaudio
    import torchaudio.functional as TAF
    TORCH_AVAILABLE = True
except ImportError as _torch_import_error:
    torch = None
    torchaudio = None
    TAF = None
    TORCH_AVAILABLE = False
    print(f"[WARN] torch/torchaudio not available in this venv: {_torch_import_error}", file=sys.stderr)

from huggingface_hub import snapshot_download

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTextEdit, QPlainTextEdit, QTreeWidget, QTreeWidgetItem,
    QSlider, QSpinBox, QGroupBox, QFileDialog, QProgressBar,
    QScrollArea, QFrame, QSplitter, QStatusBar, QSizePolicy,
    QMessageBox, QComboBox, QCheckBox, QMenu, QTabWidget, QLineEdit,
    QGridLayout, QDialog, QDialogButtonBox, QInputDialog, QDoubleSpinBox, QHeaderView,
    QRadioButton, QStyle, QStyleOptionGroupBox, QToolTip,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QSize, QUrl, QFileSystemWatcher, QEvent, QRect, QLocale
from PyQt6.QtGui import (
    QFont, QColor, QPainter, QIcon, QPixmap,
    QDragEnterEvent, QDropEvent, QKeySequence, QShortcut, QPen, QAction,
    QDesktopServices, QIntValidator, QDoubleValidator,
)

from lingua import LanguageDetectorBuilder

from tts_backends import (
    SynthesisRequest, SynthesisResult,
    detect_active_backends, create_backend,
    load_active_backend_modules, get_loaded_module,
    InferenceError,
)

from config import (
    APP_DIR, ROOT_DIR, WHISPER_DIR, OUTPUTS_DIR, PROC_DIR,
    HF_TOKEN_FILE, MODEL_OPTIONS, C, STYLE, SYNTH_BTN_STYLE, TAG_BTN, _btn,
    WHISPER_REPOS, WHISPER_SIZES, WHISPER_SIZE_MB, WHISPER_LANGS,
    TARGET_SR_OPTIONS,
    STATUS_WAITING, STATUS_RUNNING, STATUS_DONE, STATUS_ERROR,
    COL_STATUS, COL_FRAGMENT, COL_SPEAKER, COL_TIMING,
    _ACTIVE_BACKEND_CLASSES,
    SUPERTONIC_VOICES,
    _piper_voice_options,
    _fmt, _fmt_ms, _open_file, _check_ffmpeg, _get_wav_duration,
    _detect_srt_language, _convert_numbers_in_text, _normalize_text_for_tts,
    _trim_silence_wav, _compute_trim_bounds, _get_last_dir, _set_last_dir,
)

from widgets import (
    CollapsibleSection, FlowLayout, FragmentTreeWidget,
    DropAudioWidget, RefAudioPlayer, VideoAudioPlayer, WaveformWidget,
    SelectionWaveformWidget, TimingIssuesDialog, PlayerBar,
)

from workers import (
    BaseWorker, DownloadModelWorker, LoadModelWorker, TTSWorker,
    GenerateWorker, AudioProcessWorker, LektorExportThread,
    DubbingSpeechExtractWorker, SpeechSuppressWorker, VideoAudioExtractWorker,
    AudioPreprocessor,
)
from asr_backends.whisperx_backend import WhisperBackend
from asr_engines import (
    registered_engines, get_engine,
    ReferenceASRWorker, ASRModelDownloadWorker,
)
from diarize_engines import (
    registered_engines as registered_diarize_engines,
    get_engine as get_diarize_engine,
    DiarizationWorker,
)
from speech_extractor_engines import choose_engine_dialog as choose_speech_extractor_dialog, DEFAULT_ENGINE_ID, DEFAULT_MODEL_ID
from audio_enhancement_engines import (
    AudioEnhancementPanel,
    AudioEnhancementWorker,
    MODEL_REGISTRY,
    _python_for,
    BANDWIDTH_EXTENSION_OPTIONS,
    BANDWIDTH_EXTENSION_SAMPLE_RATES,
)

from audio_utils import (
    load_audio_to_player, toggle_play, start_play, pause_play, stop_play,
    playback_tick, seek_audio, on_play_end, build_audio_undo_state,
    restore_audio_state, delete_selected_audio_segment, mute_selected_audio_segment,
    apply_trim_to_fragment, apply_trim_to_selected, update_trim_preview,
    on_trim_slider_changed,
)

from session_manager import (
    _write_session_to as write_session_to,
    _write_ebook_session_to as write_ebook_session_to,
    _restore_session_data as restore_session_data,
    _restore_ebook_session_data as restore_ebook_session_data,
    _build_session_data as build_session_data,
    _build_ebook_session_data as build_ebook_session_data,
    _auto_session_path as auto_session_path,
    _auto_ebook_session_path as auto_ebook_session_path,
)

from undo_manager import UndoManager
from tabs.srt_tab import SrtTab
from tabs.ebook_tab import EbookTab
from tabs.quick_tts_tab import QuickTTSTab

load_active_backend_modules()
SUPERTONIC_VOICES = getattr(get_loaded_module("supertonic_backend"), "SUPERTONIC_VOICES", [])
_piper_voice_options = getattr(get_loaded_module("piper_backend"), "_voice_options", lambda *a, **k: [])

from input_formats import get_format
from input_formats.srt_format import _ms_to_srt_ts as _ms_to_ts
from input_formats.txt_format import txt_srt_format, txt_ebook_format

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

os.environ.setdefault("TORCH_HOME", str(ROOT_DIR / "models" / "torch_hub"))
OUTPUTS_DIR.mkdir(exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

_ACTIVE_BACKEND_CLASSES = detect_active_backends()

def _active_player_attr(name):
    def getter(self):
        return getattr(self._active_player(), name)

    def setter(self, value):
        setattr(self._active_player(), name, value)

    return property(getter, setter)

def _ctx_attr(name):
    def getter(self):
        ctxs = self.__dict__.get("_ctxs")
        return ctxs[self._ctx_index].get(name) if ctxs else None

    def setter(self, value):
        ctxs = self.__dict__.setdefault("_ctxs", [{}, {}, {}])
        ctxs[self._ctx_index][name] = value

    return property(getter, setter)

class SpeakerGroupBox(QGroupBox):
    """Voice Cloning panel of one speaker; its title ("🎤  <name>") is clickable."""

    title_clicked = pyqtSignal()

    def __init__(self, speaker: str, parent=None):
        super().__init__(f"🎤  {speaker}", parent)
        self.speaker_name = speaker
        self.ctx_index = 0
        self.setMouseTracking(True)

    def set_speaker_name(self, name: str) -> None:
        self.speaker_name = name
        self.setTitle(f"🎤  {name}")

    def _title_rect(self) -> QRect:
        opt = QStyleOptionGroupBox()
        self.initStyleOption(opt)
        rect = self.style().subControlRect(
            QStyle.ComplexControl.CC_GroupBox,
            opt,
            QStyle.SubControl.SC_GroupBoxLabel,
            self,
        )
        if rect.isEmpty():
            width = self.fontMetrics().horizontalAdvance(self.title()) + 24
            rect = QRect(10, 0, width, 22)
        return rect.adjusted(-4, -2, 4, 2)

    def _over_title(self, pos) -> bool:
        return self._title_rect().contains(pos)

    def mouseMoveEvent(self, event):
        if self._over_title(event.position().toPoint()):
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self.unsetCursor()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._over_title(event.position().toPoint())
        ):
            event.accept()
            self.title_clicked.emit()
            return
        super().mousePressEvent(event)

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip:
            if self._over_title(event.pos()):
                QToolTip.showText(event.globalPos(), "Click to rename", self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)


class MainWindow(QMainWindow):
    _audio_data = _active_player_attr("_audio_data")
    _audio_sr = _active_player_attr("_audio_sr")
    _playing = _active_player_attr("_playing")
    _current_fragment_idx = _active_player_attr("_current_fragment_idx")
    _wave_out = _active_player_attr("_wave_out")
    _play_btn = _active_player_attr("_play_btn")
    _stop_btn = _active_player_attr("_stop_btn")
    _time_lbl = _active_player_attr("_time_lbl")
    _ctx_index = 0
    _drop = _ctx_attr("_drop")
    _ref_player = _ctx_attr("_ref_player")
    _ref_text = _ctx_attr("_ref_text")
    _mono_check = _ctx_attr("_mono_check")
    _chk_speech = _ctx_attr("_chk_speech")
    _chk_bit_depth = _ctx_attr("_chk_bit_depth")
    _bit_depth_combo = _ctx_attr("_bit_depth_combo")
    _sr_combo = _ctx_attr("_sr_combo")
    _proc_btn = _ctx_attr("_proc_btn")
    _proc_lbl = _ctx_attr("_proc_lbl")
    _w_size = _ctx_attr("_w_size")
    _w_engine = _ctx_attr("_w_engine")
    _w_lang = _ctx_attr("_w_lang")
    _w_dl_btn = _ctx_attr("_w_dl_btn")
    _w_tr_btn = _ctx_attr("_w_tr_btn")
    _w_status = _ctx_attr("_w_status")
    _whisper_section_widget = _ctx_attr("_whisper_section_widget")
    _voice_single_container = _ctx_attr("_voice_single_container")
    _speakers_container = _ctx_attr("_speakers_container")
    _speakers_lay = _ctx_attr("_speakers_lay")
    _voice_cloning_section = _ctx_attr("_voice_cloning_section")
    _omnivoice_mode_widget = _ctx_attr("_omnivoice_mode_widget")
    _omnivoice_hint_lbl = _ctx_attr("_omnivoice_hint_lbl")
    _instruct_widget = _ctx_attr("_instruct_widget")
    _supertonic_single_hint = _ctx_attr("_supertonic_single_hint")
    _cloning_widget = _ctx_attr("_cloning_widget")
    _voice_mode_combo = _ctx_attr("_voice_mode_combo")
    _instruct_text = _ctx_attr("_instruct_text")
    _ref_audio_info_lbl = _ctx_attr("_ref_audio_info_lbl")
    _whisper_ref_text_label = _ctx_attr("_whisper_ref_text_label")
    _proc_section = _ctx_attr("_proc_section")
    _chk_ref_audio_enhancement = _ctx_attr("_chk_ref_audio_enhancement")
    _ref_audio_enhancement_options = _ctx_attr("_ref_audio_enhancement_options")
    _ref_audio_enhancement_model_combo = _ctx_attr("_ref_audio_enhancement_model_combo")
    _ref_audio_enhancement_info = _ctx_attr("_ref_audio_enhancement_info")
    _ref_audio_enhancement_variant_row = _ctx_attr("_ref_audio_enhancement_variant_row")
    _ref_audio_enhancement_variant_combo = _ctx_attr("_ref_audio_enhancement_variant_combo")
    _ref_audio_enhancement_bwe_row = _ctx_attr("_ref_audio_enhancement_bwe_row")
    _ref_audio_enhancement_bwe_combo = _ctx_attr("_ref_audio_enhancement_bwe_combo")
    _param_widgets = _ctx_attr("_param_widgets")
    _param_row_widgets = _ctx_attr("_param_row_widgets")
    _token_hint_lbl = _ctx_attr("_token_hint_lbl")
    _token_hint_row = _ctx_attr("_token_hint_row")
    _dubbing_mode = _ctx_attr("_dubbing_mode")
    _speaker_list = _ctx_attr("_speaker_list")
    _speaker_voices = _ctx_attr("_speaker_voices")
    _speaker_voices_cache = _ctx_attr("_speaker_voices_cache")

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Audiobook and Dubbing Generator by Mubumbutu")
        self.resize(1440, 960)
        self.setMinimumSize(1280, 820)

        _icon_path = ROOT_DIR / "icon.ico"
        if _icon_path.exists():
            self.setWindowIcon(QIcon(str(_icon_path)))

        self._backend = None
        self._whisper_backend = None
        self._preprocessor = None
        self._w_ref_audio_enhancement = None
        self._ref_audio_enhancement_pending = False
        self._ref_audio_enhancement_model_id = None
        self._ref_audio_enhancement_model_options = {}
        self._ref_audio_enhancement_output_path = None
        self._ref_audio_enhancement_error = None
        self._speaker_ae_job = None
        self._speech_extractor_engine_id = DEFAULT_ENGINE_ID
        self._speech_extractor_model_id = DEFAULT_MODEL_ID
        self._ffmpeg_ok = _check_ffmpeg()

        self._output_dir: str = str(OUTPUTS_DIR)
        self._is_running: bool = False
        self._model_is_loaded: bool = False
        self._backends_cache: Dict = {}
        self._loading_model_ids: set = set()
        self._unloading_model_ids: set = set()
        self._completed_count: int = 0
        self._worker: Optional[TTSWorker] = None
        self._lektor_export_thread: Optional[LektorExportThread] = None
        self._synthesis_source: str = "srt"

        self._video_source_path: Optional[str] = None
        self._audio_undo_stack: list = []
        self._audio_redo_stack: list = []

        self._dubbing_mode: bool = False
        self._dubbing_video_path: Optional[str] = None
        self._hf_token: Optional[str] = None
        self._speaker_list: List[str] = []
        self._speaker_voices: Dict = {}

        self._drop = None
        self._ref_player = None
        self._ref_text = None
        self._mono_check = None
        self._chk_speech = None
        self._chk_bit_depth = None
        self._bit_depth_combo = None
        self._sr_combo = None
        self._proc_btn = None
        self._proc_lbl = None
        self._w_size = None
        self._w_lang = None
        self._w_dl_btn = None
        self._w_tr_btn = None
        self._w_status = None
        self._whisper_section_widget = None
        self._voice_single_container = None
        self._speakers_container = None
        self._speakers_lay = None
        self._voice_cloning_section = None
        self._omnivoice_mode_widget = None
        self._instruct_widget = None
        self._supertonic_single_hint = None
        self._cloning_widget = None
        self._voice_mode_combo = None
        self._instruct_text = None
        self._diarize_section_widget = None
        self._d_engine = None
        self._d_size = None
        self._d_dl_btn = None
        self._d_run_btn = None
        self._d_status = None

        self._file_watcher = QFileSystemWatcher(self)
        self._file_watcher.fileChanged.connect(self._on_audio_file_changed)

        self._build_ui()
        self.setStyleSheet(STYLE)
        self._init_backends()

    # ---------------------------------------------------------------------
    # Initialization
    # ---------------------------------------------------------------------

    def _init_backends(self):
        self._backend = None
        try:
            self._whisper_backend = WhisperBackend(WHISPER_DIR)
            self._preprocessor = AudioPreprocessor(PROC_DIR)
            model_id = (
                self._model_combo.currentData()
                if hasattr(self, "_model_combo")
                else None
            )

            if not model_id:
                self._refresh_tts_model_ui()
                self._dl_model_btn.setVisible(False)
                self._load_btn.setVisible(False)
                self._unload_btn.setVisible(False)
                self._model_lbl.setText("● No compatible TTS backend loaded")
                self._model_lbl.setStyleSheet(
                    f"color:{C['warning']};font-size:11px;background:transparent;border:none;"
                )
                self._model_combo.setEnabled(False)
                self._update_device_label()
                self._set_status(
                    "No TTS backend matches this Python environment. Close the app and select an installed TTS runtime in start.bat.",
                    C["warning"],
                )
                return

            self._backend = self._get_backend(model_id)
            self._refresh_tts_model_ui()
            self._update_device_label()
            active = self._ctx_index
            try:
                for ctx_index in range(3):
                    self._ctx_index = ctx_index
                    self._refresh_context_ui(model_id)
            finally:
                self._ctx_index = active
            self._set_status("Ready — select model and click 'Load model'.")
        except Exception as exc:
            logger.exception("TTS application initialization failed.")
            self._backend = None
            try:
                self._refresh_tts_model_ui()
            except Exception:
                logger.debug("Could not refresh TTS controls after initialization failure.", exc_info=True)
            for widget_name in ("_dl_model_btn", "_load_btn", "_unload_btn"):
                widget = getattr(self, widget_name, None)
                if widget is not None:
                    widget.setEnabled(False)
                    widget.setVisible(False)
            self._model_combo.setEnabled(False)
            self._set_status(f"TTS initialization failed: {exc}", C["error"])
            QMessageBox.critical(
                self,
                "TTS initialization error",
                f"The selected TTS environment could not be initialized:\n{exc}\n\n"
                "Check the installer output and the matching backend module.",
            )

    # ---------------------------------------------------------------------
    # UI Construction
    # ---------------------------------------------------------------------

    def _build_ui(self):
        self.undo_manager = UndoManager(self)

        c = QWidget()
        self.setCentralWidget(c)

        root = QVBoxLayout(c)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        sp = QSplitter(Qt.Orientation.Horizontal)
        sp.setHandleWidth(2)

        sp.addWidget(self._make_left_panel())
        sp.addWidget(self._make_right_panel())

        self.srt_tab.set_shared_widgets(
            self._btn_start,
            self._btn_stop,
            self._synth_progress,
            self._eta_label,
            self._progress,
        )

        self.ebook_tab.set_shared_widgets(
            self._btn_start,
            self._btn_stop,
            self._synth_progress,
            self._eta_label,
            self._progress,
        )

        self.quick_tab.set_shared_widgets(
            self._btn_start,
            self._btn_stop,
            self._synth_progress,
            self._eta_label,
            self._progress,
        )

        sp.setSizes([680, 560])
        root.addWidget(sp, 1)

        root.addWidget(self._make_player_bar())

        QShortcut(QKeySequence("Ctrl+Z"), self).activated.connect(self.undo_manager.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self).activated.connect(self.undo_manager.redo)
        QApplication.instance().installEventFilter(self)

        self._status_bar = QStatusBar()
        self._status_lbl = QLabel("…")
        self._device_lbl = QLabel()

        self._status_bar.addWidget(self._status_lbl, 1)
        self._status_bar.addPermanentWidget(self._device_lbl)

        self.setStatusBar(self._status_bar)

    def _make_left_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 14, 7, 14)
        lay.setSpacing(8)

        self._tabs = QTabWidget()
        self._tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #333333;
                border-radius: 0 3px 3px 3px;
                background: #252525;
            }
            QTabBar::tab {
                background: #1e1e1e;
                border: 1px solid #333333;
                border-bottom: none;
                border-top-left-radius: 3px;
                border-top-right-radius: 3px;
                color: #777777;
                padding: 5px 14px;
                font-size: 12px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background: #252525;
                color: #cccccc;
                border-color: #444444;
            }
            QTabBar::tab:hover {
                background: #2a2a2a;
                color: #aaaaaa;
            }
        """)
        self._tabs.tabBar().setStyleSheet("""
            QTabBar::tab {
                background: #1e1e1e;
                border: 1px solid #333333;
                border-bottom: none;
                border-top-left-radius: 3px;
                border-top-right-radius: 3px;
                color: #777777;
                padding: 5px 14px;
                font-size: 12px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background: #252525;
                color: #cccccc;
                border-color: #444444;
            }
            QTabBar::tab:hover {
                background: #2a2a2a;
                color: #aaaaaa;
            }
        """)

        self.srt_tab = SrtTab(self)
        self.ebook_tab = EbookTab(self)
        self.quick_tab = QuickTTSTab(self)

        self._tabs.addTab(self.srt_tab.get_widget(), "📄  Video Fragments")
        self._tabs.addTab(self.ebook_tab.get_widget(), "📚  Ebook Fragments")
        self._tabs.addTab(self.quick_tab.get_widget(), "⚡  Quick TTS")

        self._tabs.currentChanged.connect(self._on_tab_changed)
        lay.addWidget(self._tabs, 1)
        return w

    def _make_right_panel(self) -> QWidget:
        outer = QWidget()
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(7, 14, 14, 14)
        lay.setSpacing(10)
        lay.setAlignment(Qt.AlignmentFlag.AlignTop)

        model_section = CollapsibleSection("🤖 Model", C["accent"])
        model_container = QWidget()
        model_container.setStyleSheet("background: transparent;")
        model_lay = QVBoxLayout(model_container)
        model_lay.setContentsMargins(0, 0, 0, 0)
        model_lay.setSpacing(8)

        env_name = Path(os.environ.get("VIRTUAL_ENV") or sys.prefix).name
        runtime_lbl = QLabel(f"Active TTS environment: {env_name}")
        runtime_lbl.setStyleSheet(f"color:{C['text3']};font-size:10px;background:transparent;border:none;")
        model_lay.addWidget(runtime_lbl)

        model_row = QHBoxLayout()
        model_row.setSpacing(6)
        self._model_combo = QComboBox()
        self._model_combo.setToolTip(
            "Select a model provided by the TTS backend selected in start.bat"
        )

        available_model_ids = set()
        for backend_cls in _ACTIVE_BACKEND_CLASSES:
            try:
                backend_model_id = object.__new__(backend_cls).model_id
            except Exception:
                logger.exception(
                    "Could not read model_id from TTS backend class %s",
                    getattr(backend_cls, "__name__", backend_cls),
                )
                continue
            if backend_model_id:
                available_model_ids.add(str(backend_model_id))

        available_options = [
            (mid, name)
            for mid, name in MODEL_OPTIONS
            if str(mid) in available_model_ids
        ]
        self._available_model_options = available_options

        if available_options:
            for mid, name in available_options:
                self._model_combo.addItem(name, mid)
        else:
            self._model_combo.addItem("No compatible TTS backend loaded", None)
            self._model_combo.setEnabled(False)

        self._model_combo.currentIndexChanged.connect(self._on_model_changed)
        model_row.addWidget(self._model_combo, 1)
        model_lay.addLayout(model_row)

        if not available_options:
            detail = ""
            try:
                from tts_backends import get_backend_load_errors
                detail = next(iter(get_backend_load_errors().values()), "")
            except Exception:
                logger.debug("Could not retrieve TTS backend loading diagnostics.", exc_info=True)
            hint_text = (
                f"No TTS model is registered for the active environment '{env_name}'.\n"
                "Run install.bat → Install TTS and launch the app with start.bat."
            )
            if detail:
                hint_text += f"\nBackend loading detail: {detail[:350]}"
            hint = QLabel(hint_text)
            hint.setWordWrap(True)
            hint.setStyleSheet(
                f"color:{C['warning']};font-size:10px;background:transparent;border:none;"
            )
            model_lay.addWidget(hint)

        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self._model_lbl = QLabel("● Model not downloaded")
        self._model_lbl.setStyleSheet(f"color:{C['warning']};font-size:11px;")
        self._dl_model_btn = QPushButton("⬇ Download model")
        self._dl_model_btn.setToolTip("Download the selected model to your device")
        self._dl_model_btn.setStyleSheet(_btn(C["accent"]))
        self._dl_model_btn.setFixedHeight(28)
        self._dl_model_btn.clicked.connect(self._start_model_download)
        self._load_btn = QPushButton("⚡ Load model")
        self._load_btn.setToolTip("Load the downloaded model into VRAM for synthesis")
        self._load_btn.setStyleSheet(_btn(C["accent"]))
        self._load_btn.setFixedHeight(28)
        self._load_btn.clicked.connect(self._load_tts_model)
        self._unload_btn = QPushButton("🗑 Unload")
        self._unload_btn.setToolTip("Unload the model from memory to free VRAM")
        self._unload_btn.setStyleSheet(_btn(C["error"]))
        self._unload_btn.setFixedHeight(28)
        self._unload_btn.setVisible(False)
        self._unload_btn.clicked.connect(self._unload_tts_model)
        status_row.addWidget(self._model_lbl)
        status_row.addStretch()
        status_row.addWidget(self._dl_model_btn)
        status_row.addWidget(self._load_btn)
        status_row.addWidget(self._unload_btn)
        model_lay.addLayout(status_row)
        model_section.add_widget(model_container)
        model_section.expand()
        lay.addWidget(model_section)
        self._model_section = model_section

        self._ctx_sections = []
        for ctx_index in range(3):
            self._ctx_index = ctx_index
            self._init_context_state()
            voice_section = self._build_voice_section()
            params_section = self._build_params_section()
            lay.addWidget(voice_section)
            lay.addWidget(params_section)
            self._ctx_sections.append((voice_section, params_section))
        self._ctx_index = 0

        self._audio_enhancement_panel = AudioEnhancementPanel(self)
        lay.addWidget(self._audio_enhancement_panel.section)

        self._lektor_section = CollapsibleSection("🎬 Lektor Export", C["accent"])
        self._lektor_section.add_widget(self.srt_tab.build_lektor_controls())
        lay.addWidget(self._lektor_section)

        self._video_preview_widget = self.srt_tab.build_video_preview_section()
        lay.addWidget(self._video_preview_widget)

        self._audiobook_section = CollapsibleSection("🎧 Audiobook Export", C["accent"])
        self._audiobook_section.add_widget(self.ebook_tab._build_audiobook_section())
        lay.addWidget(self._audiobook_section)
        self._audiobook_section.setVisible(False)

        lay.addStretch()
        scroll.setWidget(content)
        outer_lay.addWidget(scroll, 1)
        outer_lay.addWidget(self._make_synth_bar())
        self._on_tab_changed(self._tabs.currentIndex())
        return outer

    def _init_context_state(self):
        self._dubbing_mode = False
        self._speaker_list = []
        self._speaker_voices = {}
        self._speaker_voices_cache = {}

    def _build_voice_section(self) -> CollapsibleSection:
        voice_section = CollapsibleSection("🎙 Voice cloning", C["accent"])
        self._voice_single_container = QWidget()
        self._voice_single_container.setStyleSheet("background: transparent;")
        single_lay = QVBoxLayout(self._voice_single_container)
        single_lay.setContentsMargins(0, 0, 0, 0)
        single_lay.setSpacing(6)

        self._omnivoice_mode_widget = QWidget()
        self._omnivoice_mode_widget.setStyleSheet("background: transparent;")
        ov_lay = QVBoxLayout(self._omnivoice_mode_widget)
        ov_lay.setContentsMargins(0, 0, 0, 4)
        ov_lay.setSpacing(6)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        mode_lbl = QLabel("Voice mode:")
        mode_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        mode_lbl.setFixedWidth(76)
        self._voice_mode_combo = QComboBox()
        self._voice_mode_combo.addItem("🎤  Voice Cloning", "cloning")
        self._voice_mode_combo.addItem("🎨  Voice Design", "design")
        self._voice_mode_combo.addItem("🎲  Auto Voice", "auto")
        self._voice_mode_combo.setToolTip(
            "Voice Cloning: clone from reference WAV\n"
            "Voice Design: describe voice attributes in text\n"
            "Auto Voice: let the model pick its own voice"
        )
        self._voice_mode_combo.currentIndexChanged.connect(self._on_voice_mode_changed)
        mode_row.addWidget(mode_lbl)
        mode_row.addWidget(self._voice_mode_combo, 1)
        ov_lay.addLayout(mode_row)
        self._omnivoice_hint_lbl = QLabel("")
        self._omnivoice_hint_lbl.setStyleSheet(
            f"color:{C['text3']};font-size:10px;font-style:italic;"
        )
        self._omnivoice_hint_lbl.setWordWrap(True)
        ov_lay.addWidget(self._omnivoice_hint_lbl)
        self._instruct_widget = QWidget()
        self._instruct_widget.setStyleSheet("background: transparent;")
        instruct_lay_v = QVBoxLayout(self._instruct_widget)
        instruct_lay_v.setContentsMargins(0, 0, 0, 0)
        instruct_lay_v.setSpacing(4)
        instruct_lbl = QLabel("Voice attributes:")
        instruct_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        self._instruct_text = QPlainTextEdit()
        self._instruct_text.setPlaceholderText(
            "e.g. female, low pitch, British accent, whisper"
        )
        self._instruct_text.setFixedHeight(52)
        self._instruct_text.setFont(QFont("Segoe UI", 12))
        self._instruct_text.setToolTip(
            "Describe desired voice: gender, age, pitch, accent, style…\n"
            "Example: 'male, elderly, low pitch, American accent'"
        )
        instruct_lay_v.addWidget(instruct_lbl)
        instruct_lay_v.addWidget(self._instruct_text)
        ov_lay.addWidget(self._instruct_widget)
        self._instruct_widget.setVisible(False)
        self._omnivoice_mode_widget.setVisible(False)
        single_lay.addWidget(self._omnivoice_mode_widget)
        self._supertonic_single_hint = QLabel(
            "Select voice in ⚙️ Generation Parameters below.\n"
            "In dubbing mode each speaker gets its own voice."
        )
        self._supertonic_single_hint.setStyleSheet(
            f"color:{C['text3']};font-size:10px;font-style:italic;"
        )
        self._supertonic_single_hint.setWordWrap(True)
        self._supertonic_single_hint.setVisible(False)
        single_lay.addWidget(self._supertonic_single_hint)

        self._cloning_widget = QWidget()
        self._cloning_widget.setStyleSheet("background: transparent;")
        cloning_lay = QVBoxLayout(self._cloning_widget)
        cloning_lay.setContentsMargins(0, 0, 0, 0)
        cloning_lay.setSpacing(6)
        self._drop = DropAudioWidget()
        self._drop.setToolTip(
            "Drag and drop your reference audio file here (WAV, MP3, etc.)\n"
            "Recommended: 3–15 seconds of clean speech"
        )
        self._drop.file_dropped.connect(self._on_ref_dropped)
        cloning_lay.addWidget(self._drop)
        self._ref_player = RefAudioPlayer()
        self._ref_player.setToolTip("Playback controls for the loaded reference audio")
        cloning_lay.addWidget(self._ref_player)
        bar = QHBoxLayout()
        bar.setSpacing(6)
        clear_btn = QPushButton("✕ Remove reference")
        clear_btn.setToolTip("Remove the current reference audio")
        clear_btn.setFixedHeight(28)
        clear_btn.clicked.connect(self._clear_ref)
        bar.addWidget(clear_btn)
        bar.addStretch()
        cloning_lay.addLayout(bar)
        self._ref_audio_info_lbl = QLabel("")
        self._ref_audio_info_lbl.setStyleSheet(
            f"color:{C['text2']};font-size:11px;font-style:italic;"
        )
        cloning_lay.addWidget(self._ref_audio_info_lbl)
        self._whisper_ref_text_label = QLabel("Reference audio transcription:")
        self._whisper_ref_text_label.setStyleSheet(
            f"color:{C['text2']};font-size:11px;"
        )
        self._ref_text = QPlainTextEdit()
        self._ref_text.setToolTip("Edit or paste the transcription of the reference audio")
        self._ref_text.setPlaceholderText(
            "Enter or generate transcription of the reference audio…"
        )
        self._ref_text.setFixedHeight(68)
        self._ref_text.setFont(QFont("Segoe UI", 12))
        cloning_lay.addWidget(self._whisper_ref_text_label)
        cloning_lay.addWidget(self._ref_text)
        self._proc_section = CollapsibleSection("🔧 Prepare reference audio", C["accent"])
        hint = QLabel(
            "Converts audio to optimal format for voice cloning. "
            "DBS-TIGER-DnR isolates speech from background music and effects."
        )
        hint.setStyleSheet(f"color:{C['text3']};font-size:10px;")
        hint.setWordWrap(True)
        self._proc_section.add_widget(hint)
        self._mono_check = QCheckBox("Convert to mono")
        self._mono_check.setToolTip("Convert reference audio to single (mono) channel")
        self._mono_check.setChecked(False)
        self._proc_section.add_widget(self._mono_check)
        self._chk_speech = QCheckBox("Speech isolation")
        self._chk_speech.setChecked(False)
        self._chk_speech.setToolTip(
            "Removes music and background effects, keeps only voice."
        )
        self._chk_speech.toggled.connect(self._on_speech_toggled)
        self._proc_section.add_widget(self._chk_speech)

        self._chk_ref_audio_enhancement = QCheckBox("Audio Enhancement")
        self._chk_ref_audio_enhancement.setToolTip(
            "Enhance the reference recording with one of the installed speech restoration models. "
            "The selected model runs after the other preparation options."
        )
        self._chk_ref_audio_enhancement.setChecked(False)
        self._chk_ref_audio_enhancement.toggled.connect(
            self._on_ref_audio_enhancement_toggled
        )
        self._proc_section.add_widget(self._chk_ref_audio_enhancement)

        self._ref_audio_enhancement_options = QWidget()
        self._ref_audio_enhancement_options.setStyleSheet("background: transparent;")
        ref_ae_layout = QVBoxLayout(self._ref_audio_enhancement_options)
        ref_ae_layout.setContentsMargins(14, 0, 0, 4)
        ref_ae_layout.setSpacing(5)

        ref_ae_model_row = QHBoxLayout()
        ref_ae_model_row.setSpacing(6)
        ref_ae_model_label = QLabel("Model:")
        ref_ae_model_label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        ref_ae_model_label.setFixedWidth(72)
        self._ref_audio_enhancement_model_combo = QComboBox()
        self._ref_audio_enhancement_model_combo.setToolTip(
            "Select the speech enhancement model used for this reference recording."
        )
        for model_id, model_spec in MODEL_REGISTRY.items():
            self._ref_audio_enhancement_model_combo.addItem(
                model_spec["label"], model_id
            )
        self._ref_audio_enhancement_model_combo.currentIndexChanged.connect(
            self._update_ref_audio_enhancement_ui
        )
        ref_ae_model_row.addWidget(ref_ae_model_label)
        ref_ae_model_row.addWidget(self._ref_audio_enhancement_model_combo, 1)
        ref_ae_layout.addLayout(ref_ae_model_row)

        self._ref_audio_enhancement_variant_row = QWidget()
        variant_layout = QHBoxLayout(self._ref_audio_enhancement_variant_row)
        variant_layout.setContentsMargins(0, 0, 0, 0)
        variant_layout.setSpacing(6)
        variant_label = QLabel("Sidon precision:")
        variant_label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        variant_label.setFixedWidth(92)
        self._ref_audio_enhancement_variant_combo = QComboBox()
        self._ref_audio_enhancement_variant_combo.addItem("Choose variant...", "")
        self._ref_audio_enhancement_variant_combo.addItem(
            "Q8_0 — highest fidelity (320 MiB)", "q8_0"
        )
        self._ref_audio_enhancement_variant_combo.addItem(
            "Q6_K — balanced (281 MiB)", "q6_k"
        )
        self._ref_audio_enhancement_variant_combo.addItem(
            "Q4_K — smallest (240 MiB)", "q4_k"
        )
        self._ref_audio_enhancement_variant_combo.addItem(
            "F16 — reference precision (470 MiB)", "f16"
        )
        self._ref_audio_enhancement_variant_combo.setToolTip(
            "Choose the Sidon GGUF file. Only the selected variant is downloaded on first use."
        )
        variant_layout.addWidget(variant_label)
        variant_layout.addWidget(self._ref_audio_enhancement_variant_combo, 1)
        ref_ae_layout.addWidget(self._ref_audio_enhancement_variant_row)
        self._ref_audio_enhancement_variant_row.setVisible(False)
        self._ref_audio_enhancement_bwe_row = QWidget()
        bwe_layout = QHBoxLayout(self._ref_audio_enhancement_bwe_row)
        bwe_layout.setContentsMargins(0, 0, 0, 0)
        bwe_layout.setSpacing(6)

        bwe_label = QLabel("Bandwidth extension:")
        bwe_label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        bwe_label.setFixedWidth(112)

        self._ref_audio_enhancement_bwe_combo = QComboBox()

        for label, sample_rate in BANDWIDTH_EXTENSION_OPTIONS:
            self._ref_audio_enhancement_bwe_combo.addItem(
                label,
                sample_rate,
            )

        self._ref_audio_enhancement_bwe_combo.setToolTip(
            "Select the sample rate used by supported NVIDIA RE-USE models. "
            "The enhanced reference audio is saved at the selected rate."
        )

        bwe_layout.addWidget(bwe_label)
        bwe_layout.addWidget(self._ref_audio_enhancement_bwe_combo, 1)

        ref_ae_layout.addWidget(self._ref_audio_enhancement_bwe_row)
        self._ref_audio_enhancement_bwe_row.setVisible(False)

        self._ref_audio_enhancement_info = QLabel("")
        self._ref_audio_enhancement_info.setWordWrap(True)
        self._ref_audio_enhancement_info.setStyleSheet(
            f"color:{C['text3']};font-size:10px;"
        )
        ref_ae_layout.addWidget(self._ref_audio_enhancement_info)
        self._proc_section.add_widget(self._ref_audio_enhancement_options)
        self._ref_audio_enhancement_options.setVisible(False)
        self._update_ref_audio_enhancement_ui()

        bd_row = QHBoxLayout()
        bd_row.setSpacing(8)
        self._chk_bit_depth = QCheckBox("Output bit depth:")
        self._chk_bit_depth.setToolTip(
            "Set a specific bit depth for the processed audio output"
        )
        self._chk_bit_depth.setChecked(False)
        self._bit_depth_combo = QComboBox()
        self._bit_depth_combo.setToolTip(
            "Choose the output bit depth for the processed reference audio"
        )
        self._bit_depth_combo.addItem("16-bit", "PCM_16")
        self._bit_depth_combo.addItem("24-bit", "PCM_24")
        self._bit_depth_combo.addItem("32-bit float", "FLOAT")
        self._bit_depth_combo.setCurrentIndex(0)
        self._bit_depth_combo.setEnabled(False)
        bit_depth_combo = self._bit_depth_combo
        self._chk_bit_depth.toggled.connect(
            lambda checked, _combo=bit_depth_combo: _combo.setEnabled(checked)
        )
        bd_row.addWidget(self._chk_bit_depth)
        bd_row.addWidget(self._bit_depth_combo)
        bd_row.addStretch()
        self._proc_section.add_layout(bd_row)
        sr_row = QHBoxLayout()
        sr_row.setSpacing(6)
        sr_lbl = QLabel("Sample rate:")
        sr_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        self._sr_combo = QComboBox()
        self._sr_combo.setToolTip(
            "Select the target sample rate for the processed audio"
        )
        for val, name in TARGET_SR_OPTIONS:
            self._sr_combo.addItem(name, val)
        self._sr_combo.setCurrentIndex(0)
        sr_row.addWidget(sr_lbl)
        sr_row.addWidget(self._sr_combo)
        sr_row.addStretch()
        self._proc_section.add_layout(sr_row)
        self._proc_btn = QPushButton("🔧 Process audio")
        self._proc_btn.setToolTip(
            "Process the reference audio with the selected options"
        )
        self._proc_btn.setStyleSheet(_btn(C["accent"]))
        self._proc_btn.setEnabled(False)
        self._proc_btn.clicked.connect(self._process_audio)
        self._proc_section.add_widget(self._proc_btn)
        self._proc_lbl = QLabel("")
        self._proc_lbl.setStyleSheet(
            f"color:{C['text3']};font-size:10px;font-style:italic;"
        )
        self._proc_lbl.setWordWrap(True)
        self._proc_section.add_widget(self._proc_lbl)
        cloning_lay.addWidget(self._proc_section)

        whisper_section = CollapsibleSection(
            "🎤 Automatic transcription — ASR", C["accent"]
        )
        self._whisper_section_widget = whisper_section

        er = QHBoxLayout()
        er.setSpacing(6)
        el = QLabel("Engine:")
        el.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        el.setFixedWidth(44)
        self._w_engine = QComboBox()
        self._w_engine.setToolTip(
            "Select the ASR engine used for reference audio transcription"
        )
        for eng in registered_engines():
            self._w_engine.addItem(eng.display_name, eng.engine_id)
        _idx = self._w_engine.findData("whisperx")
        if _idx >= 0:
            self._w_engine.setCurrentIndex(_idx)
        self._w_engine.currentIndexChanged.connect(self._on_asr_engine_changed)
        er.addWidget(el)
        er.addWidget(self._w_engine, 1)
        whisper_section.add_layout(er)

        mr = QHBoxLayout()
        mr.setSpacing(6)
        ml = QLabel("Model:")
        ml.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        ml.setFixedWidth(44)
        self._w_size = QComboBox()
        self._w_size.setToolTip(
            "Select the ASR model "
            "(larger models are more accurate but need more memory)"
        )
        self._populate_asr_model_combo(self._w_size, self._current_asr_engine())
        self._w_size.currentIndexChanged.connect(self._refresh_whisper_ui)
        ll = QLabel("Language:")
        ll.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        ll.setFixedWidth(56)
        self._w_lang = QComboBox()
        self._w_lang.setToolTip(
            "Language of the audio (or auto-detect) for better transcription accuracy"
        )
        for code, name in WHISPER_LANGS:
            self._w_lang.addItem(name, code)
        mr.addWidget(ml)
        mr.addWidget(self._w_size)
        mr.addSpacing(4)
        mr.addWidget(ll)
        mr.addWidget(self._w_lang)
        whisper_section.add_layout(mr)
        wr = QHBoxLayout()
        wr.setSpacing(6)
        self._w_dl_btn = QPushButton("⬇ Download model")
        self._w_dl_btn.setToolTip("Download the selected ASR model")
        self._w_dl_btn.setStyleSheet(_btn(C["accent"]))
        self._w_dl_btn.clicked.connect(self._start_whisper_download)
        self._w_tr_btn = QPushButton("🎤 Transcribe")
        self._w_tr_btn.setToolTip("Transcribe the reference audio using the selected ASR engine")
        self._w_tr_btn.setStyleSheet(_btn(C["accent"]))
        self._w_tr_btn.setEnabled(False)
        self._w_tr_btn.clicked.connect(self._transcribe)
        wr.addWidget(self._w_dl_btn)
        wr.addWidget(self._w_tr_btn)
        wr.addStretch()
        whisper_section.add_layout(wr)
        self._w_status = QLabel("")
        self._w_status.setStyleSheet(
            f"color:{C['text3']};font-size:10px;font-style:italic;"
        )
        whisper_section.add_widget(self._w_status)
        cloning_lay.addWidget(whisper_section)

        single_lay.addWidget(self._cloning_widget)

        voice_section.add_widget(self._voice_single_container)
        self._speakers_container = QWidget()
        self._speakers_container.setStyleSheet("background: transparent;")
        self._speakers_lay = QVBoxLayout(self._speakers_container)
        self._speakers_lay.setContentsMargins(0, 0, 0, 0)
        self._speakers_lay.setSpacing(10)
        self._speakers_container.setVisible(False)
        voice_section.add_widget(self._speakers_container)
        self._voice_cloning_section = voice_section
        return voice_section

    def _build_params_section(self) -> CollapsibleSection:
        params_section = CollapsibleSection("⚙️ Generation parameters", C["accent"])
        params_inner = QWidget()
        params_inner_lay = QVBoxLayout(params_inner)
        params_inner_lay.setContentsMargins(0, 0, 0, 0)
        params_inner_lay.setSpacing(6)
        params_inner_lay.addWidget(self._make_params_grid())
        rb = QPushButton("↺ Reset to defaults")
        rb.setToolTip("Reset all generation parameters to their default values")
        rb.clicked.connect(self._reset_params)
        params_inner_lay.addWidget(rb)
        params_section.add_widget(params_inner)
        return params_section

    def _refresh_context_ui(self, model_id: str):
        self._refresh_whisper_ui()
        self._update_params_visibility(model_id)
        self._update_whisper_visibility()
        self._update_voice_section_for_model(model_id)
        self._update_ref_text_visibility_for_model(model_id)

    def _ctx_call(self, index: int, fn, *args):
        previous = self._ctx_index
        self._ctx_index = index
        try:
            return fn(*args)
        finally:
            self._ctx_index = previous

    def _switch_tab(self, index: int) -> bool:
        if self._tabs.currentIndex() != index:
            self._tabs.setCurrentIndex(index)
        return self._ctx_index == index

    def _reference_workers_busy(self) -> bool:
        for name in ("_w_proc", "_w_tr", "_w_ref_audio_enhancement"):
            worker = getattr(self, name, None)
            try:
                if worker is not None and worker.isRunning():
                    return True
            except RuntimeError:
                pass
        return False

    def _on_tab_changed(self, index: int):
        current = self._ctx_index
        if index != current and self._reference_workers_busy():
            QTimer.singleShot(0, lambda: self._tabs.setCurrentIndex(current))
            self._set_status(
                "Wait for the running audio processing or transcription to finish before switching tabs.",
                C["warning"],
            )
            return

        self._ctx_index = index
        for i, (voice_section, params_section) in enumerate(self._ctx_sections):
            voice_section.setVisible(i == index)
            params_section.setVisible(i == index)
        self._audio_enhancement_panel.section.setVisible(index in (0, 1))
        if self._backend is not None:
            self._refresh_context_ui(self._model_combo.currentData())

        is_ebook = index == 1
        is_quick = index == 2
        self._btn_start.setVisible(not is_quick)
        self._btn_stop.setVisible(not is_quick)
        self._retry_container.setVisible(index == 0)
        self._lektor_section.setVisible(not is_quick and not is_ebook)
        self.srt_tab.set_lektor_tab_active(not is_quick and not is_ebook)
        self._audiobook_section.setVisible(is_ebook)
        self._sync_player_bars()
        self._update_action_buttons()

    def _active_player(self):
        return self._players[self._tabs.currentIndex()]

    def _sync_player_bars(self):
        if not hasattr(self, "_players"):
            return
        index = self._tabs.currentIndex()
        for i, bar in enumerate(self._players):
            if i != index:
                bar.pause_all()
            bar.setVisible(i == index)

    def _make_synth_bar(self) -> QWidget:
        w = QWidget()
        w.setObjectName("synthBar")
        w.setStyleSheet(
            f"QWidget#synthBar {{ background:{C['surface']};"
            f"border-top:1px solid {C['border']}; }}"
            f"QLabel {{ background:transparent; border:none; }}"
            f"QCheckBox {{ background:transparent; border:none; }}"
            "QWidget#retryContainer, QWidget#retryOptions "
            "{ background:transparent; border:none; }"
        )
        lay = QHBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)

        self._btn_start = QPushButton("▶  Start synthesis")
        self._btn_start.setStyleSheet(SYNTH_BTN_STYLE)
        self._btn_start.setMinimumWidth(160)
        self._btn_start.setEnabled(False)
        self._btn_start.clicked.connect(self._start_synthesis)

        self._retry_check = QCheckBox("Retry until it fits")
        self._retry_check.setToolTip(
            "When enabled, a fragment whose generated audio is longer than its "
            "subtitle slot (timing not green) is generated again, up to the "
            "chosen number of retries, until it fits.\n"
            "The shortest result is kept. The next fragment is generated only "
            "after the current one fits or the retries run out.\n"
            "Applies to the SRT tab only."
        )

        self._retry_label = QLabel("Max retries:")

        retry_input_style = (
            f"QLineEdit {{ color:{C['accent']}; background:transparent; "
            f"border:1px solid {C['border']}; border-radius:3px; "
            f"padding:1px 3px; font-size:11px; }}"
            f"QLineEdit:focus {{ border-color:{C['accent']}; }}"
        )

        self._retry_spin = QLineEdit("5")
        self._retry_spin.setValidator(QIntValidator(1, 50, self._retry_spin))
        self._retry_spin.setMaxLength(2)
        self._retry_spin.setFixedWidth(56)
        self._retry_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._retry_spin.setStyleSheet(retry_input_style)
        self._retry_spin.setToolTip(
            "Maximum number of additional attempts per fragment.\n"
            "Total attempts = retries + 1. More retries can take much longer."
        )

        self._retry_tol_label = QLabel("Tolerance:")

        self._retry_tol_spin = QLineEdit("0.0")
        tol_validator = QDoubleValidator(
            0.0, 60.0, 1, self._retry_tol_spin
        )
        tol_validator.setNotation(
            QDoubleValidator.Notation.StandardNotation
        )
        tol_validator.setLocale(QLocale.c())
        self._retry_tol_spin.setValidator(tol_validator)
        self._retry_tol_spin.setMaxLength(4)
        self._retry_tol_spin.setFixedWidth(64)
        self._retry_tol_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._retry_tol_spin.setStyleSheet(retry_input_style)
        self._retry_tol_spin.setToolTip(
            "Accepted overflow in seconds, as shown in the Timing column, e.g. (+0.3s).\n"
            "If the generated audio exceeds its slot by no more than this value, "
            "the fragment is accepted (it may stay yellow) and synthesis moves on "
            "to the next fragment.\n"
            "0.0 s = inactive (audio must fit the slot exactly)."
        )

        self._retry_tol_unit = QLabel("s")

        self._retry_options = QWidget()
        self._retry_options.setObjectName("retryOptions")
        opt_lay = QHBoxLayout(self._retry_options)
        opt_lay.setContentsMargins(0, 0, 0, 0)
        opt_lay.setSpacing(4)
        opt_lay.addWidget(self._retry_label)
        opt_lay.addWidget(self._retry_spin)
        opt_lay.addSpacing(6)
        opt_lay.addWidget(self._retry_tol_label)
        opt_lay.addWidget(self._retry_tol_spin)
        opt_lay.addWidget(self._retry_tol_unit)
        self._retry_options.setVisible(False)

        self._retry_container = QWidget()
        self._retry_container.setObjectName("retryContainer")
        retry_lay = QHBoxLayout(self._retry_container)
        retry_lay.setContentsMargins(0, 0, 0, 0)
        retry_lay.setSpacing(8)
        retry_lay.addWidget(self._retry_check)
        retry_lay.addWidget(self._retry_options)
        retry_lay.addStretch()
        self._retry_check.toggled.connect(self._retry_options.setVisible)

        start_col = QVBoxLayout()
        start_col.setContentsMargins(0, 0, 0, 0)
        start_col.setSpacing(4)
        start_col.addWidget(self._btn_start)
        start_col.addWidget(self._retry_container)

        self._btn_stop = QPushButton("⏹  Stop")
        self._btn_stop.setStyleSheet(_btn(C["warning"]))
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._stop_synthesis)

        self._synth_progress = QProgressBar()
        self._synth_progress.setFixedHeight(6)
        self._synth_progress.setTextVisible(False)
        self._synth_progress.setVisible(False)

        self._eta_label = QLabel()
        self._eta_label.setStyleSheet(
            f"color:{C['text2']};font-size:11px;min-width:110px;"
        )
        self._eta_label.setVisible(False)

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setFixedHeight(6)
        self._progress.setTextVisible(False)
        self._progress.setVisible(False)

        lay.addLayout(start_col)
        lay.addWidget(self._btn_stop, 0, Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self._synth_progress, 1)
        lay.addWidget(self._eta_label)
        lay.addWidget(self._progress, 1)
        lay.addStretch()
        return w

    # ---------------------------------------------------------------------
    # Parameters Grid
    # ---------------------------------------------------------------------

    def _make_params_grid(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self._param_widgets: Dict[str, QWidget] = {}
        self._param_row_widgets: Dict[str, QWidget] = {}

        seen_keys: Dict[str, Dict] = {}
        for cls in _ACTIVE_BACKEND_CLASSES:
            sentinel = object.__new__(cls)
            try:
                params = sentinel.generation_params
            except Exception:
                continue
            for p in params:
                if p["key"] not in seen_keys:
                    seen_keys[p["key"]] = p

        for key, p in seen_keys.items():
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(8)

            lbl = QLabel(p["label"])
            lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
            lbl.setFixedWidth(140)
            if p.get("tip"):
                lbl.setToolTip(p["tip"])
            row_l.addWidget(lbl)

            if p["type"] == "slider":
                sl = QSlider(Qt.Orientation.Horizontal)
                sl.setRange(int(p["min"] * 100), int(p["max"] * 100))
                sl.setValue(int(p["default"] * 100))
                if p.get("tip"):
                    sl.setToolTip(p["tip"])
                vl = QLabel(f"{p['default']:.2f}")
                vl.setFixedWidth(38)
                vl.setStyleSheet(
                    f"color:{C['accent']};font-size:11px;font-family:'Consolas';"
                )
                sl.valueChanged.connect(lambda v, _vl=vl: _vl.setText(f"{v / 100:.2f}"))
                row_l.addWidget(sl, 1)
                row_l.addWidget(vl)
                self._param_widgets[key] = sl
            elif p["type"] == "combo":
                cb = QComboBox()
                for val, label in p["options"]:
                    cb.addItem(label, val)
                default_idx = next(
                    (i for i, (v, _) in enumerate(p["options"]) if v == p["default"]),
                    0,
                )
                cb.setCurrentIndex(default_idx)
                if p.get("tip"):
                    cb.setToolTip(p["tip"])
                row_l.addWidget(cb, 1)
                self._param_widgets[key] = cb
            elif p["type"] == "text":
                te = QPlainTextEdit()
                te.setPlainText(p.get("default", ""))
                te.setFixedHeight(52)
                te.setFont(QFont("Segoe UI", 11))
                if p.get("tip"):
                    te.setToolTip(p["tip"])
                row_l.addWidget(te, 1)
                self._param_widgets[key] = te
            elif p["type"] == "dspinbox":
                dsp = QDoubleSpinBox()
                dsp.setRange(p["min"], p["max"])
                dsp.setValue(p["default"])
                dsp.setSingleStep(p.get("step", 0.1))
                dsp.setDecimals(2)
                dsp.setMinimumWidth(100)
                if p.get("tip"):
                    dsp.setToolTip(p["tip"])
                row_l.addWidget(dsp)
                row_l.addStretch(1)
                self._param_widgets[key] = dsp
            else:
                sp = QSpinBox()
                sp.setRange(p["min"], p["max"])
                sp.setValue(p["default"])
                sp.setSingleStep(p.get("step", 1))
                sp.setMinimumWidth(100)
                if p.get("tip"):
                    sp.setToolTip(p["tip"])
                row_l.addWidget(sp)
                row_l.addStretch(1)
                self._param_widgets[key] = sp

            layout.addWidget(row_w)
            self._param_row_widgets[key] = row_w

        self._token_hint_lbl = QLabel("")
        self._token_hint_lbl.setStyleSheet(
            f"color:{C['text3']};font-size:10px;font-style:italic;"
        )
        self._token_hint_lbl.setWordWrap(True)
        self._token_hint_row = QWidget()
        th_lay = QHBoxLayout(self._token_hint_row)
        th_lay.setContentsMargins(0, 0, 0, 0)
        th_lay.addSpacing(148)
        th_lay.addWidget(self._token_hint_lbl, 1)
        self._token_hint_row.setVisible(False)
        layout.addWidget(self._token_hint_row)

        max_tok_w = self._param_widgets.get("max_new_tokens")
        tgt_tok_w = self._param_widgets.get("target_tokens")
        if isinstance(max_tok_w, QSpinBox) and isinstance(tgt_tok_w, QSpinBox):
            max_tok_w.valueChanged.connect(self._update_token_hint)
            tgt_tok_w.valueChanged.connect(self._update_token_hint)

        if "maya1_voice" in self._param_widgets and "maya1_description" in self._param_row_widgets:
            _vcb = self._param_widgets["maya1_voice"]
            _drow = self._param_row_widgets["maya1_description"]
            def _on_maya_voice_changed(*_args):
                _is_custom = _vcb.currentData() == "custom"
                _is_maya = (
                    self._backend is not None
                    and self._backend.model_id == "maya1"
                )
                _drow.setVisible(_is_custom and _is_maya)
            _vcb.currentIndexChanged.connect(_on_maya_voice_changed)
            _drow.setVisible(False)

        return container

    def _update_params_visibility(self, model_id: str):
        if not hasattr(self, "_param_row_widgets"):
            return
        params = self._backend.generation_params if self._backend else []
        active_keys = {p["key"] for p in params}
        for key, row_w in self._param_row_widgets.items():
            row_w.setVisible(key in active_keys)
        if "maya1_description" in self._param_row_widgets and "maya1_voice" in self._param_widgets:
            _vcb = self._param_widgets["maya1_voice"]
            _is_custom = _vcb.currentData() == "custom"
            _is_maya = (
                model_id == "maya1"
                or (self._backend is not None and self._backend.model_id == "maya1")
            )
            self._param_row_widgets["maya1_description"].setVisible(
                "maya1_description" in active_keys and _is_custom and _is_maya
            )
        show_hint = (
            "max_new_tokens" in active_keys
            and "target_tokens" in active_keys
            and hasattr(self, "_token_hint_row")
        )
        if hasattr(self, "_token_hint_row"):
            self._token_hint_row.setVisible(show_hint)
        if show_hint:
            self._update_token_hint()

    def _update_token_hint(self):
        if not hasattr(self, "_token_hint_lbl"):
            return
        max_tok_w = self._param_widgets.get("max_new_tokens")
        tgt_tok_w = self._param_widgets.get("target_tokens")
        if not isinstance(max_tok_w, QSpinBox) or not isinstance(tgt_tok_w, QSpinBox):
            return
        max_t = max_tok_w.value()
        tgt_t = tgt_tok_w.value()
        max_s = max_t / 12.5
        parts = [f"Max output: {max_t} tokens (~{max_s:.0f} s)"]
        if tgt_t > 0:
            tgt_s = tgt_t / 12.5
            parts.append(f"Target: {tgt_t} tokens (~{tgt_s:.0f} s)")
        self._token_hint_lbl.setText("  ·  ".join(parts))

    def _reset_params(self):
        params = self._backend.generation_params if self._backend else []
        for p in params:
            widget = self._param_widgets.get(p["key"]) if hasattr(self, "_param_widgets") else None
            if widget is None:
                continue
            if isinstance(widget, QSlider):
                widget.setValue(int(p["default"] * 100))
            elif isinstance(widget, QDoubleSpinBox):
                widget.setValue(float(p["default"]))
            elif isinstance(widget, QSpinBox):
                widget.setValue(p["default"])
            elif isinstance(widget, QPlainTextEdit):
                widget.setPlainText(p.get("default", ""))
            elif isinstance(widget, QComboBox):
                options = p.get("options", [])
                idx = next(
                    (i for i, (v, _) in enumerate(options) if v == p["default"]), 0
                )
                widget.setCurrentIndex(idx)

    def _restore_generation_params(self, params: Dict):
        if not params:
            return
        for key, value in params.items():
            widget = self._param_widgets.get(key)
            if widget is None:
                continue
            if isinstance(widget, QSlider):
                widget.setValue(int(round(float(value) * 100)))
            elif isinstance(widget, QDoubleSpinBox):
                widget.setValue(float(value))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(value))
            elif isinstance(widget, QPlainTextEdit):
                widget.setPlainText(str(value))
            elif isinstance(widget, QComboBox):
                idx = widget.findData(value)
                if idx >= 0:
                    widget.setCurrentIndex(idx)
        mode = params.get("voice_mode")
        if mode is not None:
            idx = self._voice_mode_combo.findData(mode)
            if idx >= 0:
                self._voice_mode_combo.setCurrentIndex(idx)
        if "instruct" in params:
            self._instruct_text.setPlainText(params.get("instruct") or "")

    def _get_generation_settings(self) -> Dict:
        params = self._backend.generation_params if self._backend else []
        active_keys = {p["key"] for p in params}
        result: Dict = {}
        if not hasattr(self, "_param_widgets"):
            return result
        for key, widget in self._param_widgets.items():
            if key not in active_keys:
                continue
            if isinstance(widget, QSlider):
                result[key] = widget.value() / 100
            elif isinstance(widget, QDoubleSpinBox):
                result[key] = widget.value()
            elif isinstance(widget, QSpinBox):
                result[key] = widget.value()
            elif isinstance(widget, QPlainTextEdit):
                result[key] = widget.toPlainText().strip()
            elif isinstance(widget, QComboBox):
                result[key] = widget.currentData()
        if self._is_omnivoice_active():
            if hasattr(self, "_voice_mode_combo"):
                result["voice_mode"] = self._voice_mode_combo.currentData() or "cloning"
            if hasattr(self, "_instruct_text"):
                result["instruct"] = self._instruct_text.toPlainText().strip()
        return result

    # ---------------------------------------------------------------------
    # Player Bar
    # ---------------------------------------------------------------------

    def _make_player_bar(self) -> QWidget:
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.srt_player = PlayerBar(self, 0, "VIDEO AUDIO")
        self.ebook_player = PlayerBar(self, 1, "EBOOK PREVIEW")
        self.quick_player = PlayerBar(self, 2, None, False)
        self._players = [self.srt_player, self.ebook_player, self.quick_player]

        self._video_player = self.srt_player._video_player
        self._ebook_preview_player = self.ebook_player._video_player

        for bar in self._players:
            lay.addWidget(bar)

        self._sync_player_bars()
        return host

    # ---------------------------------------------------------------------
    # Synthesis Control (delegated to tabs)
    # ---------------------------------------------------------------------

    def _start_synthesis(self):
        current_tab = self._tabs.currentIndex()
        if current_tab == 0:
            self.srt_tab.start_synthesis()
        elif current_tab == 1:
            self.ebook_tab.start_synthesis()
        else:
            self.quick_tab.synthesize()

    def _stop_synthesis(self):
        current_tab = self._tabs.currentIndex()
        if current_tab == 0:
            self.srt_tab.stop_synthesis()
        elif current_tab == 1:
            self.ebook_tab.stop_synthesis()
        else:
            if hasattr(self.quick_tab, '_w_gen') and self.quick_tab._w_gen:
                self.quick_tab._w_gen.terminate()
        self._set_status("Stop requested — waiting for current fragment to finish…", C["warning"])

    # ---------------------------------------------------------------------
    # File Watcher
    # ---------------------------------------------------------------------

    def _on_audio_file_changed(self, path: str):
        if not os.path.exists(path):
            return
        self._file_watcher.addPath(path)
        dur = _get_wav_duration(path)
        if dur is None:
            return
        for frag in self.srt_tab._fragments:
            if frag.get('output_path') == path and frag.get('status') == 'done':
                self.srt_tab.update_tree_item_duration(frag['index'], dur)
                return
        for frag in self.ebook_tab._ebook_fragments:
            if frag.get('output_path') == path and frag.get('status') == 'done':
                self.ebook_tab.update_tree_item_duration(frag['index'], dur)
                return

    # ---------------------------------------------------------------------
    # Audio Playback (shared)
    # ---------------------------------------------------------------------

    def _load_audio_file(self, path: str, idx: int) -> bool:
        try:
            audio, sr = sf.read(path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            self._active_player().load_audio(audio, sr, fragment_idx=idx)
            return True
        except Exception as e:
            self._set_status(f"Cannot load audio for fragment {idx}: {e}", C["error"])
            return False

    def _load_audio_to_player(self, audio: np.ndarray, sr: int, fragment_idx: Optional[int] = None):
        self._active_player().load_audio(audio, sr, fragment_idx=fragment_idx)

    def _remember_video_play_source(self, playing: bool):
        if playing:
            self._last_play_source = 'video'

    def eventFilter(self, obj, event):
        if (
            event.type() == QEvent.Type.KeyPress
            and event.key() == Qt.Key.Key_Space
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
            and QApplication.activeWindow() is self
        ):
            focus = QApplication.focusWidget()
            
            if focus is not None and isinstance(focus, (
                QPlainTextEdit, QLineEdit, QTextEdit,
                QPushButton, QCheckBox, QRadioButton,
                QComboBox, QSlider, QSpinBox, QDoubleSpinBox,
                QTabWidget
            )):
                return super().eventFilter(obj, event)
            
            if not event.isAutoRepeat():
                self._toggle_active_playback()
            return True
            
        return super().eventFilter(obj, event)

    def _toggle_active_playback(self):
        player = self._active_player()
        video = player._video_player
        video_has_media = video is not None and video.isVisible() and video.has_media()
        video_playing = video_has_media and video.is_playing()
        fragment_playing = bool(player._playing)

        if video_playing or fragment_playing:
            if video_playing and not fragment_playing:
                player._last_play_source = 'video'
            elif fragment_playing and not video_playing:
                player._last_play_source = 'fragment'
            if video_playing:
                video.toggle_play()
            if fragment_playing:
                player._pause_play()
            return

        has_fragment = player._audio_data is not None
        source = player._last_play_source
        if source == 'video' and video_has_media:
            video.toggle_play()
        elif source == 'fragment' and has_fragment:
            player._start_play()
        elif has_fragment:
            player._start_play()
        elif video_has_media:
            video.toggle_play()

    def _start_play(self):
        self._active_player()._start_play()

    def _pause_play(self):
        self._active_player()._pause_play()

    def _stop_play(self):
        self._active_player()._stop_play()

    def _on_play_end(self):
        self._active_player()._on_play_end()

    def _update_trim_preview(self):
        self._active_player()._update_trim_preview()

    # ---------------------------------------------------------------------
    # Model Management
    # ---------------------------------------------------------------------

    def _model_downloaded(self) -> bool:
        if not self._backend:
            return False
        return self._backend.is_available()

    def _get_backend(self, model_id: str):
        backend = self._backends_cache.get(model_id)
        if backend is None:
            backend = create_backend(model_id)
            self._backends_cache[model_id] = backend
        return backend

    @staticmethod
    def _is_backend_loaded(backend) -> bool:
        return backend is not None and bool(getattr(backend, "is_loaded", False))

    def _refresh_tts_model_ui(self):
        dl = self._model_downloaded()
        loaded = self._is_backend_loaded(self._backend)
        self._model_is_loaded = loaded
        model_id = self._model_combo.currentData()
        loading_current = model_id in self._loading_model_ids
        unloading_current = model_id in self._unloading_model_ids
        w_dl = getattr(self, "_w_dl", None)
        download_active = w_dl is not None and w_dl.isRunning()
        if download_active:
            self._dl_model_btn.setEnabled(False)
            self._dl_model_btn.setText("⬇  Downloading…")
        else:
            self._dl_model_btn.setEnabled(True)
            self._dl_model_btn.setText("⬇  Download model")
        self._dl_model_btn.setVisible(not dl)
        self._load_btn.setVisible(dl and not loaded)
        self._load_btn.setEnabled(not self._loading_model_ids)
        self._load_btn.setText("⚡  Loading…" if loading_current else "⚡  Load model")
        self._unload_btn.setVisible(loaded)
        self._unload_btn.setEnabled(not unloading_current)
        self._unload_btn.setText("⏳  Unloading…" if unloading_current else "🗑  Unload")
        if loading_current:
            self._model_lbl.setText("● Loading…")
            self._model_lbl.setStyleSheet(
                f"color:{C['warning']};font-size:11px;background:transparent;border:none;"
            )
        elif loaded:
            self._model_lbl.setText("● Model loaded")
            self._model_lbl.setStyleSheet(
                f"color:{C['success']};font-size:11px;background:transparent;border:none;"
            )
        elif dl:
            self._model_lbl.setText("● Model downloaded")
            self._model_lbl.setStyleSheet(
                f"color:{C['accent']};font-size:11px;background:transparent;border:none;"
            )
        else:
            self._model_lbl.setText("● Model not downloaded")
            self._model_lbl.setStyleSheet(
                f"color:{C['warning']};font-size:11px;background:transparent;border:none;"
            )
        self._update_action_buttons()

    def _current_asr_engine(self):
        if hasattr(self, "_w_engine") and self._w_engine is not None:
            engine = get_engine(self._w_engine.currentData() or "")
            if engine is not None:
                return engine
        return get_engine("whisperx")

    def _populate_asr_model_combo(self, combo: QComboBox, engine, select=None):
        if combo is None or engine is None:
            return
        combo.blockSignals(True)
        combo.clear()
        for mid, label in engine.models():
            combo.addItem(label, mid)
        target = select if select is not None else engine.default_model()
        idx = combo.findData(target)
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)

    def _asr_model_available(self, engine, model) -> bool:
        if engine is None or not model:
            return False
        ready, _reason = engine.is_ready()
        if not ready:
            return False
        return (not engine.supports_download) or engine.is_model_downloaded(model)

    def _on_asr_engine_changed(self):
        engine = self._current_asr_engine()
        if engine is None:
            return
        self._populate_asr_model_combo(self._w_size, engine)
        self._refresh_whisper_ui()

    def _speaker_asr_engine(self, speaker: str):
        sv = self._speaker_voices.get(speaker) or {}
        combo = sv.get("engine")
        eid = combo.currentData() if combo is not None else None
        return get_engine(eid) if eid else self._current_asr_engine()

    def _update_speaker_tr_btn(self, speaker: str):
        sv = self._speaker_voices.get(speaker)
        if not sv or "tr_btn" not in sv:
            return
        engine = self._speaker_asr_engine(speaker)
        model = sv["w_size"].currentData()
        has_audio = bool(sv["drop"].file_path)
        sv["tr_btn"].setEnabled(has_audio and self._asr_model_available(engine, model))

    def _on_speaker_engine_changed(self, speaker: str):
        sv = self._speaker_voices.get(speaker)
        if not sv:
            return
        engine = self._speaker_asr_engine(speaker)
        if engine is None:
            return
        self._populate_asr_model_combo(sv["w_size"], engine)
        self._update_speaker_tr_btn(speaker)

    def _on_speaker_asr_downloaded(self, speaker: str):
        self._set_status(f"[{speaker}] ASR model downloaded.", C["success"])
        self._update_speaker_tr_btn(speaker)
        self._refresh_whisper_ui()

    def _refresh_whisper_ui(self):
        if not hasattr(self, "_w_size") or self._w_size is None:
            return
        engine = self._current_asr_engine()
        if engine is None:
            return
        model = self._w_size.currentData()
        ready, reason = engine.is_ready()
        first_line = reason.splitlines()[0] if reason else "Engine not available"
        if engine.supports_download:
            dl = bool(model) and engine.is_model_downloaded(model)
            self._w_dl_btn.setVisible(ready and not dl)
            if not ready:
                self._w_status.setText(first_line)
                self._w_status.setStyleSheet(f"color:{C['error']};font-size:10px;")
            elif dl:
                self._w_status.setText(f"✓  {engine.display_name} {model} ready")
                self._w_status.setStyleSheet(f"color:{C['success']};font-size:10px;")
            else:
                hint = WHISPER_SIZE_MB.get(model, "")
                self._w_status.setText(f"Not downloaded — {hint}" if hint else "Not downloaded")
                self._w_status.setStyleSheet(f"color:{C['text3']};font-size:10px;font-style:italic;")
        else:
            dl = ready
            self._w_dl_btn.setVisible(False)
            if ready:
                self._w_status.setText(f"✓  {engine.display_name} ready")
                self._w_status.setStyleSheet(f"color:{C['success']};font-size:10px;")
            else:
                self._w_status.setText(first_line)
                self._w_status.setStyleSheet(f"color:{C['error']};font-size:10px;")
        has_audio = bool(self._drop.file_path)
        self._w_tr_btn.setEnabled(ready and dl and has_audio)

    def _update_whisper_visibility(self):
        if not hasattr(self, "_whisper_section_widget"):
            return
        self._whisper_section_widget.setVisible(
            not self._backend_ref_text_unsupported()
        )

    def _update_voice_section_for_model(self, model_id: str):
        if not hasattr(self, "_omnivoice_mode_widget"):
            return
        is_ov = model_id.startswith("omnivoice_")
        is_supertonic = model_id.startswith("supertonic_")
        is_piper = model_id == "piper"
        is_veena = model_id == "veena"
        is_maya = model_id == "maya1"
        is_libra = model_id == "libra_tts"
        is_no_clone = is_supertonic or is_piper or is_veena or is_maya or is_libra

        self._omnivoice_mode_widget.setVisible(is_ov)
        if hasattr(self, "_supertonic_single_hint"):
            self._supertonic_single_hint.setVisible(is_no_clone and not is_ov)

        if is_ov:
            for attr in ("_drop", "_ref_player", "_ref_audio_info_lbl", "_proc_section"):
                if hasattr(self, attr):
                    getattr(self, attr).setVisible(True)
            self._on_voice_mode_changed()
        else:
            is_voxcpm2_voicedesign = (model_id == "voxcpm2-voicedesign")
            is_qwen3_no_ref_audio = model_id in (
                "qwen3-voicedesign-1.7b",
                "qwen3-customvoice-1.7b",
                "qwen3-customvoice-0.6b",
            )

            hide_audio_drop = is_qwen3_no_ref_audio or is_no_clone

            for attr in ("_drop", "_ref_player", "_ref_audio_info_lbl", "_proc_section"):
                if hasattr(self, attr):
                    getattr(self, attr).setVisible(not hide_audio_drop)

            self._cloning_widget.setVisible(
                not is_voxcpm2_voicedesign and not is_no_clone
            )

            if hasattr(self, "_whisper_section_widget"):
                self._whisper_section_widget.setVisible(
                    not is_voxcpm2_voicedesign
                    and not is_qwen3_no_ref_audio
                    and not is_no_clone
                    and not self._backend_ref_text_unsupported()
                )

    def _backend_ref_text_unsupported(self) -> bool:
        backend = getattr(self, "_backend", None)
        if backend is None:
            return False
        try:
            return not bool(getattr(backend, "reference_text_supported", True))
        except Exception:
            return False

    def _update_ref_text_visibility_for_model(self, model_id: str):
        is_moss = model_id.startswith("moss_tts")
        hide_ref_text = (
            is_moss
            or model_id == "voxcpm2-voicedesign"
            or model_id == "voxcpm2-voiceclone"
            or model_id.startswith("supertonic_")
            or model_id == "piper"
            or model_id == "kitten2"
            or model_id == "veena"
            or model_id == "maya1"
            or model_id == "libra_tts"
            or self._backend_ref_text_unsupported()
        )
        if hasattr(self, "_whisper_ref_text_label"):
            self._whisper_ref_text_label.setVisible(not hide_ref_text)
        if hasattr(self, "_ref_text"):
            self._ref_text.setVisible(not hide_ref_text)
        if hasattr(self, "_w_tr_btn"):
            self._w_tr_btn.setVisible(not hide_ref_text)

    def _update_device_label(self):
        if TORCH_AVAILABLE and torch.cuda.is_available():
            n = torch.cuda.get_device_name(0)
            m = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
            self._device_lbl.setText(f"  🟢 CUDA — {n} ({m}GB)")
            self._device_lbl.setStyleSheet(f"color:{C['success']};")
        else:
            self._device_lbl.setText("  🟡 CPU (slower)")
            self._device_lbl.setStyleSheet(f"color:{C['warning']};")

    def _update_action_buttons(self):
        model_ok = self._is_backend_loaded(self._backend)
        tab = self._tabs.currentIndex() if hasattr(self, '_tabs') else 0
        if tab == 1:
            file_ok = self.ebook_tab.has_fragments()
            is_running = getattr(self.ebook_tab, '_is_running', False)
        else:
            file_ok = self.srt_tab.has_fragments()
            is_running = getattr(self.srt_tab, '_is_running', False)
        self._btn_start.setEnabled(model_ok and file_ok and not is_running)
        self._btn_stop.setEnabled(is_running)
        self.quick_tab._quick_btn.setEnabled(model_ok)

    def _is_moss_active(self) -> bool:
        if not hasattr(self, "_model_combo"):
            return False
        model_id = self._model_combo.currentData()
        return model_id is not None and model_id.startswith("moss_tts")

    def _is_omnivoice_active(self) -> bool:
        if not hasattr(self, "_model_combo"):
            return False
        model_id = self._model_combo.currentData()
        return model_id is not None and model_id.startswith("omnivoice_")

    def _is_supertonic_active(self) -> bool:
        if not hasattr(self, "_model_combo"):
            return False
        model_id = self._model_combo.currentData()
        return model_id is not None and model_id.startswith("supertonic_")

    def _is_piper_active(self) -> bool:
        if not hasattr(self, "_model_combo"):
            return False
        model_id = self._model_combo.currentData()
        return model_id == "piper"

    @staticmethod
    def _speaker_ui_kind(model_id: Optional[str]) -> str:
        if not model_id:
            return "clone"
        if model_id.startswith("supertonic_"):
            return "supertonic"
        if model_id == "piper":
            return "piper"
        if model_id == "veena":
            return "veena"
        if model_id == "maya1":
            return "maya1"
        if model_id == "maya2_native":
            return "maya2"
        if model_id == "zonos3_mini":
            return "zonos3"
        return "clone"

    def _on_model_changed(self):
        if not hasattr(self, "_model_combo"):
            return
        self.undo_manager.clear()
        active = self._ctx_index
        try:
            model_id = self._model_combo.currentData()
            prev_id = self._backend.model_id if self._backend is not None else None
            if prev_id:
                for ctx_index in range(3):
                    self._ctx_index = ctx_index
                    if self._dubbing_mode and self._speaker_list:
                        self._capture_speaker_voices_state(prev_id)

            self._backend = self._get_backend(model_id)
            loaded = self._is_backend_loaded(self._backend)

            self._refresh_tts_model_ui()
            for ctx_index in range(3):
                self._ctx_index = ctx_index
                self._refresh_context_ui(model_id)
                if (
                    self._dubbing_mode
                    and self._speaker_list
                    and self._speaker_ui_kind(prev_id) != self._speaker_ui_kind(model_id)
                ):
                    self._rebuild_voice_cloning_for_speakers()
            self._ctx_index = active
            self.srt_tab.update_dubbing_visibility()
            self._set_status(
                f"{self._backend.display_name} selected — model is {'loaded' if loaded else 'ready to load'}."
            )
        except Exception as e:
            self._set_status(f"Backend error: {e}", C["error"])
        finally:
            self._ctx_index = active

    def _on_voice_mode_changed(self):
        if not hasattr(self, "_voice_mode_combo"):
            return
        mode = self._voice_mode_combo.currentData()
        show_cloning = (mode == "cloning")
        show_instruct = (mode == "design")
        self._cloning_widget.setVisible(show_cloning)
        self._instruct_widget.setVisible(show_instruct)
        if hasattr(self, "_whisper_section_widget"):
            self._whisper_section_widget.setVisible(show_cloning)
        hints = {
            "cloning": "Clone a voice from a reference WAV file. Recommended: 3–15 s of clean speech.",
            "design": "Describe the desired voice with attributes (gender, age, pitch, accent…). No reference audio needed.",
            "auto": "Let the model choose a voice automatically. No configuration required.",
        }
        if hasattr(self, "_omnivoice_hint_lbl"):
            self._omnivoice_hint_lbl.setText(hints.get(mode, ""))

    def _get_ref_audio(self) -> Optional[str]:
        if self._is_omnivoice_active():
            mode = (
                self._voice_mode_combo.currentData()
                if hasattr(self, "_voice_mode_combo")
                else "cloning"
            )
            if mode != "cloning":
                return None
        return self._drop.file_path or None

    def _get_ref_text(self) -> Optional[str]:
        if self._backend_ref_text_unsupported():
            return None
        if self._is_omnivoice_active():
            mode = (
                self._voice_mode_combo.currentData()
                if hasattr(self, "_voice_mode_combo")
                else "cloning"
            )
            if mode != "cloning":
                return None
        return self._ref_text.toPlainText().strip() or None

    def _get_speaker_voices_dict(self) -> Optional[Dict]:
        if not self._dubbing_mode or not self._speaker_list:
            return None
        result = {}
        is_supertonic = self._is_supertonic_active()
        is_piper = self._is_piper_active()
        model_id = (
            self._model_combo.currentData()
            if hasattr(self, "_model_combo")
            else None
        )
        is_veena = model_id == "veena"
        is_maya = model_id == "maya1"
        is_maya2 = model_id == "maya2_native"
        any_builtin = False
        for spk in self._speaker_list:
            sv = self._speaker_voices.get(spk, {})
            if is_supertonic:
                voice_combo = sv.get("voice_combo")
                voice_name = voice_combo.currentData() if voice_combo else "M1"
                result[spk] = (None, voice_name)
            elif is_maya:
                voice_combo = sv.get("voice_combo")
                voice_name = voice_combo.currentData() if voice_combo else None
                extra: Dict = {}
                if voice_name == "custom":
                    desc_wdg = sv.get("description")
                    custom_desc = desc_wdg.toPlainText().strip() if desc_wdg else ""
                    if custom_desc:
                        extra["maya1_description"] = custom_desc
                result[spk] = (None, voice_name, extra)
            elif is_veena:
                voice_combo = sv.get("voice_combo")
                voice_name = voice_combo.currentData() if voice_combo else None
                result[spk] = (None, voice_name)
            elif is_piper:
                voice_combo = sv.get("voice_combo")
                voice_model = voice_combo.currentData() if voice_combo else ""
                result[spk] = (None, voice_model)
            else:
                if is_maya2:
                    voice_combo = sv.get("voice_combo")
                    chosen = voice_combo.currentData() if voice_combo else "__clone__"
                    if chosen and chosen != "__clone__":
                        result[spk] = (None, chosen)
                        any_builtin = True
                        continue
                drop = sv.get("drop")
                ref_text_wdg = sv.get("ref_text")
                audio_path = drop.file_path if drop else None
                text = ref_text_wdg.toPlainText().strip() if ref_text_wdg else None
                result[spk] = (audio_path, text or None)
        if is_supertonic or is_piper or is_veena or is_maya:
            return result if result else None
        if is_maya2 and any_builtin:
            return result
        has_any_audio = any(v[0] for v in result.values())
        return result if has_any_audio else None

    # ---------------------------------------------------------------------
    # Model Download / Load / Unload
    # ---------------------------------------------------------------------

    def _start_model_download(self):
        model_id = self._model_combo.currentData()
        backend = self._backend
        if backend is None:
            return

        hf_token = None
        extra_msg = ""
        if backend.auth_required:
            extra_msg = (
                "\n\nThis model requires a HuggingFace token.\n"
                "Accept the license at huggingface.co before downloading."
            )
            hf_token = self._get_hf_token()
            if not hf_token:
                hf_token = self._show_model_token_dialog()
                if not hf_token:
                    return

        if QMessageBox.question(
            self, "Download model",
            f"Model: {backend.display_name}\n"
            f"Repo:  {backend.download_repo}\n"
            f"Size:  {backend.download_size}\n"
            f"Destination: {backend.model_dir}"
            f"{extra_msg}\n\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return

        self._dl_model_btn.setEnabled(False)
        self._dl_model_btn.setText("⬇  Downloading…")
        self._progress.setVisible(True)
        self._progress.setRange(0, 100)

        self._w_dl = DownloadModelWorker(backend, hf_token)
        self._w_dl.status.connect(lambda m: self._set_status(m))
        self._w_dl.finished.connect(self._on_model_dl_done)
        self._w_dl.error.connect(lambda e: self._on_error("Download error", e,
            reset_fn=lambda: (
                self._dl_model_btn.setEnabled(True),
                self._dl_model_btn.setText("⬇  Download model"),
                self._progress.setVisible(False),
            )))
        self._w_dl.start()

    def _on_model_dl_done(self):
        self._progress.setVisible(False)
        self._set_status("Model downloaded! Click 'Load model'.", C["success"])
        self._refresh_tts_model_ui()

    def _load_tts_model(self):
        backend = self._backend
        if backend is None:
            return
        if self._loading_model_ids:
            self._set_status("Another model is currently loading.", C["warning"])
            return

        model_id = self._model_combo.currentData()
        self._loading_model_ids.add(model_id)
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._refresh_tts_model_ui()

        def on_error(err: str, _mid=model_id):
            self._on_error("Model load error", err,
                reset_fn=lambda: (
                    self._loading_model_ids.discard(_mid),
                    self._progress.setVisible(False),
                    self._refresh_tts_model_ui(),
                ))

        self._w_load = LoadModelWorker(backend)
        self._w_load.status.connect(lambda m: self._set_status(m))
        self._w_load.finished.connect(
            lambda _mid=model_id, _b=backend: self._on_model_loaded(_mid, _b)
        )
        self._w_load.error.connect(on_error)
        self._w_load.start()

    def _on_model_loaded(self, model_id: Optional[str] = None, backend=None):
        if backend is None:
            backend = self._backend
        if model_id is None and hasattr(self, "_model_combo"):
            model_id = self._model_combo.currentData()
        self._loading_model_ids.discard(model_id)
        self._progress.setVisible(False)
        if backend is not None and hasattr(backend, "_loaded"):
            backend._loaded = True
        device_info = getattr(
            backend, "device_info",
            getattr(backend, "device", "")
        )
        self._set_status(f"Model ready — {device_info}", C["success"])
        self._refresh_tts_model_ui()

    @staticmethod
    def _release_gpu_memory() -> str:
        gc.collect()
        if not (TORCH_AVAILABLE and torch.cuda.is_available()):
            return ""
        try:
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)
            return f" VRAM in use: {allocated:.0f} MB allocated, {reserved:.0f} MB reserved."
        except Exception:
            return ""

    def _other_loaded_models(self, current_id: Optional[str]) -> List[str]:
        return [
            mid for mid, b in self._backends_cache.items()
            if mid != current_id and self._is_backend_loaded(b)
        ]

    def _unload_tts_model(self):
        backend = self._backend
        if backend is None or not self._is_backend_loaded(backend):
            return

        model_id = self._model_combo.currentData()
        if model_id in self._unloading_model_ids:
            return

        if QMessageBox.question(
            self,
            "Unload model",
            f"Unload {backend.name} from GPU memory?\n\nYou will need to reload it before generating.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return

        self._unload_model_async()

    def _unload_model_async(self, on_done: Optional[Callable] = None):
        backend = self._backend
        if backend is None or not self._is_backend_loaded(backend):
            if on_done is not None:
                on_done(None)
            return

        model_id = self._model_combo.currentData()
        if model_id in self._unloading_model_ids:
            if on_done is not None:
                on_done(None)
            return

        self._unloading_model_ids.add(model_id)
        self._refresh_tts_model_ui()
        self._stop_play()

        messages: list = []
        errors: list = []
        details: list = []

        def do_unload():
            try:
                backend.unload_model(lambda m: messages.append(m))
            except Exception as e:
                errors.append(str(e))
            details.append(self._release_gpu_memory())

        t = threading.Thread(target=do_unload, daemon=True)
        t.start()

        def flush_messages():
            last = None
            while messages:
                last = messages.pop(0)
            if last is not None:
                self._set_status(last)

        def poll():
            flush_messages()
            if t.is_alive():
                QTimer.singleShot(100, poll)
                return
            self._unloading_model_ids.discard(model_id)
            if errors:
                self._set_status(f"Unload error: {errors[0]}", C["error"])
            else:
                if hasattr(backend, "_loaded"):
                    backend._loaded = False
                suffix = details[0] if details else ""
                others = self._other_loaded_models(model_id)
                if others:
                    suffix += " Still loaded: " + ", ".join(others) + "."
                self._set_status(
                    "Model unloaded — reload before generating." + suffix,
                    C["warning"],
                )
            self._refresh_tts_model_ui()
            if on_done is not None:
                on_done(errors[0] if errors else None)

        QTimer.singleShot(100, poll)

    # ---------------------------------------------------------------------
    # Reference Audio
    # ---------------------------------------------------------------------

    @staticmethod
    def _audio_info_str(path: str) -> str:
        try:
            info = sf.info(path)
            channels = info.channels
            ch_str = "Mono" if channels == 1 else "Stereo" if channels == 2 else f"{channels}ch"
            sr = info.samplerate
            sr_str = f"{sr/1000:.1f} kHz" if sr >= 1000 else f"{sr} Hz"
            sub = info.subtype.upper()
            if "16" in sub:
                bits = "16-bit"
            elif "24" in sub:
                bits = "24-bit"
            elif "32" in sub or "FLOAT" in sub or "DOUBLE" in sub:
                bits = "32-bit"
            else:
                bits = sub
            dur = info.duration
            dur_str = _fmt(dur) if dur > 0 else ""
            return f"{ch_str} • {bits} • {sr_str} • {dur_str}"
        except Exception:
            return ""

    def _on_ref_dropped(self, path: str):
        self._ref_player.load(path)
        self._proc_btn.setEnabled(True)
        self._set_status(f"Reference audio: {Path(path).name}", C["accent"])
        self._ref_audio_info_lbl.setText(self._audio_info_str(path))
        self._refresh_whisper_ui()

    def _clear_ref(self):
        self._drop.clear_file()
        self._ref_player.clear()
        self._ref_text.clear()
        self._proc_btn.setEnabled(False)
        self._proc_lbl.setText("")
        self._ref_audio_info_lbl.setText("")
        self._chk_ref_audio_enhancement.setChecked(False)
        self._set_status("Reference audio removed.")
        self._refresh_whisper_ui()

    def _choose_speech_extractor(self) -> bool:
        choice = choose_speech_extractor_dialog(
            self,
            getattr(self, "_speech_extractor_engine_id", DEFAULT_ENGINE_ID),
            getattr(self, "_speech_extractor_model_id", DEFAULT_MODEL_ID),
        )
        if choice is None:
            return False
        self._speech_extractor_engine_id, self._speech_extractor_model_id = choice
        return True

    def _on_speech_toggled(self, checked: bool):
        if not checked:
            return
        if not self._choose_speech_extractor():
            self._chk_speech.blockSignals(True)
            self._chk_speech.setChecked(False)
            self._chk_speech.blockSignals(False)

    def _on_speaker_speech_toggled(self, checked: bool, chk: QCheckBox):
        if not checked:
            return
        if not self._choose_speech_extractor():
            chk.blockSignals(True)
            chk.setChecked(False)
            chk.blockSignals(False)

    def _on_ref_audio_enhancement_toggled(self, checked: bool):
        if self._ref_audio_enhancement_options is not None:
            self._ref_audio_enhancement_options.setVisible(bool(checked))
        if checked:
            self._update_ref_audio_enhancement_ui()

    def _update_ref_audio_enhancement_ui(self, *_):
        self._apply_enhancement_model_ui(
            self._ref_audio_enhancement_model_combo,
            self._ref_audio_enhancement_info,
            self._ref_audio_enhancement_variant_row,
            self._ref_audio_enhancement_bwe_row,
        )

    def _apply_enhancement_model_ui(self, combo, info, variant_row, bandwidth_row=None):
        if combo is None:
            return

        spec = MODEL_REGISTRY.get(combo.currentData())

        if spec is None:
            info.setText("")
            variant_row.setVisible(False)

            if bandwidth_row is not None:
                bandwidth_row.setVisible(False)

            return

        info.setText(spec.get("description", ""))
        info.setToolTip(spec.get("description", ""))

        variant_row.setVisible(spec.get("type") == "sidon")

        if bandwidth_row is not None:
            bandwidth_row.setVisible(
                bool(spec.get("supports_bandwidth_extension"))
            )

    def _reference_audio_enhancement_options_for_selection(self):
        return self._enhancement_selection(
            self._ref_audio_enhancement_model_combo,
            self._ref_audio_enhancement_variant_combo,
            self._ref_audio_enhancement_bwe_combo,
        )

    def _enhancement_selection(self, model_combo, variant_combo, bandwidth_combo=None):
        model_id = model_combo.currentData()
        spec = MODEL_REGISTRY.get(model_id)
        if spec is None:
            QMessageBox.warning(
                self,
                "Audio Enhancement",
                "Select an audio enhancement model.",
            )
            return None, None, None
        
        options = {}
        model_type = spec.get("type")
        if model_type == "reuse":
            options = {
                "exit_layer": 6,
                "look_ahead_frames": 1,
            }
        elif model_type == "sidon":
            variant = variant_combo.currentData()
            if variant not in ("q8_0", "q6_k", "q4_k", "f16"):
                QMessageBox.information(
                    self,
                    "Choose Sidon model precision",
                    "Select a GGUF precision before processing the reference audio. "
                    "Only the selected variant is downloaded on first use.",
                )
                return None, None, None
            options["quantization"] = variant
            
        if spec.get("supports_bandwidth_extension"):
            bandwidth_sr = (
                bandwidth_combo.currentData()
                if bandwidth_combo is not None
                else None
            )
            if bandwidth_sr not in (None, ""):
                try:
                    bandwidth_sr = int(bandwidth_sr)
                except (TypeError, ValueError):
                    QMessageBox.warning(
                        self,
                        "Audio Enhancement",
                        "Select a valid Bandwidth Extension sample rate.",
                    )
                    return None, None, None
                if bandwidth_sr not in BANDWIDTH_EXTENSION_SAMPLE_RATES:
                    QMessageBox.warning(
                        self,
                        "Audio Enhancement",
                        "The selected Bandwidth Extension sample rate is not supported.",
                    )
                    return None, None, None
            else:
                bandwidth_sr = None
            options["bandwidth_extension_sr"] = bandwidth_sr
            
        python_path = _python_for(spec)
        if not python_path.is_file():
            QMessageBox.warning(
                self,
                "Audio Enhancement environment missing",
                f"The environment for {spec['label']} is not installed.\n\n"
                "Run install\\install_audio_enhancement.bat and install this model.",
            )
            return None, None, None
            
        panel = getattr(self, "_audio_enhancement_panel", None)
        if panel is not None and not panel._model_assets_ready(spec):
            QMessageBox.warning(
                self,
                "Audio Enhancement model not installed",
                f"The model files for {spec['label']} are missing or incomplete.\n\n"
                "Run install\\install_audio_enhancement.bat and install this model.",
            )
            return None, None, None
            
        return model_id, spec, options

    def _set_reference_audio_path(self, path: str):
        self._drop._file = str(path)
        self._drop._lbl.setText("✓  Reference audio:")
        self._drop._name.setText(Path(path).name)
        self._ref_player.load(path)
        self._ref_audio_info_lbl.setText(self._audio_info_str(path))
        self._refresh_whisper_ui()

    def _start_reference_audio_enhancement(self, input_path: str):
        model_id = self._ref_audio_enhancement_model_id
        model_options = dict(self._ref_audio_enhancement_model_options)
        self._ref_audio_enhancement_output_path = None
        self._ref_audio_enhancement_error = None
        self._proc_btn.setEnabled(False)
        self._proc_btn.setText("⏳  Enhancing reference…")
        self._proc_lbl.setText("Loading enhancement model…")
        self._proc_lbl.setStyleSheet(f"color:{C['warning']};font-size:10px;")
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)

        self._w_ref_audio_enhancement = AudioEnhancementWorker(
            [{"index": 0, "output_path": str(input_path)}],
            model_id,
            {"mode": "smart", "target_seconds": 18.0},
            model_options,
            self,
        )
        self._w_ref_audio_enhancement.progress.connect(
            self._on_reference_audio_enhancement_progress
        )
        self._w_ref_audio_enhancement.fragment_done.connect(
            self._on_reference_audio_enhancement_fragment_done
        )
        self._w_ref_audio_enhancement.completed.connect(
            self._on_reference_audio_enhancement_completed
        )
        self._w_ref_audio_enhancement.finished.connect(
            self._on_reference_audio_enhancement_thread_finished
        )
        self._w_ref_audio_enhancement.start()

    def _on_reference_audio_enhancement_progress(self, current: int, total: int, message: str):
        if total > 0:
            self._progress.setRange(0, 100)
            self._progress.setValue(int(100 * min(current, total) / total))
        else:
            self._progress.setRange(0, 0)
        self._proc_lbl.setText(message)
        self._set_status(message, C["warning"])

    def _on_reference_audio_enhancement_fragment_done(self, result: Dict):
        if result.get("index") != 0:
            return
        if result.get("ok"):
            self._ref_audio_enhancement_output_path = result.get("output_path")
        else:
            self._ref_audio_enhancement_error = result.get("error", "Audio enhancement failed.")

    def _on_reference_audio_enhancement_completed(self, success: bool, message: str):
        output_path = self._ref_audio_enhancement_output_path
        model_id = self._ref_audio_enhancement_model_id
        spec = MODEL_REGISTRY.get(model_id, {})
        if success and output_path and Path(output_path).is_file():
            self._set_reference_audio_path(output_path)
            self._proc_lbl.setText(
                f"✓  Reference audio enhanced with {spec.get('label', 'Audio Enhancement')}"
            )
            self._proc_lbl.setStyleSheet(f"color:{C['success']};font-size:10px;")
            self._set_status("Reference audio enhancement completed.", C["success"])
        else:
            detail = self._ref_audio_enhancement_error or message or "Audio enhancement failed."
            self._proc_lbl.setText("Audio Enhancement failed — see error details.")
            self._proc_lbl.setStyleSheet(f"color:{C['error']};font-size:10px;")
            self._set_status(detail, C["error"])
            if "cancel" not in detail.lower():
                QMessageBox.warning(self, "Reference audio enhancement failed", detail)
        self._ref_audio_enhancement_pending = False

    def _on_reference_audio_enhancement_thread_finished(self):
        self._w_ref_audio_enhancement = None
        self._proc_btn.setEnabled(bool(self._drop.file_path))
        self._proc_btn.setText("🔧  Process audio")
        self._progress.setVisible(False)

    def _process_audio(self):
        path = self._drop.file_path
        if not path:
            QMessageBox.warning(self, "No audio", "Upload reference audio first.")
            return

        use_enhancement = self._chk_ref_audio_enhancement.isChecked()
        use_preprocessor = any([
            self._mono_check.isChecked(),
            self._chk_speech.isChecked(),
            self._chk_bit_depth.isChecked(),
            self._sr_combo.currentData() is not None,
        ])
        if not use_preprocessor and not use_enhancement:
            QMessageBox.information(self, "No options", "Select at least one preparation option.")
            return

        if use_enhancement:
            model_id, spec, model_options = self._reference_audio_enhancement_options_for_selection()
            if not model_id:
                return
            self._ref_audio_enhancement_model_id = model_id
            self._ref_audio_enhancement_model_options = model_options
            self._ref_audio_enhancement_pending = True
        else:
            self._ref_audio_enhancement_pending = False
            self._ref_audio_enhancement_model_id = None
            self._ref_audio_enhancement_model_options = {}

        if not use_preprocessor:
            self._start_reference_audio_enhancement(path)
            return

        output_subtype = (
            self._bit_depth_combo.currentData()
            if self._chk_bit_depth.isChecked()
            else "PCM_16"
        )

        settings = {
            "target_sr": self._sr_combo.currentData(),
            "to_mono": self._mono_check.isChecked(),
            "isolate_speech": self._chk_speech.isChecked(),
            "speech_extractor_id": self._speech_extractor_engine_id,
            "speech_extractor_model": self._speech_extractor_model_id,
            "normalize": True,
            "output_subtype": output_subtype,
            "device": "cuda" if (self._backend and self._backend.device == "cuda") else "cpu",
        }

        self._proc_btn.setEnabled(False)
        self._proc_btn.setText("⏳  Processing…")
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._proc_lbl.setText("Processing…")
        self._proc_lbl.setStyleSheet(f"color:{C['warning']};font-size:10px;")

        self._w_proc = AudioProcessWorker(self._preprocessor, path, settings)
        self._w_proc.status.connect(lambda m: (self._set_status(m), self._proc_lbl.setText(m)))
        self._w_proc.finished.connect(self._on_proc_done)
        self._w_proc.error.connect(lambda e: self._on_error("Audio processing error", e,
            reset_fn=lambda: (self._proc_btn.setEnabled(True),
                              self._proc_btn.setText("🔧  Process audio"),
                              self._progress.setVisible(False),
                              setattr(self, "_ref_audio_enhancement_pending", False),
                              self._proc_lbl.setText("Error — check logs"))))
        self._w_proc.start()

    def _on_proc_done(self, out: str):
        self._set_reference_audio_path(out)
        if self._ref_audio_enhancement_pending:
            self._proc_btn.setText("⏳  Enhancing reference…")
            self._progress.setVisible(True)
            self._progress.setRange(0, 0)
            self._proc_lbl.setText("Audio prepared. Starting Audio Enhancement…")
            self._start_reference_audio_enhancement(out)
            return
        self._proc_btn.setEnabled(True)
        self._proc_btn.setText("🔧  Process audio")
        self._progress.setVisible(False)
        self._proc_lbl.setText(f"✓  {Path(out).name}")
        self._proc_lbl.setStyleSheet(f"color:{C['success']};font-size:10px;")
        self._set_status(f"Audio processed: {Path(out).name}", C["success"])

    # ---------------------------------------------------------------------
    # Whisper
    # ---------------------------------------------------------------------

    def _start_whisper_download(self):
        engine = self._current_asr_engine()
        if engine is None or not engine.supports_download:
            return
        model = self._w_size.currentData()
        label = self._w_size.currentText()
        if QMessageBox.question(
            self, f"Download model — {engine.display_name}",
            f"Engine: {engine.display_name}\nModel:  {label}\n\nDownload now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        self._w_dl_btn.setEnabled(False)
        self._w_dl_btn.setText("⬇  Downloading…")
        self._progress.setVisible(True)
        self._progress.setRange(0, 100)
        self._w_wdl = ASRModelDownloadWorker(engine.engine_id, model)
        self._w_wdl.status.connect(lambda m: self._set_status(m))
        self._w_wdl.finished.connect(self._on_whisper_dl_done)
        self._w_wdl.error.connect(lambda e: self._on_error("Model download error", e,
            reset_fn=lambda: (self._w_dl_btn.setEnabled(True),
                              self._w_dl_btn.setText("⬇  Download model"),
                              self._progress.setVisible(False))))
        self._w_wdl.start()

    def _on_whisper_dl_done(self):
        self._progress.setVisible(False)
        engine = self._current_asr_engine()
        name = engine.display_name if engine else "ASR"
        self._set_status(f"{name} {self._w_size.currentData()} downloaded!", C["success"])
        self._refresh_whisper_ui()

    def _transcribe(self):
        path = self._drop.file_path
        if not path:
            QMessageBox.warning(self, "No audio", "Upload reference audio first.")
            return
        engine = self._current_asr_engine()
        if engine is None:
            return
        model = self._w_size.currentData()
        lang = self._w_lang.currentData()
        self._w_tr_btn.setEnabled(False)
        self._w_tr_btn.setText("⏳  Transcribing…")
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._w_status.setText(f"Loading {engine.display_name} {model}…")
        self._w_status.setStyleSheet(f"color:{C['warning']};font-size:10px;")
        self._w_tr = ReferenceASRWorker(engine.engine_id, path, model, lang)
        self._w_tr.status.connect(lambda m: (self._set_status(m), self._w_status.setText(m)))
        self._w_tr.finished.connect(self._on_transcribe_done)
        self._w_tr.error.connect(lambda e: self._on_error("Transcription error", e,
            reset_fn=lambda: (self._w_tr_btn.setEnabled(True),
                              self._w_tr_btn.setText("🎤  Transcribe"),
                              self._progress.setVisible(False),
                              self._refresh_whisper_ui())))
        self._w_tr.start()

    def _on_transcribe_done(self, text: str):
        self._progress.setVisible(False)
        self._w_tr_btn.setText("🎤  Transcribe")
        self._ref_text.setPlainText(text)
        engine = self._current_asr_engine()
        name = engine.display_name if engine else "ASR"
        self._w_status.setText(f"✓  {name} finished")
        self._w_status.setStyleSheet(f"color:{C['success']};font-size:10px;")
        self._set_status(f"Transcription: {len(text)} chars", C["success"])
        self._refresh_whisper_ui()

    # ---------------------------------------------------------------------
    # Dubbing
    # ---------------------------------------------------------------------

    def _get_hf_token(self) -> Optional[str]:
        if HF_TOKEN_FILE.exists():
            try:
                token = HF_TOKEN_FILE.read_text(encoding="utf-8").strip()
                if token:
                    return token
            except Exception:
                pass
        return None

    def _save_hf_token(self, token: str):
        try:
            HF_TOKEN_FILE.write_text(token.strip(), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Cannot save HF token: {e}")

    def _show_hf_token_dialog(self) -> Optional[str]:
        dlg = QDialog(self)
        dlg.setWindowTitle("HuggingFace Token Required")
        dlg.resize(540, 320)
        dlg.setStyleSheet(self.styleSheet())

        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)

        info = QLabel(
            "Speaker diarization requires a HuggingFace token.<br><br>"
            "Steps:<br>"
            f"&nbsp;&nbsp;1. Accept "
            f"<a href='https://huggingface.co/pyannote/segmentation-3.0' style='color:{C['accent']};'>"
            f"pyannote/segmentation-3.0</a> user conditions<br>"
            f"&nbsp;&nbsp;2. Accept "
            f"<a href='https://huggingface.co/pyannote/speaker-diarization-3.1' style='color:{C['accent']};'>"
            f"pyannote/speaker-diarization-3.1</a> user conditions<br>"
            f"&nbsp;&nbsp;3. Accept "
            f"<a href='https://huggingface.co/pyannote/speaker-diarization-community-1' style='color:{C['accent']};'>"
            f"pyannote/speaker-diarization-community-1</a> user conditions<br>"
            f"&nbsp;&nbsp;4. Create a token at "
            f"<a href='https://huggingface.co/settings/tokens' style='color:{C['accent']};'>"
            f"hf.co/settings/tokens</a>:<br>"
            f"&nbsp;&nbsp;&nbsp;&nbsp;• <b>Classic token</b> with <b>Read</b> scope — simplest option<br>"
            f"&nbsp;&nbsp;&nbsp;&nbsp;• <b>Fine-grained token</b> — enable:<br>"
            f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<i>User permissions → Repositories →<br>"
            f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;\"Read access to contents of all public gated repos you can access\"</i><br><br>"
            "Enter your token below:"
        )
        info.setWordWrap(True)
        info.setTextFormat(Qt.TextFormat.RichText)
        info.setOpenExternalLinks(False)
        info.setStyleSheet(f"color:{C['text2']};font-size:12px;")
        info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        info.linkActivated.connect(
            lambda url: QDesktopServices.openUrl(QUrl(url))
        )

        token_edit = QLineEdit()
        token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        token_edit.setPlaceholderText("hf_…")
        token_edit.setFixedHeight(30)
        token_edit.setTextMargins(4, 0, 4, 0)

        show_chk = QCheckBox("Show token")
        show_chk.toggled.connect(
            lambda checked: token_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )

        save_chk = QCheckBox("Remember token (saved locally in app folder)")
        save_chk.setChecked(True)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)

        lay.addWidget(info)
        lay.addWidget(token_edit)
        lay.addWidget(show_chk)
        lay.addWidget(save_chk)
        lay.addWidget(btns)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            token = token_edit.text().strip()
            if token:
                if save_chk.isChecked():
                    self._save_hf_token(token)
                return token
        return None

    def _show_model_token_dialog(self) -> Optional[str]:
        dlg = QDialog(self)
        dlg.setWindowTitle("HuggingFace Token Required")
        dlg.resize(460, 240)
        dlg.setStyleSheet(self.styleSheet())

        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)

        info = QLabel(
            "This model requires a HuggingFace token.<br><br>"
            "Steps:<br>"
            f"&nbsp;&nbsp;1. Accept the model license at "
            f"<a href='https://huggingface.co' style='color:{C['accent']};'>huggingface.co</a><br>"
            f"&nbsp;&nbsp;2. Create a token at "
            f"<a href='https://huggingface.co/settings/tokens' style='color:{C['accent']};'>"
            f"hf.co/settings/tokens</a> (Read scope)<br><br>"
            "Enter your token below:"
        )
        info.setWordWrap(True)
        info.setTextFormat(Qt.TextFormat.RichText)
        info.setOpenExternalLinks(False)
        info.setStyleSheet(f"color:{C['text2']};font-size:12px;")
        info.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        info.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))

        token_edit = QLineEdit()
        token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        token_edit.setPlaceholderText("hf_…")
        token_edit.setFixedHeight(30)

        show_chk = QCheckBox("Show token")
        show_chk.toggled.connect(
            lambda checked: token_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )

        save_chk = QCheckBox("Remember token (saved locally in app folder)")
        save_chk.setChecked(True)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)

        lay.addWidget(info)
        lay.addWidget(token_edit)
        lay.addWidget(show_chk)
        lay.addWidget(save_chk)
        lay.addWidget(btns)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            token = token_edit.text().strip()
            if token:
                if save_chk.isChecked():
                    self._save_hf_token(token)
                return token
        return None

    def _capture_speaker_voices_state(self, model_id: str):
        if not model_id or not self._speaker_voices:
            return
        if not hasattr(self, "_speaker_voices_cache"):
            self._speaker_voices_cache = {}
        state = {}
        for spk, sv in self._speaker_voices.items():
            entry = {}
            vc = sv.get("voice_combo")
            if vc is not None:
                entry["voice"] = vc.currentData()
            desc = sv.get("description")
            if desc is not None:
                entry["description"] = desc.toPlainText()
            if entry:
                state[spk] = entry
        if state:
            self._speaker_voices_cache[model_id] = state

    def _rebuild_voice_cloning_for_speakers_base(self):
        while self._speakers_lay.count():
            item = self._speakers_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self._speaker_voices.clear()
        is_supertonic = self._is_supertonic_active()
        is_piper = self._is_piper_active()
        model_id = (
            self._model_combo.currentData()
            if hasattr(self, "_model_combo")
            else None
        )
        is_veena = model_id == "veena"
        is_maya = model_id == "maya1"

        for spk in self._speaker_list:
            spk_group = SpeakerGroupBox(spk)
            spk_group.ctx_index = self._ctx_index
            spk_group.title_clicked.connect(
                lambda g=spk_group: self._on_speaker_rename_clicked(g)
            )
            spk_group.setStyleSheet(f"""
                QGroupBox {{
                    border: 1px solid {C['border2']};
                    border-radius: 8px;
                    margin-top: 18px;
                    padding: 12px 8px 8px 8px;
                    background: {C['surface']};
                    font-weight: 600;
                    color: {C['accent']};
                    font-size: 11px;
                    letter-spacing: 1px;
                }}
                QGroupBox::title {{
                    subcontrol-origin: margin;
                    subcontrol-position: top left;
                    left: 10px; top: 2px;
                    padding: 0 6px;
                    background: {C['surface']};
                }}
            """)
            spk_lay = QVBoxLayout(spk_group)
            spk_lay.setSpacing(6)
            spk_lay.setContentsMargins(4, 4, 4, 4)

            if is_supertonic:
                voice_row = QHBoxLayout()
                voice_row.setSpacing(8)
                voice_lbl = QLabel("Voice:")
                voice_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                voice_lbl.setFixedWidth(44)
                voice_combo = QComboBox()
                for vcode, vdisplay in SUPERTONIC_VOICES:
                    voice_combo.addItem(vdisplay, vcode)
                voice_combo.setCurrentIndex(0)
                voice_row.addWidget(voice_lbl)
                voice_row.addWidget(voice_combo, 1)
                spk_lay.addLayout(voice_row)

                hint_lbl = QLabel("Language is set globally in Generation Settings.")
                hint_lbl.setStyleSheet(
                    f"color:{C['text3']};font-size:10px;font-style:italic;"
                )
                spk_lay.addWidget(hint_lbl)

                self._speaker_voices[spk] = {"voice_combo": voice_combo}

            elif is_veena:
                voice_row = QHBoxLayout()
                voice_row.setSpacing(8)
                voice_lbl = QLabel("Voice:")
                voice_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                voice_lbl.setFixedWidth(44)
                voice_combo = QComboBox()
                voice_opts = getattr(self._backend, "speaker_voice_options", [])
                for vcode, vdisplay in voice_opts:
                    voice_combo.addItem(vdisplay, vcode)
                if voice_opts:
                    voice_combo.setCurrentIndex(0)
                voice_row.addWidget(voice_lbl)
                voice_row.addWidget(voice_combo, 1)
                spk_lay.addLayout(voice_row)

                hint_lbl = QLabel(
                    "Veena uses built-in speakers only. Select a voice for this speaker."
                )
                hint_lbl.setStyleSheet(
                    f"color:{C['text3']};font-size:10px;font-style:italic;"
                )
                hint_lbl.setWordWrap(True)
                spk_lay.addWidget(hint_lbl)

                self._speaker_voices[spk] = {"voice_combo": voice_combo}

            elif is_maya:
                voice_row = QHBoxLayout()
                voice_row.setSpacing(8)
                voice_lbl = QLabel("Voice:")
                voice_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                voice_lbl.setFixedWidth(44)
                voice_combo = QComboBox()
                voice_opts = getattr(self._backend, "speaker_voice_options", [])
                for vcode, vdisplay in voice_opts:
                    voice_combo.addItem(vdisplay, vcode)
                if voice_opts:
                    voice_combo.setCurrentIndex(0)
                voice_row.addWidget(voice_lbl)
                voice_row.addWidget(voice_combo, 1)
                spk_lay.addLayout(voice_row)

                desc_lbl = QLabel("Custom description:")
                desc_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                description = QPlainTextEdit()
                description.setPlaceholderText(
                    "Describe the desired voice for this speaker…"
                )
                description.setFixedHeight(52)
                description.setFont(QFont("Segoe UI", 11))
                description.setToolTip(
                    "Used when Voice = 'Custom description'.\n"
                    "Example: 'Female, in her 30s with an American accent, energetic, clear diction'.\n"
                    "Inline tokens like <laugh>, <whisper>, <sigh>, <cry> are supported."
                )

                desc_row = QWidget()
                desc_row_lay = QVBoxLayout(desc_row)
                desc_row_lay.setContentsMargins(0, 0, 0, 0)
                desc_row_lay.setSpacing(2)
                desc_row_lay.addWidget(desc_lbl)
                desc_row_lay.addWidget(description)
                desc_row.setVisible(False)
                spk_lay.addWidget(desc_row)

                def _on_maya_voice_changed(_idx=None, _row=desc_row, _combo=voice_combo):
                    _row.setVisible(_combo.currentData() == "custom")
                voice_combo.currentIndexChanged.connect(_on_maya_voice_changed)

                hint_lbl = QLabel(
                    "Maya-1 uses voice description presets. Select a preset or 'Custom description' for this speaker."
                )
                hint_lbl.setStyleSheet(
                    f"color:{C['text3']};font-size:10px;font-style:italic;"
                )
                hint_lbl.setWordWrap(True)
                spk_lay.addWidget(hint_lbl)

                self._speaker_voices[spk] = {
                    "voice_combo": voice_combo,
                    "description": description,
                }

            elif is_piper:
                voice_row = QHBoxLayout()
                voice_row.setSpacing(8)
                voice_lbl = QLabel("Voice:")
                voice_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                voice_lbl.setFixedWidth(44)
                voice_combo = QComboBox()
                piper_opts = _piper_voice_options()
                for vcode, vdisplay in piper_opts:
                    voice_combo.addItem(vdisplay, vcode)
                if piper_opts:
                    voice_combo.setCurrentIndex(0)
                voice_row.addWidget(voice_lbl)
                voice_row.addWidget(voice_combo, 1)
                spk_lay.addLayout(voice_row)

                hint_lbl = QLabel("Other generation settings (speed, variation) are set globally.")
                hint_lbl.setStyleSheet(
                    f"color:{C['text3']};font-size:10px;font-style:italic;"
                )
                spk_lay.addWidget(hint_lbl)

                self._speaker_voices[spk] = {"voice_combo": voice_combo}

            else:
                tab_widget = QTabWidget()
                tab_widget.setStyleSheet("""
                    QTabWidget::pane {
                        border: 1px solid #333333;
                        border-radius: 0 3px 3px 3px;
                        background: #252525;
                    }
                    QTabBar::tab {
                        background: #1e1e1e;
                        border: 1px solid #333333;
                        border-bottom: none;
                        border-top-left-radius: 3px;
                        border-top-right-radius: 3px;
                        color: #777777;
                        padding: 4px 10px;
                        font-size: 11px;
                        margin-right: 2px;
                    }
                    QTabBar::tab:selected {
                        background: #252525;
                        color: #cccccc;
                        border-color: #444444;
                    }
                    QTabBar::tab:hover {
                        background: #2a2a2a;
                        color: #aaaaaa;
                    }
                """)

                clone_tab = QWidget()
                clone_tab.setStyleSheet("background: transparent;")
                clone_lay = QVBoxLayout(clone_tab)
                clone_lay.setContentsMargins(6, 6, 6, 6)
                clone_lay.setSpacing(6)

                drop = DropAudioWidget()
                drop.file_dropped.connect(
                    lambda path, g=spk_group: self._on_speaker_ref_dropped(g.speaker_name, path)
                )
                clone_lay.addWidget(drop)

                player = RefAudioPlayer()
                clone_lay.addWidget(player)

                btn_row = QHBoxLayout()
                btn_row.setSpacing(6)
                clear_btn = QPushButton("✕  Remove reference")
                clear_btn.setFixedHeight(26)
                clear_btn.clicked.connect(lambda _, g=spk_group: self._clear_speaker_ref(g.speaker_name))
                btn_row.addWidget(clear_btn)
                btn_row.addStretch()
                clone_lay.addLayout(btn_row)

                audio_info_lbl = QLabel("")
                audio_info_lbl.setStyleSheet(
                    f"color:{C['text2']};font-size:11px;font-style:italic;"
                )
                clone_lay.addWidget(audio_info_lbl)

                rt_lbl = QLabel("Reference audio transcription:")
                rt_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                ref_text = QPlainTextEdit()
                ref_text.setPlaceholderText(
                    "Enter or auto-transcribe reference audio for this speaker…"
                )
                ref_text.setFixedHeight(60)
                ref_text.setFont(QFont("Segoe UI", 11))
                clone_lay.addWidget(rt_lbl)
                clone_lay.addWidget(ref_text)

                tab_widget.addTab(clone_tab, "🎙 Voice Cloning")

                proc_tab = QWidget()
                proc_tab.setStyleSheet("background: transparent;")
                proc_lay = QVBoxLayout(proc_tab)
                proc_lay.setContentsMargins(6, 6, 6, 6)
                proc_lay.setSpacing(6)

                engine_row = QHBoxLayout()
                engine_lbl = QLabel("ASR engine:")
                engine_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                engine_lbl.setFixedWidth(100)
                engine_combo = QComboBox()
                for eng in registered_engines():
                    engine_combo.addItem(eng.display_name, eng.engine_id)
                main_eid = (
                    self._w_engine.currentData()
                    if getattr(self, "_w_engine", None) is not None else "whisperx"
                )
                _eidx = engine_combo.findData(main_eid)
                engine_combo.setCurrentIndex(_eidx if _eidx >= 0 else 0)
                engine_combo.currentIndexChanged.connect(
                    lambda _idx, g=spk_group: self._on_speaker_engine_changed(g.speaker_name)
                )
                engine_row.addWidget(engine_lbl)
                engine_row.addWidget(engine_combo, 1)
                proc_lay.addLayout(engine_row)

                w_size_row = QHBoxLayout()
                w_size_lbl = QLabel("ASR model:")
                w_size_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                w_size_lbl.setFixedWidth(100)
                w_size = QComboBox()
                _eng = get_engine(engine_combo.currentData() or "")
                _sel = (
                    self._w_size.currentData()
                    if _eng is not None and _eng.engine_id == main_eid else None
                )
                self._populate_asr_model_combo(w_size, _eng, select=_sel)
                w_size_row.addWidget(w_size_lbl)
                w_size_row.addWidget(w_size, 1)
                proc_lay.addLayout(w_size_row)

                w_lang_row = QHBoxLayout()
                w_lang_lbl = QLabel("Transcription language:")
                w_lang_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                w_lang_lbl.setFixedWidth(100)
                w_lang = QComboBox()
                for code, label in WHISPER_LANGS:
                    w_lang.addItem(label, code)
                w_lang_row.addWidget(w_lang_lbl)
                w_lang_row.addWidget(w_lang, 1)
                proc_lay.addLayout(w_lang_row)

                mono_check = QCheckBox("Convert to mono")
                mono_check.setChecked(self._mono_check.isChecked())
                sr_combo = QComboBox()
                for val, label in TARGET_SR_OPTIONS:
                    sr_combo.addItem(label, val)
                for i in range(sr_combo.count()):
                    if sr_combo.itemData(i) == self._sr_combo.currentData():
                        sr_combo.setCurrentIndex(i)
                        break

                chk_bit_depth = QCheckBox("Override bit depth")
                chk_bit_depth.setChecked(self._chk_bit_depth.isChecked())
                bit_depth_combo = QComboBox()
                for code, label in [("PCM_16", "16-bit"), ("PCM_24", "24-bit"), ("FLOAT", "32-bit float")]:
                    bit_depth_combo.addItem(label, code)
                for i in range(bit_depth_combo.count()):
                    if bit_depth_combo.itemData(i) == self._bit_depth_combo.currentData():
                        bit_depth_combo.setCurrentIndex(i)
                        break

                sr_row = QHBoxLayout()
                sr_lbl = QLabel("Target sample rate:")
                sr_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                sr_lbl.setFixedWidth(100)
                sr_row.addWidget(sr_lbl)
                sr_row.addWidget(sr_combo, 1)

                speech_chk = QCheckBox("Isolate speech (DBS-TIGER-DnR)")
                speech_chk.setToolTip(
                    "Run DBS-TIGER-DnR source separation to strip background noise / music "
                    "from the reference audio before cloning."
                )

                proc_btn = QPushButton("🔧  Process audio")
                proc_btn.setFixedHeight(28)
                proc_btn.setEnabled(False)
                proc_btn.setStyleSheet(_btn(C["proc"]))
                proc_btn.clicked.connect(
                    lambda _, g=spk_group: self._process_speaker_audio(g.speaker_name)
                )

                tr_btn = QPushButton("🎤  Transcribe")
                tr_btn.setFixedHeight(28)
                tr_btn.setEnabled(False)
                tr_btn.setStyleSheet(_btn(C["whisper"]))
                tr_btn.clicked.connect(
                    lambda _, g=spk_group: self._transcribe_speaker_ref(g.speaker_name)
                )

                proc_lay.addWidget(mono_check)
                proc_lay.addLayout(sr_row)
                proc_lay.addWidget(chk_bit_depth)
                proc_lay.addWidget(bit_depth_combo)
                proc_lay.addWidget(speech_chk)
                ae_controls = self._build_speaker_enhancement_controls()
                proc_lay.addWidget(ae_controls["ae_chk"])
                proc_lay.addWidget(ae_controls["ae_options"])
                proc_lay.addWidget(proc_btn)
                proc_lay.addWidget(tr_btn)

                tab_widget.addTab(proc_tab, "🔧 Prepare Audio")

                spk_lay.addWidget(tab_widget)

                self._speaker_voices[spk] = {
                    "drop": drop,
                    "player": player,
                    "ref_text": ref_text,
                    "proc_btn": proc_btn,
                    "tr_btn": tr_btn,
                    "speech_chk": speech_chk,
                    "audio_info_lbl": audio_info_lbl,
                    "w_size": w_size,
                    "w_lang": w_lang,
                    "mono_check": mono_check,
                    "chk_bit_depth": chk_bit_depth,
                    "bit_depth_combo": bit_depth_combo,
                    "sr_combo": sr_combo,
                    "engine": engine_combo,
                    **ae_controls,
                }

            self._speakers_lay.addWidget(spk_group)

        cached = getattr(self, "_speaker_voices_cache", {}).get(model_id or "", {})
        if cached:
            for spk, sv in self._speaker_voices.items():
                c = cached.get(spk)
                if not c:
                    continue
                vc = sv.get("voice_combo")
                if vc is not None and "voice" in c:
                    idx = vc.findData(c["voice"])
                    if idx >= 0:
                        vc.setCurrentIndex(idx)
                desc = sv.get("description")
                if desc is not None and "description" in c:
                    desc.setPlainText(c["description"])

        self._voice_single_container.setVisible(False)
        self._speakers_container.setVisible(True)

        if hasattr(self, "_whisper_section_widget"):
            self._whisper_section_widget.setVisible(False)

        if hasattr(self, "_voice_cloning_section"):
            self._voice_cloning_section.expand()

    def _rebuild_voice_cloning_for_speakers(self):
        self._rebuild_voice_cloning_for_speakers_base()

        model_id = (
            self._model_combo.currentData()
            if hasattr(self, "_model_combo")
            else None
        )

        if self._backend_ref_text_unsupported():
            hidden_labels = {
                "Reference audio transcription:",
                "ASR engine:",
                "ASR model:",
                "Transcription language:",
            }
            for spk in self._speaker_list:
                sv = self._speaker_voices.get(spk)
                if not sv:
                    continue
                for key in ("ref_text", "tr_btn", "engine", "w_size", "w_lang"):
                    widget = sv.get(key)
                    if widget is not None:
                        widget.setVisible(False)
            for idx in range(self._speakers_lay.count()):
                item = self._speakers_lay.itemAt(idx)
                group = item.widget() if item is not None else None
                if group is None:
                    continue
                for lbl in group.findChildren(QLabel):
                    if lbl.text() in hidden_labels:
                        lbl.setVisible(False)
            return

        if model_id != "maya2_native":
            return

        voice_opts = getattr(self._backend, "speaker_voice_options", [])
        cached = getattr(self, "_speaker_voices_cache", {}).get(model_id, {})

        for idx, spk in enumerate(self._speaker_list):
            item = self._speakers_lay.itemAt(idx)
            sv = self._speaker_voices.get(spk)
            if item is None or item.widget() is None or sv is None:
                continue
            group = item.widget()
            group_lay = group.layout()
            tab_widget = group.findChild(QTabWidget)
            if group_lay is None or tab_widget is None:
                continue

            voice_row = QHBoxLayout()
            voice_row.setSpacing(8)
            voice_lbl = QLabel("Voice:")
            voice_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
            voice_lbl.setFixedWidth(44)
            voice_combo = QComboBox()
            voice_combo.addItem("🎙 Voice cloning (reference audio)", "__clone__")
            for vcode, vdisplay in voice_opts:
                voice_combo.addItem(vdisplay, vcode)
            voice_row.addWidget(voice_lbl)
            voice_row.addWidget(voice_combo, 1)
            group_lay.insertLayout(0, voice_row)

            hint_lbl = QLabel(
                "Choose a built-in voice or clone a voice from reference audio."
            )
            hint_lbl.setStyleSheet(
                f"color:{C['text3']};font-size:10px;font-style:italic;"
            )
            hint_lbl.setWordWrap(True)
            group_lay.insertWidget(1, hint_lbl)

            def _on_voice_source_changed(_idx=None, _combo=voice_combo, _tabs=tab_widget):
                _tabs.setVisible(_combo.currentData() == "__clone__")

            state = cached.get(spk)
            if state and "voice" in state:
                found = voice_combo.findData(state["voice"])
                if found >= 0:
                    voice_combo.setCurrentIndex(found)

            voice_combo.currentIndexChanged.connect(_on_voice_source_changed)
            _on_voice_source_changed()
            sv["voice_combo"] = voice_combo

    # ---------------------------------------------------------------------
    # Speaker rename (Voice Cloning panel)
    # ---------------------------------------------------------------------

    @staticmethod
    def _worker_is_running(worker) -> bool:
        try:
            return worker is not None and worker.isRunning()
        except RuntimeError:
            return False

    def _speaker_tab_for_ctx(self, ctx: int):
        if ctx == 0:
            return self.srt_tab
        if ctx == 1:
            return self.ebook_tab
        return None

    def _speaker_rename_block_reason(self, ctx: int) -> Optional[str]:
        tab = self._speaker_tab_for_ctx(ctx)
        if getattr(self, "_is_running", False) or (
            tab is not None and getattr(tab, "_is_running", False)
        ):
            return (
                "Audio generation is in progress.\n"
                "Wait until it finishes (or stop it) before renaming a speaker."
            )
        if self._reference_workers_busy() or self._worker_is_running(
            getattr(self, "_w_wdl", None)
        ):
            return (
                "Reference audio processing, transcription or a model download "
                "is still running.\nWait for it to finish before renaming a speaker."
            )
        if tab is not None:
            controller = getattr(tab, "_cleanup_controller", None)
            if (
                (controller is not None and controller.active)
                or self._worker_is_running(getattr(tab, "_w_diarization", None))
                or self._worker_is_running(getattr(tab, "_w_speech_extract", None))
            ):
                return (
                    "Another background operation (audio cleanup or speaker "
                    "detection) is running.\nWait for it to finish before renaming a speaker."
                )
        if getattr(self.undo_manager, "_busy", False):
            return "An undo/redo operation is in progress. Try again in a moment."
        return None

    def _speaker_names_in_use(self, ctx: int) -> set:
        names = {str(s).strip() for s in (self._speaker_list or []) if str(s).strip()}
        tab = self._speaker_tab_for_ctx(ctx)
        frags = []
        if tab is not None:
            frags = getattr(tab, "_fragments", None) if ctx == 0 else getattr(tab, "_ebook_fragments", None)
        for f in frags or []:
            spk = str(f.get("speaker") or "").strip()
            if spk:
                names.add(spk)
        return names

    def _validate_new_speaker_name(self, old: str, new: str, existing: set) -> Tuple[Optional[str], Optional[str]]:
        clean = " ".join(str(new or "").split())
        if not clean:
            return None, "The speaker name cannot be empty."
        if "[" in clean or "]" in clean:
            return None, "The speaker name cannot contain square brackets [ ]."
        for other in existing:
            if other != old and other.casefold() == clean.casefold():
                return None, (
                    f"A speaker named '{other}' already exists.\n"
                    "Choose a different name — using an existing name would merge two speakers."
                )
        return clean, None

    def _prompt_new_speaker_name(self, old: str, existing: set) -> Optional[str]:
        dlg = QDialog(self)
        dlg.setWindowTitle("Rename speaker")
        dlg.resize(380, 160)
        dlg.setStyleSheet(self.styleSheet())

        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)
        lay.setContentsMargins(14, 14, 14, 10)

        lbl = QLabel(f"New name for speaker '{old}':")
        lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        lay.addWidget(lbl)

        edit = QLineEdit(old)
        edit.setMinimumHeight(26)
        lay.addWidget(edit)

        error_lbl = QLabel("")
        error_lbl.setWordWrap(True)
        error_lbl.setStyleSheet(f"color:{C['error']};font-size:10px;")
        error_lbl.setVisible(False)
        lay.addWidget(error_lbl)

        hint = QLabel(
            "All fragments of this speaker and the selected voice settings "
            "are moved to the new name."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{C['text3']};font-size:10px;font-style:italic;")
        lay.addWidget(hint)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        lay.addWidget(btns)

        result: Dict[str, Optional[str]] = {"name": None}

        def _try_accept():
            if " ".join(edit.text().split()) == old:
                dlg.reject()
                return
            clean, error = self._validate_new_speaker_name(old, edit.text(), existing)
            if error:
                error_lbl.setText(error)
                error_lbl.setVisible(True)
                edit.setFocus()
                edit.selectAll()
                return
            result["name"] = clean
            dlg.accept()

        btns.accepted.connect(_try_accept)
        btns.rejected.connect(dlg.reject)
        edit.returnPressed.connect(_try_accept)
        edit.selectAll()
        edit.setFocus()

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return result["name"]

    def _on_speaker_rename_clicked(self, group):
        ctx = getattr(group, "ctx_index", self._ctx_index)
        old = group.speaker_name

        reason = self._speaker_rename_block_reason(ctx)
        if reason:
            QMessageBox.warning(self, "Cannot rename speaker", reason)
            return

        existing = self._ctx_call(ctx, self._speaker_names_in_use, ctx)
        new = self._prompt_new_speaker_name(old, existing)
        if not new or new == old:
            return

        # State may have changed while the dialog was open.
        reason = self._speaker_rename_block_reason(ctx)
        if reason:
            QMessageBox.warning(self, "Cannot rename speaker", reason)
            return

        try:
            self._ctx_call(ctx, self._apply_speaker_rename, ctx, old, new)
        except Exception as exc:
            logger.error(f"Speaker rename failed:\n{traceback.format_exc()}")
            QMessageBox.critical(
                self, "Rename failed",
                f"Could not rename speaker '{old}': {exc}\n\nFull traceback in console.",
            )

    def _apply_speaker_rename(self, ctx: int, old: str, new: str) -> None:
        tab = self._speaker_tab_for_ctx(ctx)
        if ctx == 0 and tab is not None:
            frags = tab._fragments
            items = getattr(tab, "_frag_items", {})
            tree = getattr(tab, "_tree", None)
            scope = "srt"
        elif ctx == 1 and tab is not None:
            frags = tab._ebook_fragments
            items = getattr(tab, "_ebook_frag_items", {})
            tree = getattr(tab, "_ebook_tree", None)
            scope = "ebook"
        else:
            frags, items, tree, scope = [], {}, None, None

        existing = self._speaker_names_in_use(ctx)
        _clean, error = self._validate_new_speaker_name(old, new, existing)
        if error:
            raise ValueError(error)

        # 1. Fragments + table.
        changed = []
        for frag in frags:
            if str(frag.get("speaker") or "").strip() == old:
                frag["speaker"] = new
                changed.append(frag.get("index"))

        if tree is not None:
            tree.setUpdatesEnabled(False)
        try:
            for idx in changed:
                item = items.get(idx)
                if item is not None:
                    item.setText(COL_SPEAKER, new)
        finally:
            if tree is not None:
                tree.setUpdatesEnabled(True)

        # 2. Speaker list, voice widgets and per-model cache (in place, order kept).
        seen = set()
        for holder in (self, tab):
            if holder is None:
                continue
            speaker_list = getattr(holder, "_speaker_list", None)
            if isinstance(speaker_list, list) and id(speaker_list) not in seen:
                seen.add(id(speaker_list))
                speaker_list[:] = [new if s == old else s for s in speaker_list]
            voices = getattr(holder, "_speaker_voices", None)
            if isinstance(voices, dict) and id(voices) not in seen:
                seen.add(id(voices))
                pairs = list(voices.items())
                voices.clear()
                for key, value in pairs:
                    voices[new if key == old else key] = value
            cache = getattr(holder, "_speaker_voices_cache", None)
            if isinstance(cache, dict) and id(cache) not in seen:
                seen.add(id(cache))
                for model_state in cache.values():
                    if isinstance(model_state, dict) and old in model_state:
                        pairs = list(model_state.items())
                        model_state.clear()
                        for key, value in pairs:
                            model_state[new if key == old else key] = value

        # 3. Voice Cloning panel title (the panel's handlers read the name from it).
        for i in range(self._speakers_lay.count()):
            widget = self._speakers_lay.itemAt(i).widget()
            if isinstance(widget, SpeakerGroupBox) and widget.speaker_name == old:
                widget.set_speaker_name(new)
                break

        # 4. Keep undo/redo snapshots and the auto-session consistent.
        if scope is not None:
            self.undo_manager.rename_speaker(scope, old, new)

        self._set_status(
            f"Speaker '{old}' renamed to '{new}' ({len(changed)} fragment(s) updated).",
            C["success"],
        )

    # ---------------------------------------------------------------------
    # Audio Enhancement per speaker (Prepare Audio tab)
    # ---------------------------------------------------------------------

    def _build_speaker_enhancement_controls(self) -> Dict:
        chk = QCheckBox("Audio Enhancement")
        chk.setToolTip(
            "Enhance the reference recording with one of the installed speech restoration models. "
            "The selected model runs after the other preparation options."
        )
        chk.setChecked(False)

        options = QWidget()
        options.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(options)
        lay.setContentsMargins(14, 0, 0, 4)
        lay.setSpacing(5)

        model_row = QHBoxLayout()
        model_row.setSpacing(6)

        model_lbl = QLabel("Model:")
        model_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        model_lbl.setFixedWidth(72)

        model_combo = QComboBox()
        model_combo.setToolTip(
            "Select the speech enhancement model used for this reference recording."
        )

        for model_id, model_spec in MODEL_REGISTRY.items():
            model_combo.addItem(model_spec["label"], model_id)

        model_row.addWidget(model_lbl)
        model_row.addWidget(model_combo, 1)
        lay.addLayout(model_row)

        bwe_row = QWidget()
        bwe_lay = QHBoxLayout(bwe_row)
        bwe_lay.setContentsMargins(0, 0, 0, 0)
        bwe_lay.setSpacing(6)

        bwe_lbl = QLabel("Bandwidth extension:")
        bwe_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        bwe_lbl.setFixedWidth(112)

        bwe_combo = QComboBox()

        for label, sample_rate in BANDWIDTH_EXTENSION_OPTIONS:
            bwe_combo.addItem(label, sample_rate)

        bwe_combo.setToolTip(
            "Select the sample rate used by supported NVIDIA RE-USE models. "
            "The enhanced reference audio is saved at the selected rate."
        )

        bwe_lay.addWidget(bwe_lbl)
        bwe_lay.addWidget(bwe_combo, 1)
        lay.addWidget(bwe_row)
        bwe_row.setVisible(False)

        variant_row = QWidget()
        variant_lay = QHBoxLayout(variant_row)
        variant_lay.setContentsMargins(0, 0, 0, 0)
        variant_lay.setSpacing(6)

        variant_lbl = QLabel("Sidon precision:")
        variant_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        variant_lbl.setFixedWidth(92)

        variant_combo = QComboBox()
        variant_combo.addItem("Choose variant...", "")
        variant_combo.addItem("Q8_0 — highest fidelity (320 MiB)", "q8_0")
        variant_combo.addItem("Q6_K — balanced (281 MiB)", "q6_k")
        variant_combo.addItem("Q4_K — smallest (240 MiB)", "q4_k")
        variant_combo.addItem("F16 — reference precision (470 MiB)", "f16")

        variant_combo.setToolTip(
            "Choose the Sidon GGUF file. Only the selected variant is downloaded on first use."
        )

        variant_lay.addWidget(variant_lbl)
        variant_lay.addWidget(variant_combo, 1)
        lay.addWidget(variant_row)
        variant_row.setVisible(False)

        info = QLabel("")
        info.setWordWrap(True)
        info.setStyleSheet(f"color:{C['text3']};font-size:10px;")
        lay.addWidget(info)

        options.setVisible(False)

        main_model = self._ref_audio_enhancement_model_combo
        main_variant = self._ref_audio_enhancement_variant_combo
        main_bwe = self._ref_audio_enhancement_bwe_combo

        if main_model is not None:
            idx = model_combo.findData(main_model.currentData())
            if idx >= 0:
                model_combo.setCurrentIndex(idx)

        if main_variant is not None:
            idx = variant_combo.findData(main_variant.currentData())
            if idx >= 0:
                variant_combo.setCurrentIndex(idx)

        if main_bwe is not None:
            idx = bwe_combo.findData(main_bwe.currentData())
            if idx >= 0:
                bwe_combo.setCurrentIndex(idx)

        self._apply_enhancement_model_ui(
            model_combo,
            info,
            variant_row,
            bwe_row,
        )

        model_combo.currentIndexChanged.connect(
            lambda _i, c=model_combo, i=info, v=variant_row, b=bwe_row:
                self._apply_enhancement_model_ui(c, i, v, b)
        )

        def _on_toggled(
            checked,
            o=options,
            c=model_combo,
            i=info,
            v=variant_row,
            b=bwe_row,
        ):
            o.setVisible(bool(checked))
            if checked:
                self._apply_enhancement_model_ui(c, i, v, b)

        chk.toggled.connect(_on_toggled)

        return {
            "ae_chk": chk,
            "ae_options": options,
            "ae_model_combo": model_combo,
            "ae_variant_combo": variant_combo,
            "ae_variant_row": variant_row,
            "ae_bwe_combo": bwe_combo,
            "ae_bwe_row": bwe_row,
            "ae_info": info,
        }

    def _set_speaker_reference_audio_path(self, speaker: str, path: str):
        sv = self._speaker_voices.get(speaker)
        if not sv:
            return
        sv["drop"]._set(path)
        sv["player"].load(path)
        sv["audio_info_lbl"].setText(self._audio_info_str(path))
        self._update_speaker_tr_btn(speaker)

    def _start_speaker_audio_enhancement(self, speaker: str, input_path: str):
        sv = self._speaker_voices.get(speaker)
        job = getattr(self, "_speaker_ae_job", None)
        if not sv or not job:
            return
        job["output_path"] = None
        job["error"] = None
        sv["proc_btn"].setEnabled(False)
        sv["proc_btn"].setText("⏳  Enhancing reference…")
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._set_status(f"[{speaker}] Loading enhancement model…", C["warning"])

        worker = AudioEnhancementWorker(
            [{"index": 0, "output_path": str(input_path)}],
            job["model_id"],
            {"mode": "smart", "target_seconds": 18.0},
            dict(job["options"]),
            self,
        )
        self._w_ref_audio_enhancement = worker
        worker.progress.connect(self._on_speaker_ae_progress)
        worker.fragment_done.connect(self._on_speaker_ae_fragment_done)
        worker.completed.connect(self._on_speaker_ae_completed)
        worker.finished.connect(self._on_speaker_ae_thread_finished)
        worker.start()

    def _on_speaker_ae_progress(self, current: int, total: int, message: str):
        job = getattr(self, "_speaker_ae_job", None)
        if total > 0:
            self._progress.setRange(0, 100)
            self._progress.setValue(int(100 * min(current, total) / total))
        else:
            self._progress.setRange(0, 0)
        prefix = f"[{job['speaker']}] " if job else ""
        self._set_status(f"{prefix}{message}", C["warning"])

    def _on_speaker_ae_fragment_done(self, result: Dict):
        job = getattr(self, "_speaker_ae_job", None)
        if not job or result.get("index") != 0:
            return
        if result.get("ok"):
            job["output_path"] = result.get("output_path")
        else:
            job["error"] = result.get("error", "Audio enhancement failed.")

    def _on_speaker_ae_completed(self, success: bool, message: str):
        job = getattr(self, "_speaker_ae_job", None)
        if not job:
            return
        speaker = job["speaker"]
        output_path = job.get("output_path")
        spec = MODEL_REGISTRY.get(job["model_id"], {})
        if success and output_path and Path(output_path).is_file():
            self._set_speaker_reference_audio_path(speaker, output_path)
            self._set_status(
                f"[{speaker}] Reference audio enhanced with "
                f"{spec.get('label', 'Audio Enhancement')}.",
                C["success"],
            )
        else:
            detail = job.get("error") or message or "Audio enhancement failed."
            self._set_status(f"[{speaker}] {detail}", C["error"])
            if "cancel" not in detail.lower():
                QMessageBox.warning(
                    self, "Reference audio enhancement failed", f"[{speaker}] {detail}"
                )

    def _on_speaker_ae_thread_finished(self):
        job = getattr(self, "_speaker_ae_job", None)
        self._w_ref_audio_enhancement = None
        self._progress.setVisible(False)
        if job:
            sv = self._speaker_voices.get(job["speaker"])
            if sv:
                sv["proc_btn"].setText("🔧  Process audio")
                sv["proc_btn"].setEnabled(bool(sv["drop"].file_path))
        self._speaker_ae_job = None

    def _on_speaker_ref_dropped(self, speaker: str, path: str):
        sv = self._speaker_voices.get(speaker)
        if not sv:
            return
        sv["player"].load(path)
        sv["proc_btn"].setEnabled(True)
        self._update_speaker_tr_btn(speaker)
        info = self._audio_info_str(path)
        sv["audio_info_lbl"].setText(info)
        self._set_status(
            f"[{speaker}] Reference audio: {Path(path).name}", C["accent"]
        )

    def _clear_speaker_ref(self, speaker: str):
        sv = self._speaker_voices.get(speaker)
        if not sv:
            return
        sv["drop"].clear_file()
        sv["player"].clear()
        sv["ref_text"].clear()
        sv["proc_btn"].setEnabled(False)
        sv["tr_btn"].setEnabled(False)
        sv["audio_info_lbl"].setText("")
        ae_chk = sv.get("ae_chk")
        if ae_chk is not None:
            ae_chk.setChecked(False)
        self._set_status(f"[{speaker}] Reference audio removed.")

    def _transcribe_speaker_ref(self, speaker: str):
        sv = self._speaker_voices.get(speaker)
        if not sv:
            return
        path = sv["drop"].file_path
        if not path:
            QMessageBox.warning(self, "No audio",
                f"Upload reference audio for {speaker} first.")
            return
        engine = self._speaker_asr_engine(speaker)
        if engine is None:
            return
        w_size_combo = sv.get("w_size", self._w_size)
        model = w_size_combo.currentData()
        if engine.supports_download and not engine.is_model_downloaded(model):
            reply = QMessageBox.question(
                self, f"Download model — {engine.display_name}",
                f"{engine.display_name} model '{model}' is not downloaded.\nDownload now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._w_wdl = ASRModelDownloadWorker(engine.engine_id, model)
                self._w_wdl.status.connect(lambda m: self._set_status(m))
                self._w_wdl.finished.connect(
                    lambda s=speaker: self._on_speaker_asr_downloaded(s)
                )
                self._w_wdl.error.connect(
                    lambda e: self._on_error("Model download error", e)
                )
                self._w_wdl.start()
            return
        ready, reason = engine.is_ready()
        if not ready:
            QMessageBox.warning(self, "ASR engine not available", reason)
            return
        lang = sv.get("w_lang", self._w_lang).currentData()
        sv["tr_btn"].setEnabled(False)
        sv["tr_btn"].setText("⏳  Transcribing…")
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._w_tr = ReferenceASRWorker(engine.engine_id, path, model, lang)
        self._w_tr.status.connect(lambda m: self._set_status(m))
        self._w_tr.finished.connect(
            lambda text, s=speaker: self._on_speaker_transcribe_done(s, text)
        )
        self._w_tr.error.connect(
            lambda e, s=speaker: self._on_error("Transcription error", e,
                reset_fn=lambda: (
                    sv["tr_btn"].setEnabled(True),
                    sv["tr_btn"].setText("🎤  Transcribe"),
                    self._progress.setVisible(False),
                ))
        )
        self._w_tr.start()

    def _on_speaker_transcribe_done(self, speaker: str, text: str):
        sv = self._speaker_voices.get(speaker)
        if sv:
            sv["ref_text"].setPlainText(text)
            sv["tr_btn"].setEnabled(True)
            sv["tr_btn"].setText("🎤  Transcribe")
        self._progress.setVisible(False)
        self._set_status(
            f"[{speaker}] Transcription complete: {len(text)} chars", C["success"]
        )

    def _process_speaker_audio(self, speaker: str):
        sv = self._speaker_voices.get(speaker)
        if not sv:
            return
        path = sv["drop"].file_path
        if not path:
            QMessageBox.warning(
                self, "No audio",
                f"Upload reference audio for {speaker} first."
            )
            return

        chk_bit = sv.get("chk_bit_depth", self._chk_bit_depth)
        bd_combo = sv.get("bit_depth_combo", self._bit_depth_combo)
        mono_chk = sv.get("mono_check", self._mono_check)
        sr_cbo = sv.get("sr_combo", self._sr_combo)

        ae_chk = sv.get("ae_chk")
        use_enhancement = bool(ae_chk is not None and ae_chk.isChecked())
        use_preprocessor = True
        if use_enhancement:
            use_preprocessor = any([
                mono_chk.isChecked(),
                sv["speech_chk"].isChecked(),
                chk_bit.isChecked(),
                sr_cbo.currentData() is not None,
            ])
            model_id, _spec, model_options = self._enhancement_selection(
                sv["ae_model_combo"],
                sv["ae_variant_combo"],
                sv["ae_bwe_combo"],
            )
            if not model_id:
                return
            self._speaker_ae_job = {
                "speaker": speaker,
                "model_id": model_id,
                "options": model_options,
                "output_path": None,
                "error": None,
            }
        else:
            self._speaker_ae_job = None

        if not use_preprocessor:
            self._start_speaker_audio_enhancement(speaker, path)
            return

        output_subtype = (
            bd_combo.currentData()
            if chk_bit.isChecked()
            else "PCM_16"
        )

        safe_spk = "".join(c for c in speaker if c.isalnum() or c in " -_")
        output_name = f"speaker_{safe_spk}_processed.wav"

        settings = {
            "target_sr": sr_cbo.currentData(),
            "to_mono": mono_chk.isChecked(),
            "isolate_speech": sv["speech_chk"].isChecked(),
            "normalize": True,
            "output_subtype": output_subtype,
            "device": "cuda" if (
                self._backend and self._backend.device == "cuda"
            ) else "cpu",
            "output_name": output_name,
        }

        sv["proc_btn"].setEnabled(False)
        sv["proc_btn"].setText("⏳  Processing…")
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)

        self._w_proc = AudioProcessWorker(self._preprocessor, path, settings)
        self._w_proc.status.connect(lambda m: self._set_status(m))
        self._w_proc.finished.connect(
            lambda out, s=speaker: self._on_speaker_proc_done(s, out)
        )
        self._w_proc.error.connect(
            lambda e, s=speaker: self._on_error("Audio processing error", e,
                reset_fn=lambda: (
                    sv["proc_btn"].setEnabled(True),
                    sv["proc_btn"].setText("🔧  Process audio"),
                    self._progress.setVisible(False),
                    setattr(self, "_speaker_ae_job", None),
                ))
        )
        self._w_proc.start()

    def _on_speaker_proc_done(self, speaker: str, out: str):
        sv = self._speaker_voices.get(speaker)
        if not sv:
            return
        job = getattr(self, "_speaker_ae_job", None)
        if job and job.get("speaker") == speaker:
            self._set_speaker_reference_audio_path(speaker, out)
            sv["proc_btn"].setText("⏳  Enhancing reference…")
            self._progress.setVisible(True)
            self._progress.setRange(0, 0)
            self._set_status(
                f"[{speaker}] Audio prepared. Starting Audio Enhancement…", C["warning"]
            )
            self._start_speaker_audio_enhancement(speaker, out)
            return
        sv["proc_btn"].setEnabled(True)
        sv["proc_btn"].setText("🔧  Process audio")
        self._progress.setVisible(False)
        sv["drop"]._set(out)
        sv["player"].load(out)
        w_size_combo = sv.get("w_size", self._w_size)
        sv["tr_btn"].setEnabled(
            self._whisper_backend is not None
            and self._whisper_backend.is_downloaded(w_size_combo.currentData())
        )
        self._set_status(
            f"[{speaker}] Audio processed: {Path(out).name}", C["success"]
        )

    # ---------------------------------------------------------------------
    # Status & Helpers
    # ---------------------------------------------------------------------

    def _set_status(self, msg: str, color=None):
        self._status_lbl.setText(msg)
        self._status_lbl.setStyleSheet(f"color:{color or C['text2']};")

    def _on_error(self, title: str, tb: str, reset_fn=None):
        logger.error(f"{title}:\n{tb}")
        if reset_fn:
            try:
                reset_fn()
            except Exception:
                pass
        last_line = [l.strip() for l in tb.strip().splitlines() if l.strip()][-1]
        self._set_status(f"{title}: {last_line}", C["error"])
        QMessageBox.critical(self, title, f"{last_line}\n\nFull traceback in console.")

    # ---------------------------------------------------------------------
    # Close Event
    # ---------------------------------------------------------------------

    def closeEvent(self, e):
        workers = [
            getattr(self.srt_tab, "_worker", None),
            getattr(self.ebook_tab, "_worker", None),
            getattr(self.quick_tab, "_w_gen", None),
            getattr(self.srt_tab, "_lektor_export_thread", None),
            getattr(self.srt_tab, "_cleanup_worker", None),
            getattr(self.ebook_tab, "_cleanup_worker", None),
            getattr(self, "_w_tr", None),
            getattr(self, "_w_wdl", None),
            getattr(self, "_w_ref_audio_enhancement", None),
        ]
        for worker in workers:
            if worker is None:
                continue
            try:
                if not worker.isRunning():
                    continue
                if hasattr(worker, "cancel"):
                    worker.cancel()
                elif hasattr(worker, "request_cancel"):
                    worker.request_cancel()
                worker.wait(10000)
                if worker.isRunning():
                    worker.terminate()
                    worker.wait(3000)
            except RuntimeError:
                pass
        for bar in getattr(self, "_players", []):
            stop_play(bar)
        self.undo_manager.clear()
        e.accept()