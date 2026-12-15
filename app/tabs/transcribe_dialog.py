from __future__ import annotations

import logging
import math
import re
import subprocess
import threading
from pathlib import Path
from threading import Thread
from typing import Any, Optional

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf
from PyQt6.QtCore import QObject, QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from config import C, _btn
from transcribe_engines import TranscribeConfig, TranscribeWorker, TranscribeResult

logger = logging.getLogger(__name__)
TARGET_SAMPLE_RATE = 16000

LANGUAGES = [
    ("Afrikaans", "af"),
    ("Albanian", "sq"),
    ("Amharic", "am"),
    ("Arabic", "ar"),
    ("Armenian", "hy"),
    ("Assamese", "as"),
    ("Azerbaijani", "az"),
    ("Bashkir", "ba"),
    ("Basque", "eu"),
    ("Belarusian", "be"),
    ("Bengali", "bn"),
    ("Bosnian", "bs"),
    ("Breton", "br"),
    ("Bulgarian", "bg"),
    ("Burmese", "my"),
    ("Cantonese", "yue"),
    ("Catalan", "ca"),
    ("Chinese", "zh"),
    ("Croatian", "hr"),
    ("Czech", "cs"),
    ("Danish", "da"),
    ("Dutch", "nl"),
    ("English", "en"),
    ("Estonian", "et"),
    ("Faroese", "fo"),
    ("Finnish", "fi"),
    ("French", "fr"),
    ("Galician", "gl"),
    ("Georgian", "ka"),
    ("German", "de"),
    ("Greek", "el"),
    ("Gujarati", "gu"),
    ("Haitian Creole", "ht"),
    ("Hausa", "ha"),
    ("Hawaiian", "haw"),
    ("Hebrew", "he"),
    ("Hindi", "hi"),
    ("Hungarian", "hu"),
    ("Icelandic", "is"),
    ("Indonesian", "id"),
    ("Italian", "it"),
    ("Japanese", "ja"),
    ("Javanese", "jw"),
    ("Kannada", "kn"),
    ("Kazakh", "kk"),
    ("Khmer", "km"),
    ("Korean", "ko"),
    ("Lao", "lo"),
    ("Latin", "la"),
    ("Latvian", "lv"),
    ("Lingala", "ln"),
    ("Lithuanian", "lt"),
    ("Luxembourgish", "lb"),
    ("Macedonian", "mk"),
    ("Malagasy", "mg"),
    ("Malay", "ms"),
    ("Malayalam", "ml"),
    ("Maltese", "mt"),
    ("Maori", "mi"),
    ("Marathi", "mr"),
    ("Mongolian", "mn"),
    ("Nepali", "ne"),
    ("Norwegian", "no"),
    ("Occitan", "oc"),
    ("Pashto", "ps"),
    ("Persian", "fa"),
    ("Polish", "pl"),
    ("Portuguese", "pt"),
    ("Punjabi", "pa"),
    ("Romanian", "ro"),
    ("Russian", "ru"),
    ("Sanskrit", "sa"),
    ("Serbian", "sr"),
    ("Shona", "sn"),
    ("Sindhi", "sd"),
    ("Sinhala", "si"),
    ("Slovak", "sk"),
    ("Slovenian", "sl"),
    ("Somali", "so"),
    ("Spanish", "es"),
    ("Sundanese", "su"),
    ("Swahili", "sw"),
    ("Swedish", "sv"),
    ("Tagalog", "tl"),
    ("Tajik", "tg"),
    ("Tamil", "ta"),
    ("Tatar", "tt"),
    ("Telugu", "te"),
    ("Thai", "th"),
    ("Tibetan", "bo"),
    ("Turkish", "tr"),
    ("Turkmen", "tk"),
    ("Ukrainian", "uk"),
    ("Urdu", "ur"),
    ("Uzbek", "uz"),
    ("Vietnamese", "vi"),
    ("Welsh", "cy"),
    ("Yiddish", "yi"),
    ("Yoruba", "yo"),
]

LANGUAGE_BY_CODE = {code: name for name, code in LANGUAGES}
LANGUAGE_BY_NAME = {name.casefold(): code for name, code in LANGUAGES}


def _color(key: str, fallback: str) -> str:
    try:
        return str(C.get(key, fallback))
    except Exception:
        return fallback


class _AudioLoadSignals(QObject):
    loaded = pyqtSignal(object, int, int)
    error = pyqtSignal(str, int)


class _AudioWaveformWidget(QWidget):
    seek_requested = pyqtSignal(float)
    selections_changed = pyqtSignal(list)
    view_changed = pyqtSignal(float, float)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.audio_data: Optional[np.ndarray] = None
        self.sample_rate = TARGET_SAMPLE_RATE
        self.duration = 0.0
        self.peaks = np.empty(0, dtype=np.float32)
        self.playback_position = 0.0
        self.zoom_factor = 1.0
        self.offset = 0.0
        self.selections: list[tuple[float, float, str]] = []
        self._drag_mode: Optional[str] = None
        self._drag_type = "include"
        self._drag_start = 0.0
        self._drag_end = 0.0
        self._last_mouse_x = 0.0
        self._drag_started = False
        self.setMinimumHeight(150)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            f"background: {_color('player', '#171717')}; "
            f"border: 1px solid {_color('border', '#333333')}; border-radius: 5px;"
        )

    def set_audio_data(self, audio_data: Optional[np.ndarray], sample_rate: int) -> None:
        self.audio_data = audio_data
        self.sample_rate = max(1, int(sample_rate))
        self.selections = []
        self.playback_position = 0.0
        self.zoom_factor = 1.0
        self.offset = 0.0

        if audio_data is None or len(audio_data) == 0:
            self.duration = 0.0
            self.peaks = np.empty(0, dtype=np.float32)
        else:
            audio = np.asarray(audio_data, dtype=np.float32)
            self.audio_data = audio
            self.duration = len(audio) / self.sample_rate
            bars = min(6000, max(1, self.width() * 4))
            chunk = max(1, int(math.ceil(len(audio) / bars)))
            padded_length = int(math.ceil(len(audio) / chunk) * chunk)
            if padded_length > len(audio):
                audio = np.pad(audio, (0, padded_length - len(audio)))
            self.peaks = np.max(np.abs(audio.reshape(-1, chunk)), axis=1).astype(np.float32)

        self.selections_changed.emit([])
        self.view_changed.emit(self.offset, self.zoom_factor)
        self.update()

    def set_playback_position(self, seconds: float) -> None:
        self.playback_position = max(0.0, min(float(seconds), self.duration))
        if self.duration > 0:
            view_duration = self.duration / self.zoom_factor
            view_start = self.offset * self.duration
            view_end = view_start + view_duration
            if self.playback_position < view_start or self.playback_position > view_end:
                self.offset = max(
                    0.0,
                    min(
                        (self.playback_position - view_duration / 2.0) / self.duration,
                        1.0 - 1.0 / self.zoom_factor,
                    ),
                )
                self.view_changed.emit(self.offset, self.zoom_factor)
        self.update()

    def set_view_offset(self, offset: float) -> None:
        self.offset = max(0.0, min(float(offset), 1.0 - 1.0 / self.zoom_factor))
        self.update()

    def clear_selections(self) -> None:
        self.selections = []
        self.selections_changed.emit([])
        self.update()

    def _time_at_x(self, x: float) -> float:
        if self.duration <= 0:
            return 0.0
        view_duration = self.duration / self.zoom_factor
        return max(
            0.0,
            min(
                self.duration,
                self.offset * self.duration + (x / max(1, self.width())) * view_duration,
            ),
        )

    def _merge_selection(self, start: float, end: float, selection_type: str) -> None:
        if abs(end - start) < 0.02:
            return

        start, end = sorted((start, end))
        merged = []
        for old_start, old_end, old_type in self.selections:
            if old_type == selection_type and not (
                end < old_start - 0.25 or start > old_end + 0.25
            ):
                start = min(start, old_start)
                end = max(end, old_end)
            else:
                merged.append((old_start, old_end, old_type))
        merged.append((start, end, selection_type))
        self.selections = sorted(merged, key=lambda item: item[0])
        self.selections_changed.emit(list(self.selections))

    def _erase_selection(self, start: float, end: float, selection_type: str) -> None:
        if abs(end - start) < 0.02:
            return

        start, end = sorted((start, end))
        updated = []
        changed = False
        for old_start, old_end, old_type in self.selections:
            if old_type != selection_type or end <= old_start or start >= old_end:
                updated.append((old_start, old_end, old_type))
                continue

            changed = True
            if start - old_start >= 0.02:
                updated.append((old_start, start, old_type))
            if old_end - end >= 0.02:
                updated.append((end, old_end, old_type))

        if changed:
            self.selections = sorted(updated, key=lambda item: item[0])
            self.selections_changed.emit(list(self.selections))

    def wheelEvent(self, event) -> None:
        if self.duration <= 0:
            return

        factor = 1.2 if event.angleDelta().y() > 0 else 1.0 / 1.2
        new_zoom = max(1.0, min(300.0, self.zoom_factor * factor))
        if abs(new_zoom - self.zoom_factor) < 0.001:
            return

        mouse_ratio = event.position().x() / max(1, self.width())
        mouse_time_ratio = self.offset + mouse_ratio / self.zoom_factor
        self.zoom_factor = new_zoom
        self.offset = mouse_time_ratio - mouse_ratio / new_zoom
        self.offset = max(0.0, min(self.offset, 1.0 - 1.0 / new_zoom))
        self.view_changed.emit(self.offset, self.zoom_factor)
        self.update()
        event.accept()

    def mousePressEvent(self, event) -> None:
        if self.duration <= 0:
            return

        control = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if control and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
        ):
            if event.button() == Qt.MouseButton.LeftButton:
                self._drag_type = "include"
                erase_type = "exclude"
            else:
                self._drag_type = "exclude"
                erase_type = "include"

            has_opposite = any(item[2] == erase_type for item in self.selections)
            self._drag_mode = "erase" if has_opposite else "select"
            self._drag_type = erase_type if has_opposite else self._drag_type
            self._drag_start = self._time_at_x(event.position().x())
            self._drag_end = self._drag_start
            self.setCursor(Qt.CursorShape.CrossCursor if has_opposite else Qt.CursorShape.IBeamCursor)
            self.update()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = "pan_or_seek"
            self._last_mouse_x = event.position().x()
            self._drag_started = False
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_mode in ("select", "erase"):
            self._drag_end = self._time_at_x(event.position().x())
            self.update()
            return

        if self._drag_mode == "pan_or_seek" and event.buttons() & Qt.MouseButton.LeftButton:
            x = event.position().x()
            delta = x - self._last_mouse_x
            if abs(delta) > 3:
                self._drag_started = True
            if delta:
                view_size = 1.0 / self.zoom_factor
                self.offset -= (delta / max(1, self.width())) * view_size
                self.offset = max(0.0, min(self.offset, 1.0 - view_size))
                self._last_mouse_x = x
                self.view_changed.emit(self.offset, self.zoom_factor)
                self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_mode in ("select", "erase"):
            start, end = self._drag_start, self._time_at_x(event.position().x())
            mode = self._drag_mode
            selection_type = self._drag_type
            if mode == "select":
                self._merge_selection(start, end, selection_type)
            else:
                self._erase_selection(start, end, selection_type)
            self._drag_mode = None
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.update()
            event.accept()
            return

        if self._drag_mode == "pan_or_seek" and event.button() == Qt.MouseButton.LeftButton:
            if not self._drag_started:
                self.seek_requested.emit(self._time_at_x(event.position().x()))
            self._drag_mode = None
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.update()
            event.accept()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = self.width()
        height = self.height()
        background = QColor(_color("player", "#171717"))
        painter.fillRect(self.rect(), background)

        if self.audio_data is None or self.peaks.size == 0 or self.duration <= 0:
            painter.setPen(QColor(_color("text3", "#777777")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Load audio to display waveform")
            return

        ruler_height = 20
        wave_height = height - ruler_height
        visible_duration = self.duration / self.zoom_factor
        view_start = self.offset * self.duration
        view_end = view_start + visible_duration
        peak_count = len(self.peaks)
        first_peak = max(0, int(self.offset * peak_count))
        last_peak = min(peak_count, int((self.offset + 1.0 / self.zoom_factor) * peak_count) + 1)
        visible = self.peaks[first_peak:last_peak]

        if visible.size:
            bar_width = width / visible.size
            midpoint = wave_height / 2.0
            amplitude = max(2.0, midpoint - 4.0)
            accent = QColor(_color("accent", "#4c8ed9"))
            secondary = QColor(_color("accent2", "#6d7785"))
            for index, peak in enumerate(visible):
                absolute_index = first_peak + index
                time_at_bar = (absolute_index / peak_count) * self.duration
                x = int(index * bar_width)
                bar_h = max(2, int(float(peak) * amplitude))
                color = accent if time_at_bar <= self.playback_position else secondary
                color.setAlpha(220 if time_at_bar <= self.playback_position else 115)
                painter.fillRect(x, int(midpoint - bar_h), max(1, int(bar_width) - 1), bar_h * 2, color)

        regions = list(self.selections)
        if self._drag_mode == "select":
            regions.append((min(self._drag_start, self._drag_end), max(self._drag_start, self._drag_end), self._drag_type))
        elif self._drag_mode == "erase":
            erase_start, erase_end = sorted((self._drag_start, self._drag_end))
            x1 = int(((erase_start - view_start) / visible_duration) * width)
            x2 = int(((erase_end - view_start) / visible_duration) * width)
            painter.fillRect(x1, 0, max(1, x2 - x1), wave_height, QColor(150, 150, 150, 55))

        for start, end, region_type in regions:
            if end < view_start or start > view_end:
                continue
            x1 = int(((start - view_start) / visible_duration) * width)
            x2 = int(((end - view_start) / visible_duration) * width)
            if region_type == "include":
                fill = QColor(130, 70, 190, 75)
                edge = QColor(180, 120, 235, 220)
            else:
                fill = QColor(190, 55, 65, 75)
                edge = QColor(235, 95, 105, 220)
            painter.fillRect(x1, 0, max(1, x2 - x1), wave_height, fill)
            painter.setPen(QPen(edge, 2))
            painter.drawLine(x1, 0, x1, wave_height)
            painter.drawLine(x2, 0, x2, wave_height)

        if view_start <= self.playback_position <= view_end:
            cursor_x = int(((self.playback_position - view_start) / visible_duration) * width)
            painter.setPen(QPen(QColor(_color("success", "#48a868")), 2))
            painter.drawLine(cursor_x, 0, cursor_x, wave_height)

        painter.fillRect(0, wave_height, width, ruler_height, QColor("#111111"))
        painter.setPen(QPen(QColor("#444444"), 1))
        painter.drawLine(0, wave_height, width, wave_height)
        painter.setFont(QFont("Consolas", 8))
        painter.setPen(QColor(_color("text3", "#888888")))

        if visible_duration <= 10:
            interval = 1.0
        elif visible_duration <= 30:
            interval = 2.0
        elif visible_duration <= 90:
            interval = 5.0
        elif visible_duration <= 300:
            interval = 10.0
        elif visible_duration <= 900:
            interval = 30.0
        elif visible_duration <= 3600:
            interval = 60.0
        else:
            interval = 300.0

        tick = math.floor(view_start / interval) * interval
        last_label_right = -1000
        while tick <= view_end + interval:
            x = int(((tick - view_start) / visible_duration) * width)
            if 0 <= x <= width:
                painter.setPen(QColor("#555555"))
                painter.drawLine(x, wave_height, x, wave_height + 5)
                label = f"{int(tick // 60):02d}:{int(tick % 60):02d}"
                label_width = painter.fontMetrics().horizontalAdvance(label)
                label_x = max(2, min(width - label_width - 2, x - label_width // 2))
                if label_x > last_label_right + 8:
                    painter.setPen(QColor(_color("text3", "#888888")))
                    painter.drawText(label_x, height - 4, label)
                    last_label_right = label_x + label_width
            tick += interval


class TranscribeDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None, audio_path: Optional[str] = None):
        super().__init__(parent)

        self.audio_path: Optional[str] = None
        self.result: Optional[TranscribeResult] = None
        self.worker: Optional[TranscribeWorker] = None
        self.audio_data: Optional[np.ndarray] = None
        self.samplerate = TARGET_SAMPLE_RATE
        self._audio_load_generation = 0
        self._audio_loader_thread: Optional[Thread] = None
        self._closing = False
        self._playing = False
        self._playback_stream = None
        self._playback_index = 0
        self._playback_stop_event = threading.Event()
        self._volume = 1.0
        self._output_mode = "application"

        self._audio_load_signals = _AudioLoadSignals(self)
        self._audio_load_signals.loaded.connect(self._on_audio_loaded)
        self._audio_load_signals.error.connect(self._on_audio_load_error)

        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(40)
        self._playback_timer.timeout.connect(self._update_playback_position)

        self.setWindowTitle("Audio / Video Transcription")
        self.setMinimumSize(980, 720)
        self.resize(1160, 850)
        self.setAcceptDrops(True)

        self._build_ui()
        self._populate_asr_engines()
        self._populate_alignment_engines()
        self.asr_engine_combo.currentIndexChanged.connect(self._on_asr_engine_changed)
        self.asr_model_combo.currentIndexChanged.connect(self._on_asr_model_changed)
        self.alignment_engine_combo.currentIndexChanged.connect(self._on_alignment_engine_changed)
        self._on_asr_engine_changed()
        self._on_alignment_engine_changed()
        self._update_segmentation_mode()

        if audio_path:
            self._load_audio(audio_path)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        input_group = QGroupBox("Input")
        input_group.setToolTip("Choose the audio or video file you want to turn into text.")
        input_layout = QVBoxLayout(input_group)
        input_layout.setSpacing(8)
        input_row = QHBoxLayout()
        self.input_label = QLabel("No file loaded")
        self.input_label.setMinimumHeight(32)
        self.input_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.input_label.setStyleSheet(
            f"color: {_color('text3', '#888888')}; padding: 6px; "
            f"background: {_color('player', '#171717')}; border: 1px solid {_color('border', '#333333')};"
        )
        self.input_label.setToolTip("The file that will be transcribed.")
        input_row.addWidget(self.input_label, 1)

        self.browse_btn = QPushButton("Browse...")
        self.browse_btn.setStyleSheet(_btn(_color("accent", "#3978bd")))
        self.browse_btn.setToolTip(
            "Pick an audio or video file from your computer. "
            "You can also drag a file and drop it onto this window."
        )
        self.browse_btn.clicked.connect(self._browse_input)
        input_row.addWidget(self.browse_btn)
        input_layout.addLayout(input_row)
        layout.addWidget(input_group)

        waveform_group = QGroupBox("Audio waveform and playback")
        waveform_group.setToolTip("Listen to your file and choose which parts of it should be transcribed.")
        waveform_layout = QVBoxLayout(waveform_group)
        waveform_layout.setSpacing(8)

        self.waveform_display = _AudioWaveformWidget()
        self.waveform_display.setToolTip(
            "A picture of your audio. Louder parts look taller.\n"
            "Click to jump to a moment. Drag to move left or right. Scroll to zoom in or out.\n"
            "Hold Ctrl and drag with the left mouse button to pick a part to transcribe.\n"
            "Hold Ctrl and drag with the right mouse button to skip a part."
        )
        self.waveform_display.seek_requested.connect(self._seek_to_seconds)
        self.waveform_display.selections_changed.connect(self._on_selections_changed)
        waveform_layout.addWidget(self.waveform_display)

        playback_row = QHBoxLayout()
        playback_row.setSpacing(8)

        self.play_btn = QPushButton("Play")
        self.play_btn.setMinimumWidth(84)
        self.play_btn.setEnabled(False)
        self.play_btn.setToolTip("Play or pause the audio.")
        self.play_btn.clicked.connect(self._toggle_playback)
        playback_row.addWidget(self.play_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setMinimumWidth(84)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setToolTip("Stop playing the audio.")
        self.stop_btn.clicked.connect(self._stop_playback)
        playback_row.addWidget(self.stop_btn)

        self.position_label = QLabel("00:00 / 00:00")
        self.position_label.setMinimumWidth(120)
        self.position_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.position_label.setStyleSheet("font-family: Consolas, monospace;")
        self.position_label.setToolTip("Current time and total length of the file.")
        playback_row.addWidget(self.position_label)
        playback_row.addStretch(1)
        volume_label = QLabel("Volume")
        volume_label.setToolTip("How loud the playback is. This does not affect the transcription.")
        playback_row.addWidget(volume_label)

        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 150)
        self.volume_slider.setValue(100)
        self.volume_slider.setFixedWidth(110)
        self.volume_slider.setEnabled(False)
        self.volume_slider.setToolTip("How loud the playback is. This does not affect the transcription.")
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        playback_row.addWidget(self.volume_slider)
        waveform_layout.addLayout(playback_row)

        selection_row = QHBoxLayout()
        self.selection_info = QLabel("No regions selected. The entire file will be transcribed.")
        self.selection_info.setWordWrap(True)
        self.selection_info.setStyleSheet(f"color: {_color('text3', '#888888')};")
        self.selection_info.setToolTip("Shows which parts of the file will be transcribed.")
        selection_row.addWidget(self.selection_info, 1)
        self.clear_regions_btn = QPushButton("Clear regions")
        self.clear_regions_btn.setToolTip(
            "Remove all parts you marked, so the whole file will be transcribed again."
        )
        self.clear_regions_btn.clicked.connect(self.waveform_display.clear_selections)
        selection_row.addWidget(self.clear_regions_btn)
        waveform_layout.addLayout(selection_row)

        instructions = QLabel(
            "Click to seek · Drag to pan · Scroll to zoom · "
            "Ctrl + left-drag to include · Ctrl + right-drag to exclude"
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet(f"color: {_color('text3', '#888888')}; font-size: 10px;")
        instructions.setToolTip(
            "Include: only the marked parts are transcribed.\n"
            "Exclude: the marked parts are skipped and everything else is transcribed."
        )
        waveform_layout.addWidget(instructions)
        layout.addWidget(waveform_group)

        engines_group = QGroupBox("Recognition and alignment")
        engines_group.setToolTip(
            "Choose how the speech is turned into text and how each word gets its exact time."
        )
        engines_layout = QGridLayout(engines_group)
        engines_layout.setHorizontalSpacing(12)
        engines_layout.setVerticalSpacing(8)
        engines_layout.setColumnStretch(1, 1)
        engines_layout.setColumnStretch(3, 1)

        asr_engine_tip = (
            "The program that listens to your audio and writes down what is said. "
            "Different programs differ in speed, accuracy and the languages they understand."
        )
        asr_engine_label = QLabel("ASR engine:")
        asr_engine_label.setToolTip(asr_engine_tip)
        engines_layout.addWidget(asr_engine_label, 0, 0)
        self.asr_engine_combo = QComboBox()
        self.asr_engine_combo.setMinimumWidth(190)
        self.asr_engine_combo.setToolTip(asr_engine_tip)
        engines_layout.addWidget(self.asr_engine_combo, 0, 1)

        asr_model_tip = (
            "The version of the chosen program. Bigger models are usually more accurate "
            "but slower and need more memory. Some models must be downloaded first."
        )
        asr_model_label = QLabel("ASR model:")
        asr_model_label.setToolTip(asr_model_tip)
        engines_layout.addWidget(asr_model_label, 0, 2)
        self.asr_model_combo = QComboBox()
        self.asr_model_combo.setMinimumWidth(190)
        self.asr_model_combo.setToolTip(asr_model_tip)
        engines_layout.addWidget(self.asr_model_combo, 0, 3)

        alignment_engine_tip = (
            "Finds the exact moment each word is spoken, so subtitles appear at the right time."
        )
        alignment_engine_label = QLabel("Alignment engine:")
        alignment_engine_label.setToolTip(alignment_engine_tip)
        engines_layout.addWidget(alignment_engine_label, 1, 0)
        self.alignment_engine_combo = QComboBox()
        self.alignment_engine_combo.setMinimumWidth(190)
        self.alignment_engine_combo.setToolTip(alignment_engine_tip)
        engines_layout.addWidget(self.alignment_engine_combo, 1, 1)

        alignment_model_tip = (
            "The version of the timing program. The default choice is usually the best one."
        )
        self.alignment_model_label = QLabel("Alignment model:")
        self.alignment_model_label.setToolTip(alignment_model_tip)
        engines_layout.addWidget(self.alignment_model_label, 1, 2)
        self.alignment_model_combo = QComboBox()
        self.alignment_model_combo.setMinimumWidth(190)
        self.alignment_model_combo.setToolTip(alignment_model_tip)
        engines_layout.addWidget(self.alignment_model_combo, 1, 3)

        device_tip = (
            "CPU works on every computer but is slower.\n"
            "CUDA uses an NVIDIA graphics card and is much faster, but only works if you have one."
        )
        device_label = QLabel("Device:")
        device_label.setToolTip(device_tip)
        engines_layout.addWidget(device_label, 2, 0)
        self.device_combo = QComboBox()
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("CUDA", "cuda")
        self.device_combo.setToolTip(device_tip)
        engines_layout.addWidget(self.device_combo, 2, 1)

        language_tip = (
            "The language spoken in your recording. "
            "Choosing it yourself is usually more reliable than letting the program guess."
        )
        language_label = QLabel("Language:")
        language_label.setToolTip(language_tip)
        engines_layout.addWidget(language_label, 2, 2)
        self.language_combo = QComboBox()
        self.language_combo.setMinimumWidth(190)
        self.language_combo.setMaxVisibleItems(20)
        self.language_combo.setToolTip(language_tip)
        engines_layout.addWidget(self.language_combo, 2, 3)

        self.extract_speech_check = QCheckBox("Extract speech before transcription (experimental)")
        self.extract_speech_check.setChecked(False)
        self.extract_speech_check.setToolTip(
            "Removes music and background noise first, so only the voice is transcribed. "
            "This can help with noisy recordings, but it takes longer and may not always work well."
        )
        engines_layout.addWidget(self.extract_speech_check, 3, 0, 1, 4)
        layout.addWidget(engines_group)

        advanced_group = QGroupBox("Segmentation")
        advanced_group.setToolTip("Choose how the text is split into subtitle lines and who is speaking.")
        advanced_layout = QGridLayout(advanced_group)
        advanced_layout.setHorizontalSpacing(12)
        advanced_layout.setVerticalSpacing(9)
        advanced_layout.setColumnStretch(1, 1)
        advanced_layout.setColumnStretch(3, 1)

        segmentation_tip = (
            "Standard subtitles: short lines that are easy to read on a video.\n"
            "Full sentences for TTS: complete sentences, better for voice generation."
        )
        self.segmentation_label = QLabel("Mode:")
        self.segmentation_label.setToolTip(segmentation_tip)
        advanced_layout.addWidget(self.segmentation_label, 0, 0)
        self.segmentation_combo = QComboBox()
        self.segmentation_combo.addItem("Standard subtitles", "standard")
        self.segmentation_combo.addItem("Full sentences for TTS", "tts")
        self.segmentation_combo.setCurrentIndex(self.segmentation_combo.findData("tts"))
        self.segmentation_combo.setToolTip(segmentation_tip)
        advanced_layout.addWidget(self.segmentation_combo, 0, 1)

        self.speaker_labels_check = QCheckBox("Include speaker labels")
        self.speaker_labels_check.setChecked(False)
        self.speaker_labels_check.setToolTip(
            "Marks who is speaking, for example SPEAKER_00 and SPEAKER_01.\n"
            "If the chosen ASR engine cannot tell speakers apart, the program runs an extra "
            "speaker detection step. This takes more time and some speaker detection tools "
            "need a free HuggingFace access token.\n"
            "Only used with \"Transcribe to application\". It is skipped when you create an SRT file.\n"
            "Leave it off if your recording has only one speaker."
        )
        advanced_layout.addWidget(self.speaker_labels_check, 0, 2, 1, 2)

        pattern_tip = (
            "How many words go into each subtitle. The numbers repeat in order.\n"
            "For example, 3,4 means 3 words, then 4 words, then 3 again, and so on."
        )
        self.pattern_label = QLabel("Word pattern:")
        self.pattern_label.setToolTip(pattern_tip)
        advanced_layout.addWidget(self.pattern_label, 1, 0)
        self.pattern_edit = QLineEdit("3,4")
        self.pattern_edit.setMaximumWidth(180)
        self.pattern_edit.setToolTip(pattern_tip)
        advanced_layout.addWidget(self.pattern_edit, 1, 1)

        min_pause_tip = "If the speaker is silent for at least this long, a new subtitle starts."
        self.min_pause_label = QLabel("Minimum pause:")
        self.min_pause_label.setToolTip(min_pause_tip)
        advanced_layout.addWidget(self.min_pause_label, 1, 2)
        self.min_pause_spin = QDoubleSpinBox()
        self.min_pause_spin.setRange(0.1, 3.0)
        self.min_pause_spin.setSingleStep(0.1)
        self.min_pause_spin.setDecimals(1)
        self.min_pause_spin.setValue(0.6)
        self.min_pause_spin.setSuffix(" s")
        self.min_pause_spin.setToolTip(min_pause_tip)
        advanced_layout.addWidget(self.min_pause_spin, 1, 3)

        min_duration_tip = (
            "Subtitles shorter than this are joined with a neighbouring one, "
            "so they do not flash by too quickly."
        )
        self.min_duration_label = QLabel("Minimum segment duration:")
        self.min_duration_label.setToolTip(min_duration_tip)
        advanced_layout.addWidget(self.min_duration_label, 2, 0)
        self.min_duration_spin = QDoubleSpinBox()
        self.min_duration_spin.setRange(0.5, 5.0)
        self.min_duration_spin.setSingleStep(0.1)
        self.min_duration_spin.setDecimals(1)
        self.min_duration_spin.setValue(1.0)
        self.min_duration_spin.setSuffix(" s")
        self.min_duration_spin.setToolTip(min_duration_tip)
        advanced_layout.addWidget(self.min_duration_spin, 2, 1)

        max_line_tip = "The longest a single subtitle can be. Longer text is split into more subtitles."
        self.max_line_label = QLabel("Maximum line length:")
        self.max_line_label.setToolTip(max_line_tip)
        advanced_layout.addWidget(self.max_line_label, 2, 2)
        self.max_line_spin = QSpinBox()
        self.max_line_spin.setRange(20, 100)
        self.max_line_spin.setValue(42)
        self.max_line_spin.setSuffix(" characters")
        self.max_line_spin.setToolTip(max_line_tip)
        advanced_layout.addWidget(self.max_line_spin, 2, 3)

        self._standard_mode_widgets = (
            self.pattern_label,
            self.pattern_edit,
            self.min_duration_label,
            self.min_duration_spin,
            self.max_line_label,
            self.max_line_spin,
        )
        self.segmentation_combo.currentIndexChanged.connect(
            self._update_segmentation_mode
        )
        layout.addWidget(advanced_group)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.progress_bar.setToolTip("How much of the work is finished.")
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Select an audio or video file to begin.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color: {_color('text3', '#888888')}; font-size: 11px;")
        self.status_label.setToolTip("Shows what the program is doing right now.")
        layout.addWidget(self.status_label)

        layout.addStretch(1)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        button_row = QHBoxLayout()
        self.transcribe_btn = QPushButton("Transcribe to application")
        self.transcribe_btn.setStyleSheet(_btn(_color("accent", "#3978bd")))
        self.transcribe_btn.setMinimumHeight(40)
        self.transcribe_btn.setEnabled(False)
        self.transcribe_btn.setToolTip(
            "Turn the speech into text and send the result to the application."
        )
        self.transcribe_btn.clicked.connect(
            lambda _checked=False: self._start_transcription("application")
        )
        button_row.addWidget(self.transcribe_btn)

        self.srt_btn = QPushButton("Create SRT")
        self.srt_btn.setStyleSheet(_btn(_color("accent", "#3978bd")))
        self.srt_btn.setMinimumHeight(40)
        self.srt_btn.setEnabled(False)
        self.srt_btn.setToolTip(
            "Turn the speech into text and save it as a subtitle file (.srt) "
            "that video players can show. Speaker labels are not added to SRT files."
        )
        self.srt_btn.clicked.connect(
            lambda _checked=False: self._start_transcription("srt")
        )
        button_row.addWidget(self.srt_btn)

        self.cancel_btn = QPushButton("Cancel transcription")
        self.cancel_btn.setStyleSheet(_btn(_color("warning", "#a65b35")))
        self.cancel_btn.setMinimumHeight(40)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setToolTip("Stop the transcription that is running now.")
        self.cancel_btn.clicked.connect(self._cancel_transcription)
        button_row.addWidget(self.cancel_btn)

        button_row.addStretch(1)
        self.close_btn = QPushButton("Close")
        self.close_btn.setMinimumHeight(40)
        self.close_btn.setToolTip("Close this window.")
        self.close_btn.clicked.connect(self.reject)
        button_row.addWidget(self.close_btn)
        root.addLayout(button_row)

    def _update_segmentation_mode(self, *_args) -> None:
        standard_mode = self.segmentation_combo.currentData() == "standard"
        for widget in self._standard_mode_widgets:
            widget.setVisible(standard_mode)

    @staticmethod
    def _normalise_model_entries(entries: Any) -> list[tuple[str, str]]:
        result = []
        if entries is None:
            return result
        if isinstance(entries, dict):
            entries = list(entries.items())
        try:
            iterator = list(entries)
        except TypeError:
            return result

        for entry in iterator:
            if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                model_id, model_name = entry[0], entry[1]
            else:
                model_id = getattr(entry, "model_id", getattr(entry, "id", None))
                model_name = getattr(entry, "display_name", getattr(entry, "name", None))
                if model_id is None:
                    model_id = entry
                if model_name is None:
                    model_name = entry
            if model_id is not None:
                result.append((str(model_id), str(model_name)))
        return result

    def _populate_asr_engines(self) -> None:
        self.asr_engine_combo.clear()
        try:
            from asr_engines import registered_engines

            engines = list(registered_engines())
        except Exception as exc:
            logger.exception("Could not register ASR engines")
            engines = []
            self.status_label.setText(f"Could not load ASR engines: {exc}")

        for engine in engines:
            self.asr_engine_combo.addItem(
                str(getattr(engine, "display_name", getattr(engine, "engine_id", "ASR engine"))),
                getattr(engine, "engine_id", None),
            )

        if not engines:
            self.asr_engine_combo.addItem("No ASR engines available", None)

    def _populate_alignment_engines(self) -> None:
        self.alignment_engine_combo.clear()
        try:
            from alignment_engines import registered_engines

            engines = list(registered_engines())
        except Exception as exc:
            logger.exception("Could not register alignment engines")
            engines = []
            self.status_label.setText(f"Could not load alignment engines: {exc}")

        for engine in engines:
            self.alignment_engine_combo.addItem(
                str(getattr(engine, "display_name", getattr(engine, "engine_id", "Alignment engine"))),
                getattr(engine, "engine_id", None),
            )

        if not engines:
            self.alignment_engine_combo.addItem("No alignment engine available", None)

    def _get_asr_engine(self):
        engine_id = self.asr_engine_combo.currentData()
        if not engine_id:
            return None
        try:
            from asr_engines import get_engine

            return get_engine(engine_id)
        except Exception:
            logger.exception("Could not load ASR engine %s", engine_id)
            return None

    def _get_alignment_engine(self):
        engine_id = self.alignment_engine_combo.currentData()
        if not engine_id:
            return None
        try:
            from alignment_engines import get_engine

            return get_engine(engine_id)
        except Exception:
            logger.exception("Could not load alignment engine %s", engine_id)
            return None

    def _on_asr_engine_changed(self, *_args) -> None:
        engine = self._get_asr_engine()
        previous_model = self.asr_model_combo.currentData()
        self.asr_model_combo.blockSignals(True)
        self.asr_model_combo.clear()

        if engine is not None:
            try:
                models = self._normalise_model_entries(engine.models())
            except Exception as exc:
                logger.exception("Could not list ASR models")
                models = []
                self.status_label.setText(f"Could not load ASR models: {exc}")

            for model_id, model_name in models:
                self.asr_model_combo.addItem(model_name, model_id)

        if not self.asr_model_combo.count():
            self.asr_model_combo.addItem("No models available", None)
        else:
            index = self.asr_model_combo.findData(previous_model)
            if index >= 0:
                self.asr_model_combo.setCurrentIndex(index)

        self.asr_model_combo.blockSignals(False)
        self._populate_languages(engine, self.asr_model_combo.currentData())

        if engine is not None and getattr(engine, "engine_id", "") == "cohere_transcribe_2":
            alignment_index = self.alignment_engine_combo.findData("cohere_transcribe_2")
            if alignment_index >= 0:
                self.alignment_engine_combo.setCurrentIndex(alignment_index)

    def _on_asr_model_changed(self, *_args) -> None:
        self._populate_languages(
            self._get_asr_engine(),
            self.asr_model_combo.currentData(),
        )

    def _on_alignment_engine_changed(self, *_args) -> None:
        engine = self._get_alignment_engine()
        previous_model = self.alignment_model_combo.currentData()
        self.alignment_model_combo.clear()

        if engine is not None:
            try:
                models = self._normalise_model_entries(engine.models())
            except Exception as exc:
                logger.exception("Could not list alignment models")
                models = []
                self.status_label.setText(f"Could not load alignment models: {exc}")

            for model_id, model_name in models:
                self.alignment_model_combo.addItem(model_name, model_id)

        if not self.alignment_model_combo.count():
            self.alignment_model_combo.addItem("Automatic", None)
        else:
            previous_index = self.alignment_model_combo.findData(previous_model)
            automatic_index = next(
                (
                    index
                    for index in range(self.alignment_model_combo.count())
                    if "automatic" in str(self.alignment_model_combo.itemText(index)).casefold()
                    or "automatic" in str(self.alignment_model_combo.itemData(index)).casefold()
                ),
                -1,
            )
            if previous_index >= 0:
                self.alignment_model_combo.setCurrentIndex(previous_index)
            elif automatic_index >= 0:
                self.alignment_model_combo.setCurrentIndex(automatic_index)

        self._update_alignment_model_visibility()

    def _update_alignment_model_visibility(self) -> None:
        show_model = self.alignment_model_combo.count() > 1
        self.alignment_model_label.setVisible(show_model)
        self.alignment_model_combo.setVisible(show_model)

    @staticmethod
    def _normalise_language_entries(value: Any) -> Optional[list[tuple[str, str]]]:
        if callable(value):
            try:
                value = value()
            except Exception:
                return None

        if isinstance(value, dict):
            raw_entries = list(value.items())
        elif isinstance(value, (list, tuple, set)):
            raw_entries = list(value)
        else:
            return None

        entries = []
        for item in raw_entries:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                first, second = str(item[0]), str(item[1])
                if first.casefold() in LANGUAGE_BY_CODE:
                    code, name = first.casefold(), second
                elif second.casefold() in LANGUAGE_BY_CODE:
                    code, name = second.casefold(), first
                else:
                    continue
            else:
                value_text = str(item).strip()
                if value_text.casefold() in LANGUAGE_BY_CODE:
                    code = value_text.casefold()
                    name = LANGUAGE_BY_CODE[code]
                elif value_text.casefold() in LANGUAGE_BY_NAME:
                    code = LANGUAGE_BY_NAME[value_text.casefold()]
                    name = value_text
                else:
                    continue
            entries.append((name, code))

        unique = {}
        for name, code in entries:
            unique[code] = (name, code)
        return list(unique.values()) or None

    @classmethod
    def _language_entries_from_engine(
        cls,
        engine: Any,
        model_id: Optional[str] = None,
    ) -> Optional[list[tuple[str, str]]]:
        if engine is None:
            return None

        model_methods = (
            "languages_for_model",
            "get_supported_languages",
            "supported_languages_for_model",
        )
        if model_id:
            for method_name in model_methods:
                method = getattr(engine, method_name, None)
                if callable(method):
                    for args, kwargs in (
                        ((model_id,), {}),
                        ((), {"model_id": model_id}),
                    ):
                        try:
                            entries = cls._normalise_language_entries(method(*args, **kwargs))
                        except TypeError:
                            continue
                        except Exception:
                            logger.debug("Language lookup failed: %s", method_name, exc_info=True)
                            break
                        if entries:
                            return entries

        for attribute in (
            "supported_languages",
            "available_languages",
            "language_options",
            "languages",
        ):
            value = getattr(engine, attribute, None)
            if callable(value):
                for args, kwargs in (
                    ((model_id,), {}) if model_id else ((), {}),
                    ((), {}),
                ):
                    try:
                        entries = cls._normalise_language_entries(value(*args, **kwargs))
                    except TypeError:
                        continue
                    except Exception:
                        logger.debug("Could not read engine language list", exc_info=True)
                        break
                    if entries:
                        return entries
            else:
                entries = cls._normalise_language_entries(value)
                if entries:
                    return entries

        return None

    def _populate_languages(
        self,
        engine: Any = None,
        model_id: Optional[str] = None,
    ) -> None:
        current = self.language_combo.currentData()
        self.language_combo.blockSignals(True)
        self.language_combo.clear()
        self.language_combo.addItem("Auto-detect", "")

        entries = self._language_entries_from_engine(engine, model_id)
        if not entries:
            entries = LANGUAGES

        for name, code in sorted(entries, key=lambda item: item[0].casefold()):
            self.language_combo.addItem(name, code)

        index = self.language_combo.findData(current)
        self.language_combo.setCurrentIndex(index if index >= 0 else 0)
        self.language_combo.blockSignals(False)

    @staticmethod
    def _decode_with_ffmpeg(path: str) -> tuple[np.ndarray, int]:
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            timeout=1800,
        )
        audio = np.frombuffer(completed.stdout, dtype=np.float32).copy()
        if audio.size == 0:
            raise ValueError("FFmpeg returned an empty audio stream.")
        return audio, TARGET_SAMPLE_RATE

    @classmethod
    def _read_audio_file(cls, path: str) -> tuple[np.ndarray, int]:
        suffix = Path(path).suffix.lower()
        video_extensions = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv", ".webm", ".m4v"}

        if suffix in video_extensions:
            try:
                return cls._decode_with_ffmpeg(path)
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "FFmpeg is required to extract audio from video files. "
                    "Install FFmpeg and make sure ffmpeg.exe is available on PATH."
                ) from exc
            except subprocess.CalledProcessError as exc:
                details = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
                raise RuntimeError(f"FFmpeg could not extract an audio track:\n{details}") from exc

        soundfile_error = None
        try:
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
            if audio.size == 0:
                raise ValueError("The selected file contains no audio samples.")
            if audio.ndim > 1:
                audio = audio.mean(axis=1, dtype=np.float32)
            if sample_rate != TARGET_SAMPLE_RATE:
                audio = librosa.resample(
                    audio,
                    orig_sr=sample_rate,
                    target_sr=TARGET_SAMPLE_RATE,
                )
            return np.asarray(audio, dtype=np.float32), TARGET_SAMPLE_RATE
        except Exception as exc:
            soundfile_error = exc
            logger.debug("SoundFile could not read %s: %s", path, exc)

        try:
            return cls._decode_with_ffmpeg(path)
        except FileNotFoundError:
            try:
                audio, _ = librosa.load(
                    path,
                    sr=TARGET_SAMPLE_RATE,
                    mono=True,
                    dtype=np.float32,
                )
                if audio.size == 0:
                    raise ValueError("The selected file contains no audio samples.")
                return np.asarray(audio, dtype=np.float32), TARGET_SAMPLE_RATE
            except Exception as librosa_error:
                raise RuntimeError(
                    "Could not decode the selected audio file.\n\n"
                    f"SoundFile: {soundfile_error}\n"
                    f"librosa: {librosa_error}"
                ) from librosa_error
        except Exception as ffmpeg_error:
            try:
                audio, _ = librosa.load(
                    path,
                    sr=TARGET_SAMPLE_RATE,
                    mono=True,
                    dtype=np.float32,
                )
                if audio.size == 0:
                    raise ValueError("The selected file contains no audio samples.")
                return np.asarray(audio, dtype=np.float32), TARGET_SAMPLE_RATE
            except Exception as librosa_error:
                raise RuntimeError(
                    "Could not decode the selected audio file. Check that the file "
                    "contains a valid audio stream and that FFmpeg or a compatible decoder is installed.\n\n"
                    f"SoundFile: {soundfile_error}\n"
                    f"FFmpeg: {ffmpeg_error}\n"
                    f"librosa: {librosa_error}"
                ) from librosa_error

    def _browse_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select audio or video file",
            "",
            (
                "Media files (*.wav *.mp3 *.flac *.ogg *.m4a *.wma *.aac "
                "*.mp4 *.avi *.mkv *.mov *.webm *.m4v *.flv *.wmv);;"
                "All files (*)"
            ),
        )
        if path:
            self._load_audio(path)

    def _load_audio(self, path: str) -> None:
        file_path = Path(path).expanduser()
        if not file_path.is_file():
            QMessageBox.warning(self, "File not found", f"File does not exist:\n{file_path}")
            return

        self._pause_playback()
        self._audio_load_generation += 1
        generation = self._audio_load_generation
        media_path = str(file_path.resolve())
        self.audio_path = media_path
        self.audio_data = None
        self._playback_index = 0
        self.waveform_display.set_audio_data(None, TARGET_SAMPLE_RATE)
        self.input_label.setText(file_path.name)
        self.input_label.setStyleSheet(
            f"color: {_color('text', '#dddddd')}; padding: 6px; "
            f"background: {_color('player', '#171717')}; border: 1px solid {_color('border', '#333333')};"
        )
        self.browse_btn.setEnabled(False)
        self.transcribe_btn.setEnabled(False)
        self.srt_btn.setEnabled(False)
        self.play_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.volume_slider.setEnabled(False)
        self.status_label.setText("Loading audio...")
        self.status_label.setStyleSheet(f"color: {_color('text3', '#888888')};")

        def load_worker() -> None:
            try:
                audio_data, sample_rate = self._read_audio_file(media_path)
                if not self._closing:
                    self._audio_load_signals.loaded.emit(audio_data, sample_rate, generation)
            except Exception as exc:
                logger.exception("Failed to load audio from %s", media_path)
                if not self._closing:
                    self._audio_load_signals.error.emit(str(exc), generation)

        self._audio_loader_thread = Thread(target=load_worker, daemon=True)
        self._audio_loader_thread.start()

    def _on_audio_loaded(self, audio_data: np.ndarray, sample_rate: int, generation: int) -> None:
        if generation != self._audio_load_generation or self._closing:
            return

        audio_data = np.asarray(audio_data, dtype=np.float32)
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1, dtype=np.float32)
        if audio_data.size == 0:
            self._on_audio_load_error("The selected file contains no audio samples.", generation)
            return

        self.audio_data = audio_data
        self.samplerate = int(sample_rate)
        self._playback_index = 0
        self.waveform_display.set_audio_data(audio_data, self.samplerate)
        self.browse_btn.setEnabled(True)
        self.transcribe_btn.setEnabled(True)
        self.srt_btn.setEnabled(True)
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.volume_slider.setEnabled(True)
        duration = len(audio_data) / max(1, self.samplerate)
        self._update_position_label(0.0, duration)
        self.status_label.setText(
            f"Loaded {duration:.1f} seconds of audio at {self.samplerate} Hz."
        )

    def _on_audio_load_error(self, error_message: str, generation: int) -> None:
        if generation != self._audio_load_generation or self._closing:
            return
        self.browse_btn.setEnabled(True)
        self.transcribe_btn.setEnabled(False)
        self.srt_btn.setEnabled(False)
        self.play_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.volume_slider.setEnabled(False)
        self.status_label.setText(f"Audio loading failed: {error_message}")
        self.status_label.setStyleSheet(f"color: {_color('error', '#d9534f')};")
        QMessageBox.critical(self, "Audio loading error", error_message)

    @staticmethod
    def _format_time(seconds: float) -> str:
        total = max(0, int(seconds))
        hours, remainder = divmod(total, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _update_position_label(self, position: float, duration: float) -> None:
        self.position_label.setText(
            f"{self._format_time(position)} / {self._format_time(duration)}"
        )

    def _on_volume_changed(self, value: int) -> None:
        self._volume = max(0.0, float(value) / 100.0)

    def _toggle_playback(self) -> None:
        if self._playing:
            self._pause_playback()
        else:
            self._start_playback()

    def _start_playback(self) -> None:
        if self.audio_data is None or self.audio_data.size == 0:
            QMessageBox.warning(self, "No audio", "Load an audio or video file first.")
            return
        if self._playing:
            return
        if self._playback_index >= len(self.audio_data):
            self._playback_index = 0

        self._playback_stop_event = threading.Event()
        self._playing = True
        start_index = self._playback_index
        audio_data = self.audio_data
        stop_event = self._playback_stop_event

        def audio_callback(outdata, frames, time_info, status) -> None:
            if stop_event.is_set():
                outdata.fill(0)
                raise sd.CallbackStop

            start = self._playback_index
            end = min(len(audio_data), start + frames)
            count = max(0, end - start)
            outdata.fill(0)
            if count:
                outdata[:count, 0] = audio_data[start:end] * self._volume
                self._playback_index = end
            if count < frames or end >= len(audio_data):
                raise sd.CallbackStop

        try:
            self._playback_index = start_index
            self._playback_stream = sd.OutputStream(
                samplerate=self.samplerate,
                channels=1,
                dtype="float32",
                callback=audio_callback,
            )
            self._playback_stream.start()
            self._playing = True
            self.play_btn.setText("Pause")
            self._playback_timer.start()
        except Exception as exc:
            self._playing = False
            self.play_btn.setText("Play")
            self._close_playback_stream()
            QMessageBox.critical(self, "Playback error", str(exc))

    def _close_playback_stream(self) -> None:
        stream = self._playback_stream
        self._playback_stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _pause_playback(self) -> None:
        if not self._playing and self._playback_stream is None:
            self.play_btn.setText("Play")
            self._playback_timer.stop()
            return

        self._playing = False
        self._playback_stop_event.set()
        self._playback_timer.stop()
        self._close_playback_stream()
        self.play_btn.setText("Play")
        self._refresh_playback_ui()

    def _stop_playback(self, *_args) -> None:
        self._playing = False
        self._playback_stop_event.set()
        self._playback_timer.stop()
        self._close_playback_stream()
        self._playback_index = 0
        self.play_btn.setText("Play")
        self._refresh_playback_ui()

    def _update_playback_position(self) -> None:
        if self.audio_data is None:
            self._pause_playback()
            return

        if self._playback_index >= len(self.audio_data):
            duration = len(self.audio_data) / max(1, self.samplerate)
            self._playing = False
            self._playback_stop_event.set()
            self._playback_timer.stop()
            self._close_playback_stream()
            self.play_btn.setText("Play")
            self._playback_index = len(self.audio_data)
            self._refresh_playback_ui()
            self._update_position_label(duration, duration)
            return

        self._refresh_playback_ui()

    def _refresh_playback_ui(self) -> None:
        if self.audio_data is None:
            return
        duration = len(self.audio_data) / max(1, self.samplerate)
        position = self._playback_index / max(1, self.samplerate)
        self.waveform_display.set_playback_position(position)
        self._update_position_label(position, duration)

    def _seek_to_seconds(self, seconds: float) -> None:
        if self.audio_data is None:
            return
        was_playing = self._playing
        if was_playing:
            self._pause_playback()
        maximum = len(self.audio_data) / max(1, self.samplerate)
        seconds = max(0.0, min(float(seconds), maximum))
        self._playback_index = min(len(self.audio_data), int(seconds * self.samplerate))
        self._refresh_playback_ui()
        if was_playing:
            self._start_playback()

    def _on_selections_changed(self, selections: list) -> None:
        if not selections:
            self.selection_info.setText("No regions selected. The entire file will be transcribed.")
            return

        includes = [item for item in selections if item[2] == "include"]
        excludes = [item for item in selections if item[2] == "exclude"]
        total = sum(end - start for start, end, _ in selections)
        parts = []
        if includes:
            parts.append(f"{len(includes)} included")
        if excludes:
            parts.append(f"{len(excludes)} excluded")
        self.selection_info.setText(
            f"{len(selections)} regions ({', '.join(parts)}), "
            f"total selected duration: {self._format_time(total)}"
        )

    def _start_transcription(self, mode: str = "application") -> None:
        if not self.audio_path or self.audio_data is None:
            QMessageBox.warning(self, "No audio", "Load an audio or video file first.")
            return

        if self.worker is not None and self.worker.isRunning():
            return

        asr_engine_id = self.asr_engine_combo.currentData()
        asr_model = self.asr_model_combo.currentData()
        if not asr_engine_id or not asr_model:
            QMessageBox.warning(
                self,
                "ASR model unavailable",
                "Select an available ASR engine and model.",
            )
            return

        segmentation_mode = self.segmentation_combo.currentData()
        if segmentation_mode == "standard":
            try:
                word_pattern = [
                    int(part.strip())
                    for part in self.pattern_edit.text().split(",")
                    if part.strip()
                ]
                if not word_pattern or any(value <= 0 for value in word_pattern):
                    raise ValueError
            except ValueError:
                QMessageBox.warning(
                    self,
                    "Invalid word pattern",
                    "Enter positive integers separated by commas, for example: 3,4.",
                )
                return
        else:
            word_pattern = [3, 4]

        include_ranges = [
            (start, end)
            for start, end, region_type in self.waveform_display.selections
            if region_type == "include"
        ]
        exclude_ranges = [
            (start, end)
            for start, end, region_type in self.waveform_display.selections
            if region_type == "exclude"
        ]

        if include_ranges and exclude_ranges:
            QMessageBox.information(
                self,
                "Region selection",
                "Included regions take priority. Excluded regions will be ignored.",
            )
            exclude_ranges = []

        extract_speech = self.extract_speech_check.isChecked()
        speech_engine_id = ""
        speech_model_id = ""
        if extract_speech:
            from speech_extractor_engines import choose_engine_dialog

            choice = choose_engine_dialog(self)
            if choice is None:
                return
            speech_engine_id, speech_model_id = choice

        speaker_labels_enabled = self.speaker_labels_check.isChecked() and mode != "srt"

        try:
            config = TranscribeConfig(
                asr_engine_id=asr_engine_id,
                asr_model=asr_model,
                alignment_engine_id=self.alignment_engine_combo.currentData(),
                alignment_model=self.alignment_model_combo.currentData(),
                device=self.device_combo.currentData(),
                language=self.language_combo.currentData(),
                word_pattern=word_pattern,
                min_pause=self.min_pause_spin.value(),
                min_duration=self.min_duration_spin.value(),
                max_line_length=self.max_line_spin.value(),
                segmentation_mode=segmentation_mode,
                speaker_labels=speaker_labels_enabled,
                extract_speech=extract_speech,
                speech_engine_id=speech_engine_id,
                speech_model_id=speech_model_id,
            )
            self.worker = TranscribeWorker(
                self.audio_path,
                config,
                include_ranges or None,
                exclude_ranges or None,
            )
            self.worker.progress.connect(self._on_progress)
            self.worker.finished.connect(self._on_finished)
            self.worker.error.connect(self._on_error)
        except Exception as exc:
            logger.exception("Could not create transcription worker")
            QMessageBox.critical(self, "Transcription error", str(exc))
            return

        self._output_mode = "srt" if mode == "srt" else "application"
        self._pause_playback()
        self.browse_btn.setEnabled(False)
        self.transcribe_btn.setVisible(False)
        self.srt_btn.setVisible(False)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)
        self.close_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText("Starting transcription...")
        self.status_label.setStyleSheet(f"color: {_color('text3', '#888888')};")

        try:
            self.worker.start()
        except Exception as exc:
            logger.exception("Could not start transcription worker")
            self._restore_idle_controls()
            QMessageBox.critical(self, "Transcription error", str(exc))

    def _restore_idle_controls(self) -> None:
        self.browse_btn.setEnabled(True)
        self.transcribe_btn.setVisible(True)
        self.transcribe_btn.setEnabled(self.audio_data is not None)
        self.srt_btn.setVisible(True)
        self.srt_btn.setEnabled(self.audio_data is not None)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setEnabled(True)
        self.close_btn.setEnabled(True)
        self.progress_bar.setVisible(False)

    def _cancel_transcription(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.cancel_btn.setEnabled(False)
            self.worker.request_cancel()
            self.status_label.setText("Cancelling transcription...")

    def _on_progress(self, fraction: Optional[float], message: str) -> None:
        self.status_label.setText(str(message))
        if fraction is None:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, 100)
            try:
                value = int(max(0.0, min(1.0, float(fraction))) * 100)
            except (TypeError, ValueError):
                value = 0
            self.progress_bar.setValue(value)

    def _on_finished(self, result: TranscribeResult) -> None:
        self.result = result
        segments = getattr(result, "segments", []) or []
        self.progress_bar.setVisible(False)
        self._restore_idle_controls()

        if self._output_mode == "srt":
            self.status_label.setText(f"Transcription completed: {len(segments)} segments.")
            self.status_label.setStyleSheet(f"color: {_color('text3', '#888888')};")
            self._save_srt(result)
            return

        self.status_label.setText(f"Transcription completed: {len(segments)} segments.")
        self.status_label.setStyleSheet(
            f"color: {_color('success', '#4caf50')}; font-weight: bold;"
        )
        self.accept()

    def _save_srt(self, result: TranscribeResult) -> None:
        content = str(getattr(result, "srt_content", "") or "")
        if not content.strip():
            QMessageBox.warning(self, "No subtitles", "The transcription produced no subtitle content.")
            return

        default_path = (
            str(Path(self.audio_path).with_suffix(".srt")) if self.audio_path else "subtitles.srt"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save subtitles",
            default_path,
            "SubRip subtitles (*.srt);;All files (*)",
        )
        if not path:
            self.status_label.setText("Subtitles were not saved.")
            return
        if not path.lower().endswith(".srt"):
            path += ".srt"

        try:
            Path(path).write_text(content + "\n", encoding="utf-8")
        except OSError as exc:
            logger.exception("Could not save SRT file")
            self.status_label.setText(f"Could not save subtitles: {exc}")
            self.status_label.setStyleSheet(f"color: {_color('error', '#d9534f')};")
            QMessageBox.critical(self, "Save error", str(exc))
            return

        self.status_label.setText(f"Subtitles saved: {path}")
        self.status_label.setStyleSheet(
            f"color: {_color('success', '#4caf50')}; font-weight: bold;"
        )

    def _on_error(self, error_message: str) -> None:
        self._restore_idle_controls()
        self.status_label.setText(f"Transcription failed: {error_message}")
        self.status_label.setStyleSheet(f"color: {_color('error', '#d9534f')};")
        QMessageBox.critical(self, "Transcription error", str(error_message))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            event.ignore()
            return
        path = urls[0].toLocalFile()
        if not path:
            event.ignore()
            return
        self._load_audio(path)
        event.acceptProposedAction()

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            self._cancel_transcription()
            event.ignore()
            return

        self._closing = True
        self._audio_load_generation += 1
        self._stop_playback()
        event.accept()


def open_transcribe_dialog(
    parent: Optional[QWidget],
    audio_path: Optional[str] = None,
) -> Optional[TranscribeResult]:
    dialog = TranscribeDialog(parent, audio_path)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.result
    return None
