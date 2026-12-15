# tabs/ebook_tab.py
"""
Ebook tab implementation – EPUB, PDF, TXT, Kindle, FB2 loading,
fragment management, synthesis, audiobook export and preview.
"""
import copy
import bisect
import os
import difflib
import re
import json
import time
import gc
import subprocess
import tempfile
import hashlib
import logging
import shutil
import traceback
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Set

import numpy as np
import soundfile as sf

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTreeWidget, QTreeWidgetItem, QPlainTextEdit, QLineEdit,
    QGroupBox, QFileDialog, QProgressBar, QHeaderView,
    QCheckBox, QSpinBox, QDoubleSpinBox, QComboBox, QSlider,
    QDialog, QDialogButtonBox, QInputDialog, QMessageBox, QFrame,
    QSizePolicy, QApplication, QMenu, QRadioButton, QScrollArea,
    QTextEdit
)
from PyQt6.QtCore import Qt, QTimer, QEventLoop
from PyQt6.QtGui import QFont, QColor, QTextCursor, QAction, QBrush

from .base_tab import BaseTab

# Importy z wydzielonych modułów
from config import (
    C, _btn, OUTPUTS_DIR,
    STATUS_WAITING, STATUS_RUNNING, STATUS_DONE, STATUS_ENHANCED, STATUS_ERROR,
    get_fragment_status_icon,
    COL_STATUS, COL_FRAGMENT, COL_SPEAKER, COL_TIMING
)
from widgets import FragmentTreeWidget, TimingIssuesDialog
from utils import (
    _get_last_dir, _set_last_dir, _fmt, _fmt_ms,
    _get_wav_duration, _open_file, _ref_audio_hash,
    _peak_normalize, _normalize_final, _enhanced_fragments_sample_rate,
    _convert_numbers_in_text, _number_words_supported,
)
from number_normalizer import (
    convert_numbers_in_text_async,
    detect_language,
    supported_languages,
    language_capabilities,
    _convert_numbers_in_text,
)
from workers import TTSWorker
from session_manager import choose_session_file
from undo_manager import snapshot_fragments, restore_snapshot_files, move_to_trash

from input_formats import get_format
from input_formats.txt_format import txt_ebook_format
from .transcribe_dialog import open_transcribe_dialog

logger = logging.getLogger(__name__)


def _clear_audio_enhancement_state(fragment: Dict):
    if fragment.get("audio_enhanced"):
        original_path = fragment.get("audio_enhancement_original_path")
        if original_path and os.path.isfile(original_path):
            fragment["output_path"] = original_path
    fragment["audio_enhanced"] = False
    for key in (
        "audio_enhancement_model",
        "audio_enhancement_error",
        "audio_enhancement_original_path",
        "audio_enhancement_previous_path",
    ):
        fragment.pop(key, None)


class EbookTab(BaseTab):
    """Ebook processing tab."""
    ctx_index = 1

    def __init__(self, main_window):
        super().__init__(main_window)
        self._ebook_fragments: List[Dict] = []
        self._ebook_frag_items: Dict[int, QTreeWidgetItem] = {}
        self._frag_by_index: Dict[int, Dict] = {}
        self._ebook_chapter_item: Optional[QTreeWidgetItem] = None
        self._epub_path: Optional[str] = None
        self._active_session_path: Optional[str] = None
        self._ebook_output_dir: str = ""
        self._is_running: bool = False
        self._completed_count: int = 0
        self._synth_start_time: float = 0.0
        self._synth_total: int = 0
        self._worker = None
        self._synthesis_source: str = "ebook"
        self._dubbing_mode: bool = False
        self._speaker_list: List[str] = []
        self._speaker_voices: Dict = {}

        self._btn_close_ebook = None
        self._btn_numbers = None
        self._btn_save_ebook_session = None
        self._epub_label = None
        self._ebook_tree = None
        self._ebook_preview_text = None
        self._preview_audiobook_btn = None
        self._ebook_filter_edit = None
        self._ebook_sel_fail_btn = None
        self._audiobook_output_edit = None
        self._audiobook_silence_spin = None
        self._audiobook_fmt_combo = None
        self._audiobook_norm_check = None
        self._audiobook_status_lbl = None
        self._audiobook_export_btn = None

        self._btn_start = None
        self._btn_stop = None
        self._synth_progress = None
        self._eta_label = None
        self._progress = None
        self._file_watcher = main_window._file_watcher

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._do_update_preview_btn_state)

        self._watch_queue: List[str] = []
        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(50)
        self._watch_timer.timeout.connect(self._flush_watch_queue)

        self._build_ui()

    def set_shared_widgets(self, btn_start, btn_stop, synth_progress, eta_label, progress):
        """Set widgets shared with MainWindow."""
        self._btn_start = btn_start
        self._btn_stop = btn_stop
        self._synth_progress = synth_progress
        self._eta_label = eta_label
        self._progress = progress
        self._ebook_tree.setUniformRowHeights(True)
        self._ebook_tree.itemChanged.connect(self._on_item_check_changed)

    def get_widget(self) -> QWidget:
        """Return the built tab widget."""
        return self._ebook_tab_widget

    def _build_ui(self):
        """Build the ebook tab UI."""
        self._ebook_tab_widget = self._make_ebook_tab()

    # ------------------------------------------------------------------
    # Ebook Tab UI
    # ------------------------------------------------------------------

    def _make_ebook_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        top = QHBoxLayout()
        self._btn_load_ebook = QPushButton("📂  Load Ebook")
        self._btn_load_ebook.clicked.connect(self._load_ebook_file)
        self._btn_close_ebook = QPushButton("✕  Close")
        self._btn_close_ebook.setEnabled(False)
        self._btn_close_ebook.clicked.connect(self._close_ebook_file)
        self._btn_numbers = QPushButton("🔢  Numbers")
        self._btn_numbers.setEnabled(False)
        self._btn_numbers.setFixedHeight(22)
        self._btn_numbers.setStyleSheet("font-size:11px;padding:2px 8px;")
        self._btn_numbers.setToolTip("Review and edit fragments containing digits, or convert numbers to words.")
        self._btn_numbers.clicked.connect(self._open_number_conversion_dialog)
        self._btn_save_ebook_session = QPushButton("💾  Save session")
        self._btn_save_ebook_session.setEnabled(False)
        self._btn_save_ebook_session.clicked.connect(self._save_ebook_session)
        self._btn_load_ebook_session = QPushButton("📁  Load session")
        self._btn_load_ebook_session.clicked.connect(self._load_session)

        top.addWidget(self._btn_load_ebook)
        top.addWidget(self._btn_close_ebook)
        top.addStretch()
        top.addWidget(self._btn_save_ebook_session)
        top.addWidget(self._btn_load_ebook_session)
        lay.addLayout(top)

        label_row = QHBoxLayout()
        label_row.setSpacing(8)
        self._epub_label = QLabel("No ebook loaded")
        self._epub_label.setStyleSheet(f"color:{C['text3']};font-size:11px;font-style:italic;")
        label_row.addWidget(self._epub_label)
        label_row.addWidget(self._btn_numbers)
        label_row.addStretch()
        lay.addLayout(label_row)

        sel_all = QPushButton("☑ Check All")
        sel_all.setFixedHeight(26)
        sel_none = QPushButton("☐ Uncheck All")
        sel_none.setFixedHeight(26)
        sel_fail = QPushButton("❌ Select Failed")
        sel_fail.setFixedHeight(26)
        sel_fail.setCheckable(True)
        sel_pending = QPushButton("▣ Pending")
        sel_pending.setFixedHeight(26)

        self._ebook_sel_fail_btn = sel_fail
        sel_pending.setToolTip("Choose whether to select fragments pending TTS or pending Audio Enhancement.")

        sel_overlong = QPushButton("⏳ Select Overlong")
        sel_overlong.setFixedHeight(26)
        sel_overlong.setToolTip(
            "Select fragments where generated audio is much longer than expected\n"
            "for the amount of text (yellow / orange / red in column Duration)"
        )
        sel_overlong.clicked.connect(self._show_ebook_timing_issues_dialog)

        for btn in [sel_all, sel_none, sel_fail, sel_pending, sel_overlong]:
            btn.setStyleSheet("font-size:11px;padding:2px 8px;")

        sel_all.clicked.connect(lambda: self._select_all_ebook_reset(True))
        sel_none.clicked.connect(lambda: self._select_all_ebook_reset(False))
        sel_fail.toggled.connect(lambda _: self._apply_ebook_status_filter())
        sel_pending.clicked.connect(self._show_ebook_pending_selection_dialog)

        select_row = QHBoxLayout()
        select_row.setSpacing(6)
        select_row.addWidget(sel_all)
        select_row.addWidget(sel_none)
        select_row.addWidget(sel_fail)
        select_row.addWidget(sel_overlong)
        select_row.addWidget(sel_pending)
        select_row.addStretch()
        lay.addLayout(select_row)

        filter_lbl = QLabel("Filter:")
        filter_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        filter_lbl.setFixedWidth(38)
        self._ebook_filter_edit = QLineEdit()
        self._ebook_filter_edit.setPlaceholderText("Filter fragments…")
        self._ebook_filter_edit.setFixedHeight(26)
        self._ebook_filter_edit.textChanged.connect(self._apply_ebook_filter)

        btn_show_all = QPushButton("👁 Show All")
        btn_show_all.setFixedHeight(26)
        btn_show_all.setStyleSheet("font-size:11px;padding:2px 8px;")
        btn_show_all.setToolTip("Show all fragments and clear the text filter.")
        btn_show_all.clicked.connect(self._show_all_fragments)

        btn_overlong_only = QPushButton("🟡🟠🔴 Overlong only")
        btn_overlong_only.setFixedHeight(26)
        btn_overlong_only.setStyleSheet("font-size:11px;padding:2px 8px;")
        btn_overlong_only.setToolTip(
            "Show only fragments with yellow, orange or red duration.\n"
            "This changes visibility only, checkboxes are not changed."
        )
        btn_overlong_only.clicked.connect(self._show_overlong_only)

        visibility_row = QHBoxLayout()
        visibility_row.setSpacing(6)
        visibility_row.addWidget(filter_lbl)
        visibility_row.addWidget(self._ebook_filter_edit, 1)
        visibility_row.addWidget(btn_show_all)
        visibility_row.addWidget(btn_overlong_only)
        lay.addLayout(visibility_row)

        self._ebook_tree = FragmentTreeWidget()
        self._ebook_tree.setColumnCount(4)
        self._ebook_tree.setHeaderLabels(["", "Text", "Speaker", "Duration"])
        self._ebook_tree.header().setStretchLastSection(False)
        self._ebook_tree.setColumnWidth(COL_STATUS, 28)
        self._ebook_tree.setColumnWidth(COL_FRAGMENT, 370)
        self._ebook_tree.setColumnWidth(COL_SPEAKER, 90)
        self._ebook_tree.setColumnWidth(COL_TIMING, 160)
        self._ebook_tree.setWordWrap(True)
        self._ebook_tree.setAlternatingRowColors(True)
        self._ebook_tree.setIndentation(0)
        self._ebook_tree.setMinimumHeight(160)
        self._ebook_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._ebook_tree.customContextMenuRequested.connect(self._show_ebook_context_menu)
        self._ebook_tree.itemSelectionChanged.connect(self._on_ebook_selection_changed)
        self._ebook_tree.itemDoubleClicked.connect(self._on_ebook_tree_item_double_clicked)
        self._ebook_tree.itemChanged.connect(lambda item, col: self._update_preview_btn_state())

        self._ebook_tree.setStyleSheet(f"""
            QTreeWidget {{
                background: #1e1e1e;
                border: 1px solid {C["border"]};
                border-radius: 4px;
                color: {C["text"]};
                alternate-background-color: #252525;
                show-decoration-selected: 1;
            }}
            QTreeWidget::item {{
                padding-top: 4px;
                padding-bottom: 4px;
                min-height: 44px;
            }}
            QTreeWidget::item:selected {{
                background: {C["accent2"]};
                color: {C["text"]};
            }}
            QTreeWidget::item:hover:!selected {{
                background: #2a2a2a;
            }}
            QTreeWidget::indicator {{
                width: 16px;
                height: 16px;
                margin-left: 4px;
                border: 2px solid {C["border2"]};
                border-radius: 3px;
                background: #1e1e1e;
            }}
            QTreeWidget::indicator:checked {{
                border: 2px solid {C["accent"]};
                background: {C["accent2"]};
            }}
            QTreeWidget::indicator:unchecked:hover {{
                border: 2px solid {C["accent"]};
            }}
            QHeaderView::section {{
                background: #252525;
                color: {C["text2"]};
                border: none;
                border-right: 1px solid {C["border"]};
                padding: 4px 8px;
                font-size: 11px;
            }}
        """)

        self._ebook_tree.header().setSectionResizeMode(COL_STATUS, QHeaderView.ResizeMode.Fixed)
        self._ebook_tree.header().setSectionResizeMode(COL_FRAGMENT, QHeaderView.ResizeMode.Interactive)
        self._ebook_tree.header().setSectionResizeMode(COL_SPEAKER, QHeaderView.ResizeMode.Interactive)
        self._ebook_tree.header().setSectionResizeMode(COL_TIMING, QHeaderView.ResizeMode.Stretch)

        lay.addWidget(self._ebook_tree, 1)

        preview_lbl = QLabel("Fragment preview:")
        preview_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        lay.addWidget(preview_lbl)

        self._ebook_preview_text = QPlainTextEdit()
        self._ebook_preview_text.setReadOnly(True)
        self._ebook_preview_text.setMinimumHeight(120)
        self._ebook_preview_text.setMaximumHeight(124)
        self._ebook_preview_text.setFont(QFont("Segoe UI", 11))
        lay.addWidget(self._ebook_preview_text)

        preview_btn_row = QHBoxLayout()
        preview_btn_row.setSpacing(6)
        self._preview_audiobook_btn = QPushButton("🔊  Preview selected fragments")
        self._preview_audiobook_btn.setEnabled(False)
        self._preview_audiobook_btn.setFixedHeight(30)
        self._preview_audiobook_btn.setStyleSheet(_btn(C["accent"]))
        self._preview_audiobook_btn.clicked.connect(self._preview_selected_fragments)
        preview_btn_row.addWidget(self._preview_audiobook_btn)
        preview_btn_row.addSpacing(8)

        range_style = f"color:{C['text2']};font-size:11px;"
        from_lbl = QLabel("From #")
        from_lbl.setStyleSheet(range_style)
        self._preview_from_spin = QSpinBox()
        self._preview_from_spin.setRange(1, 1)
        self._preview_from_spin.setFixedSize(70, 26)
        self._preview_from_spin.setKeyboardTracking(False)
        self._preview_from_spin.valueChanged.connect(lambda _: self._update_preview_btn_state())

        to_lbl = QLabel("to #")
        to_lbl.setStyleSheet(range_style)
        self._preview_to_spin = QSpinBox()
        self._preview_to_spin.setRange(1, 1)
        self._preview_to_spin.setFixedSize(70, 26)
        self._preview_to_spin.setKeyboardTracking(False)
        self._preview_to_spin.valueChanged.connect(lambda _: self._update_preview_btn_state())

        preview_btn_row.addWidget(from_lbl)
        preview_btn_row.addWidget(self._preview_from_spin)
        preview_btn_row.addWidget(to_lbl)
        preview_btn_row.addWidget(self._preview_to_spin)

        self._preview_close_btn = QPushButton("✕  Close preview")
        self._preview_close_btn.setFixedHeight(26)
        self._preview_close_btn.setStyleSheet("font-size:11px;padding:2px 8px;")
        self._preview_close_btn.setVisible(False)
        self._preview_close_btn.clicked.connect(self._close_preview_waveform)
        preview_btn_row.addSpacing(8)
        preview_btn_row.addWidget(self._preview_close_btn)

        preview_btn_row.addStretch()
        lay.addLayout(preview_btn_row)

        return w

    # ------------------------------------------------------------------
    # Ebook Loading / Closing
    # ------------------------------------------------------------------

    def _parse_txt_rows(self, path: str) -> List[Dict]:
        content = None
        for enc in ("utf-8", "utf-8-sig", "windows-1250", "iso-8859-2", "cp1252", "latin1"):
            try:
                with open(path, "r", encoding=enc) as fh:
                    content = fh.read()
                break
            except (UnicodeDecodeError, UnicodeError):
                continue
        if content is None:
            return []
        lines = [ln.strip() for ln in content.splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            return []
        marked = False
        if lines[0].upper().startswith("#TTS-TXT EBOOK"):
            marked = True
            lines = lines[1:]
        if not lines:
            return []
        first = lines[0]
        tagged = False
        if first.startswith("["):
            first_close = first.find("]")
            if first_close > 1 and " ".join(first[1:first_close].split()):
                tagged = True
        if not tagged and not marked:
            return []
        rows: List[Dict] = []
        for line in lines:
            if not tagged:
                rows.append({
                    "index": len(rows),
                    "text": " ".join(line.split()),
                    "speaker": "",
                })
                continue
            speaker = ""
            text = line
            if line.startswith("["):
                close = line.find("]")
                if close > 1:
                    candidate = " ".join(line[1:close].split())
                    if candidate:
                        speaker = candidate
                        text = line[close + 1:].strip()
            if speaker:
                rows.append({
                    "index": len(rows),
                    "text": " ".join(text.split()),
                    "speaker": speaker,
                })
            elif rows:
                rows[-1]["text"] = " ".join((rows[-1]["text"] + " " + line).split())
        result: List[Dict] = []
        for row in rows:
            if not row["text"]:
                continue
            row["index"] = len(result)
            result.append(row)
        return result


    def _load_ebook_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self.main,
            "Open ebook / Audio / Video file",
            _get_last_dir("ebook"),
            (
                "Supported files (*.epub *.pdf *.mobi *.azw *.azw3 *.fb2 *.txt "
                "*.mp3 *.wav *.mp4 *.avi *.mkv *.flac *.m4a *.ogg *.wma *.mov *.webm);;"
                "Ebook files (*.epub *.pdf *.mobi *.azw *.azw3 *.fb2 *.txt);;"
                "Audio files (*.mp3 *.wav *.flac *.m4a *.ogg *.wma);;"
                "Video files (*.mp4 *.avi *.mkv *.mov *.webm);;"
                "All files (*)"
            ),
        )

        if not path:
            return

        _set_last_dir("ebook", path)
        ext = Path(path).suffix.lower()

        if ext in {
            ".mp3", ".wav", ".mp4", ".avi", ".mkv",
            ".flac", ".m4a", ".ogg", ".wma", ".mov", ".webm",
        }:
            self._open_transcribe_for_audio(path)
            return

        try:
            rows: List[Dict] = []
            tagged_txt = False

            if ext == ".txt":
                rows = self._parse_txt_rows(path)

                if rows:
                    tagged_txt = True
                else:
                    rows = [
                        {
                            "index": seg.index,
                            "text": seg.text,
                            "speaker": seg.speaker or "",
                        }
                        for seg in txt_ebook_format.load(path)
                    ]
            else:
                rows = [
                    {
                        "index": seg.index,
                        "text": seg.text,
                        "speaker": seg.speaker or "",
                    }
                    for seg in get_format(ext).load(path)
                ]

            if not rows:
                QMessageBox.warning(
                    self.main,
                    "Empty file",
                    "No text fragments found in this file.",
                )
                return

            if tagged_txt:
                speakers = {
                    str(row.get("speaker") or "").strip()
                    for row in rows
                }
                speakers.discard("")

                if len(speakers) <= 1:
                    for row in rows:
                        row["speaker"] = ""

            self._ebook_fragments = []

            for row in rows:
                self._ebook_fragments.append({
                    "index": row["index"],
                    "text": row["text"],
                    "speaker": str(row.get("speaker") or "").strip(),
                    "status": "waiting",
                    "output_path": None,
                    "error_msg": None,
                })

        except Exception as e:
            logger.exception("Failed to load ebook: %s", path)
            QMessageBox.critical(self.main, "Load error", str(e))
            return

        self._finish_loaded_ebook(path, transcribed=False)


    def _open_transcribe_for_audio(self, audio_path: str):
        result = open_transcribe_dialog(self.main, audio_path)

        if result is None:
            return

        if not result.segments:
            QMessageBox.warning(
                self.main,
                "No segments",
                "Transcription produced no segments.",
            )
            return

        self._ebook_fragments = []

        for seg in result.segments:
            if isinstance(seg, dict):
                text = str(seg.get("text") or "").strip()
                speaker = str(seg.get("speaker") or "").strip()
            else:
                text = str(getattr(seg, "text", "") or "").strip()
                speaker = str(getattr(seg, "speaker", "") or "").strip()

            if not text:
                continue

            self._ebook_fragments.append({
                "index": len(self._ebook_fragments),
                "text": text,
                "speaker": speaker,
                "status": "waiting",
                "output_path": None,
                "error_msg": None,
            })

        if not self._ebook_fragments:
            QMessageBox.warning(
                self.main,
                "No segments",
                "Transcription produced no valid text segments.",
            )
            return

        self._finish_loaded_ebook(audio_path, transcribed=True)


    def _ask_number_conversion(self, language: str, digit_fragments: int) -> Optional[Dict[str, bool]]:
        fragments = self._fragments if self.ctx_index == 0 else self._ebook_fragments
        digit_items = [
            frag for frag in fragments
            if any(char.isdigit() for char in str(frag.get("text") or ""))
        ]

        if not digit_items:
            return None

        try:
            from audio_cleanup import LANGUAGE_NAMES
            language_name = LANGUAGE_NAMES.get(language, language)
        except Exception:
            language_name = language

        language_choices = supported_languages()
        language_codes = {code for _name, code in language_choices}
        can_convert = language in language_codes

        dlg = QDialog(self.main)
        dlg.setWindowTitle("Numbers in text")
        dlg.setStyleSheet(self.main.styleSheet())
        dlg.setMinimumWidth(560)

        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)
        lay.setContentsMargins(16, 16, 16, 12)

        title_lbl = QLabel("Write numbers as words?")
        title_lbl.setStyleSheet(f"color:{C['text']};font-size:13px;font-weight:bold;")
        lay.addWidget(title_lbl)

        if can_convert:
            detected_line = f"Detected language: {language_name}."
        else:
            detected_line = "The language could not be detected reliably. Select it below."
        description = (
            f"{len(digit_items)} fragment(s) contain digits. {detected_line}\n\n"
            "Voice models may skip or mispronounce numbers. "
            "Click Convert numbers to compare the results with the original text. "
            "Nothing is saved until you click Apply changes.\n\n"
            "Dates, years, times, currencies, percentages and measurements "
            "are written out with language-specific rules. Versions, IP addresses "
            "and codes with leading zeros are kept unchanged.\n\n"
            "The additional phonetic option reads codes containing digits "
            "letter by letter and number by number. "
            "For example, 3D becomes three D and MI6 becomes M I six. "
            "Abbreviations without digits, such as FBI and CIA, remain unchanged."
        )

        info_lbl = QLabel(description)
        info_lbl.setWordWrap(True)
        info_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        info_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        lay.addWidget(info_lbl)

        language_row = QHBoxLayout()
        language_label = QLabel("Language:")
        language_label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        language_combo = QComboBox()
        if not can_convert:
            language_combo.addItem("Select language…", None)
        for choice_name, choice_code in language_choices:
            language_combo.addItem(f"{choice_name} ({choice_code})", choice_code)
        language_index = language_combo.findData(language)
        if language_index >= 0:
            language_combo.setCurrentIndex(language_index)
        language_row.addWidget(language_label)
        language_row.addWidget(language_combo, 1)
        lay.addLayout(language_row)

        capability_label = QLabel("")
        capability_label.setWordWrap(True)
        capability_label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        lay.addWidget(capability_label)

        expand_btn = QPushButton(f"▶ Show fragments ({len(digit_items)})")
        expand_btn.setCheckable(True)
        lay.addWidget(expand_btn)

        summary_row = QHBoxLayout()
        summary_label = QLabel("")
        summary_label.setWordWrap(True)
        summary_label.setStyleSheet(f"color:{C['text']};font-size:11px;")
        chk_changed_only = QCheckBox("Show changed fragments only")
        chk_changed_only.setStyleSheet(f"color:{C['text']};font-size:11px;")
        chk_changed_only.setVisible(False)
        summary_row.addWidget(summary_label, 1)
        summary_row.addWidget(chk_changed_only)
        lay.addLayout(summary_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumHeight(160)
        scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        scroll.setVisible(False)

        list_widget = QWidget()
        list_layout = QVBoxLayout(list_widget)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.setSpacing(14)
        rows = []
        state = {"converted": False}

        diff_color = QColor(C["warning"])
        cjk = "\u3040-\u30ff\u3400-\u9fff"
        token_pattern = re.compile(rf"[{cjk}]|\d+|[^\W\d{cjk}]+|\s+|[^\w\s]")

        def _utf16_length(value: str) -> int:
            return len(value.encode("utf-16-le", "surrogatepass")) // 2

        def _highlight(editor, tokens, ranges):
            offsets = [0]
            for token in tokens:
                offsets.append(offsets[-1] + _utf16_length(token))
            selections = []
            for start, end in ranges:
                if start == end:
                    continue
                selection = QTextEdit.ExtraSelection()
                cursor = QTextCursor(editor.document())
                cursor.setPosition(offsets[start])
                cursor.setPosition(offsets[end], QTextCursor.MoveMode.KeepAnchor)
                selection.cursor = cursor
                selection.format.setForeground(diff_color)
                selection.format.setFontWeight(600)
                selections.append(selection)
            editor.setExtraSelections(selections)

        def _refresh_row(row):
            if not state["converted"]:
                return
            source = row["source"].toPlainText()
            result = row["result"].toPlainText()
            source_tokens = token_pattern.findall(source)
            result_tokens = token_pattern.findall(result)
            matcher = difflib.SequenceMatcher(None, source_tokens, result_tokens, autojunk=False)
            opcodes = [code for code in matcher.get_opcodes() if code[0] != "equal"]
            _highlight(row["source"], source_tokens, [(c[1], c[2]) for c in opcodes])
            _highlight(row["result"], result_tokens, [(c[3], c[4]) for c in opcodes])

            edited = result != row["auto"]
            if edited:
                status = "Edited by you"
            elif result != source:
                status = "Converted"
            else:
                status = "No changes"
            row["status"].setText(status)
            row["use_original"].setEnabled(result != source)
            row["restore_auto"].setEnabled(edited)

        for frag in digit_items:
            try:
                number = int(frag.get("index")) + 1
            except (TypeError, ValueError):
                number = "?"

            row_widget = QFrame()
            row_widget.setObjectName("numberFragmentCard")
            row_widget.setStyleSheet(
                f"QFrame#numberFragmentCard{{border:1px solid {C['border2']};border-radius:6px;}}"
            )
            row_layout = QVBoxLayout(row_widget)
            row_layout.setContentsMargins(10, 8, 10, 10)
            row_layout.setSpacing(6)

            header_layout = QHBoxLayout()
            item_label = QLabel(f"Fragment #{number}")
            item_label.setStyleSheet(
                f"color:{C['text2']};font-size:11px;font-weight:600;"
            )
            status_label = QLabel("")
            status_label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
            use_original_btn = QPushButton("Use original")
            use_original_btn.setToolTip("Replace the result with the original text of this fragment.")
            restore_auto_btn = QPushButton("Restore auto")
            restore_auto_btn.setToolTip("Replace your edits with the automatic conversion.")
            header_layout.addWidget(item_label)
            header_layout.addWidget(status_label)
            header_layout.addStretch()
            for button in (use_original_btn, restore_auto_btn):
                button.setAutoDefault(False)
                button.setVisible(False)
                header_layout.addWidget(button)
            row_layout.addLayout(header_layout)

            columns_layout = QHBoxLayout()
            columns_layout.setSpacing(8)

            source_column = QVBoxLayout()
            source_title = QLabel("Original")
            source_title.setStyleSheet(f"color:{C['text2']};font-size:11px;")
            source_title.setVisible(False)
            source_editor = QPlainTextEdit()
            source_editor.setFont(QFont("Segoe UI", 11))
            source_editor.setPlainText(str(frag.get("text") or ""))
            source_editor.setFixedHeight(64)
            source_column.addWidget(source_title)
            source_column.addWidget(source_editor)

            result_widget = QWidget()
            result_column = QVBoxLayout(result_widget)
            result_column.setContentsMargins(0, 0, 0, 0)
            result_title = QLabel("Result (editable)")
            result_title.setStyleSheet(f"color:{C['text']};font-size:11px;")
            result_editor = QPlainTextEdit()
            result_editor.setFont(QFont("Segoe UI", 11))
            result_editor.setFixedHeight(96)
            result_column.addWidget(result_title)
            result_column.addWidget(result_editor)
            result_widget.setVisible(False)

            columns_layout.addLayout(source_column, 1)
            columns_layout.addWidget(result_widget, 1)
            row_layout.addLayout(columns_layout)
            list_layout.addWidget(row_widget)

            row = {
                "frag": frag,
                "widget": row_widget,
                "source": source_editor,
                "source_title": source_title,
                "result": result_editor,
                "result_widget": result_widget,
                "status": status_label,
                "use_original": use_original_btn,
                "restore_auto": restore_auto_btn,
                "auto": None,
            }
            rows.append(row)

            result_editor.textChanged.connect(lambda r=row: _refresh_row(r))
            use_original_btn.clicked.connect(
                lambda _checked=False, r=row: r["result"].setPlainText(r["source"].toPlainText())
            )
            restore_auto_btn.clicked.connect(
                lambda _checked=False, r=row: r["result"].setPlainText(r["auto"])
            )

        list_layout.addStretch()
        scroll.setWidget(list_widget)
        lay.addWidget(scroll, 1)

        def _toggle_fragments(expanded: bool):
            scroll.setVisible(expanded)
            label = "▼ Hide" if expanded else "▶ Show"
            expand_btn.setText(f"{label} fragments ({len(digit_items)})")
            if expanded:
                screen = dlg.screen()
                available = screen.availableGeometry().height() if screen is not None else 900
                target = min(dlg.height() + 300, available - 80)
                dlg.resize(dlg.width(), max(dlg.height(), target))
            else:
                dlg.resize(dlg.width(), dlg.sizeHint().height())

        expand_btn.toggled.connect(_toggle_fragments)

        chk_numbers = QCheckBox("Whole numbers  (for example 25 or 1 250)")
        chk_decimals = QCheckBox("Decimal numbers  (for example 3.5 or 3,5)")
        chk_dates = QCheckBox("Dates  (for example 25.12.2023)")
        chk_years = QCheckBox("Years and grammatical case  (for example w 1998 roku)")
        chk_times = QCheckBox("Times  (for example 14:30)")
        chk_currencies = QCheckBox("Currencies  (for example 25 zł or $25)")
        chk_percentages = QCheckBox("Percentages  (for example 25%)")
        chk_measurements = QCheckBox("Measurements  (for example 5 km or 2 kg)")
        chk_codes = QCheckBox(
            "Read alphanumeric codes phonetically  (for example 3D, MI6, E7, ISBN)"
        )

        chk_codes.setToolTip(
            "Reads letters separately and converts code digits into spoken numbers. "
            "Abbreviations without digits are not changed."
        )

        option_columns = (QVBoxLayout(), QVBoxLayout())
        option_checks = (
            chk_numbers, chk_decimals, chk_dates, chk_years,
            chk_times, chk_currencies, chk_percentages, chk_measurements,
        )
        option_keys = (
            "numbers", "decimals", "dates", "years",
            "times", "currencies", "percentages", "measurements",
        )
        for index, checkbox in enumerate(option_checks):
            checkbox.setChecked(True)
            checkbox.setEnabled(can_convert)
            checkbox.setStyleSheet(f"color:{C['text']};font-size:12px;")
            option_columns[index % 2].addWidget(checkbox)

        chk_codes.setChecked(False)
        chk_codes.setEnabled(can_convert)
        chk_codes.setStyleSheet(f"color:{C['text']};font-size:12px;")

        options_layout = QHBoxLayout()
        options_layout.addLayout(option_columns[0])
        options_layout.addLayout(option_columns[1])
        lay.addLayout(options_layout)
        lay.addWidget(chk_codes)

        buttons_row = QHBoxLayout()
        apply_btn = QPushButton("Apply changes")
        convert_btn = QPushButton("Convert numbers (auto)")
        keep_btn = QPushButton("Keep digits")

        apply_btn.setToolTip("Save the text shown in the editable fields and close.")
        convert_btn.setToolTip("Show the converted text next to the original. Nothing is saved yet.")
        keep_btn.setToolTip("Close without changing any text.")

        buttons_row.addWidget(apply_btn)
        buttons_row.addStretch()
        buttons_row.addWidget(convert_btn)
        buttons_row.addWidget(keep_btn)
        lay.addLayout(buttons_row)

        all_checks = option_checks + (chk_codes,)

        def _update_convert_enabled():
            convert_btn.setEnabled(
                language_combo.currentData() is not None
                and any(chk.isChecked() for chk in all_checks)
            )

        for chk in all_checks:
            chk.toggled.connect(_update_convert_enabled)

        def _current_options():
            options = {key: checkbox.isChecked() for key, checkbox in zip(option_keys, option_checks)}
            options["alphanumeric_codes"] = chk_codes.isChecked()
            options["language"] = language_combo.currentData()
            return options

        def _apply_row_filter():
            changed_only = chk_changed_only.isChecked()
            for row in rows:
                differs = row["source"].toPlainText() != row["result"].toPlainText()
                row["widget"].setVisible(not changed_only or differs)

        chk_changed_only.toggled.connect(_apply_row_filter)

        def _show_comparison():
            info_lbl.setVisible(False)
            chk_changed_only.setVisible(True)
            convert_btn.setText("Convert again")
            for row in rows:
                row["source"].setReadOnly(True)
                row["source"].setFixedHeight(96)
                row["source_title"].setVisible(True)
                row["result_widget"].setVisible(True)
                row["use_original"].setVisible(True)
                row["restore_auto"].setVisible(True)
            expand_btn.setChecked(True)
            screen = dlg.screen()
            if screen is not None:
                area = screen.availableGeometry()
                width = max(dlg.width(), min(1100, area.width() - 80))
                height = max(dlg.height(), min(820, area.height() - 80))
                dlg.resize(width, height)
                dlg.move(
                    area.x() + max(0, (area.width() - width) // 2),
                    area.y() + max(0, (area.height() - height) // 2 - 20),
                )

        def _convert():
            code = language_combo.currentData()
            if code is None:
                return
            options = _current_options()
            first_time = not state["converted"]
            state["converted"] = True
            changed = 0
            kept = 0
            failed = 0
            for row in rows:
                source = row["source"].toPlainText()
                try:
                    converted = _convert_numbers_in_text(source, code, options)
                except Exception:
                    converted = source
                    failed += 1
                edited = row["auto"] is not None and row["result"].toPlainText() != row["auto"]
                row["auto"] = converted
                if edited:
                    kept += 1
                else:
                    row["result"].setPlainText(converted)
                _refresh_row(row)
                if row["result"].toPlainText() != source:
                    changed += 1
            summary = f"{changed} of {len(rows)} fragment(s) differ from the original."
            if kept:
                summary += f" Your manual edits were kept in {kept} fragment(s)."
            if failed:
                summary += f" {failed} fragment(s) could not be converted."
            summary_label.setText(summary)
            if first_time:
                _show_comparison()
            _apply_row_filter()

        def _mark_outdated():
            if state["converted"]:
                summary_label.setText("Settings changed. Click Convert again to update the results.")

        def _apply():
            final_key = "result" if state["converted"] else "source"
            edited_values = []
            for row in rows:
                text = row[final_key].toPlainText().strip()
                if not text:
                    QMessageBox.warning(
                        dlg,
                        "Numbers in text",
                        "Fragment text cannot be empty. Please correct it before applying.",
                    )
                    chk_changed_only.setChecked(False)
                    expand_btn.setChecked(True)
                    row[final_key].setFocus()
                    scroll.ensureWidgetVisible(row[final_key])
                    return
                edited_values.append((row["frag"], text))

            for frag, text in edited_values:
                if text != str(frag.get("text") or "").replace("\r\n", "\n").strip():
                    frag["text"] = text

            dlg.accept()

        apply_btn.clicked.connect(_apply)
        convert_btn.clicked.connect(_convert)
        keep_btn.clicked.connect(dlg.reject)

        def _sync_language_state():
            code = language_combo.currentData()
            ready = code is not None
            supported = language_capabilities(code) if ready else frozenset()
            labels = {
                "numbers": "whole numbers", "decimals": "decimals", "dates": "dates",
                "years": "years", "times": "times", "currencies": "currencies",
                "percentages": "percentages", "measurements": "measurements",
            }
            for key, checkbox in zip(option_keys, option_checks):
                available = key in supported
                checkbox.setEnabled(available)
                checkbox.setChecked(available)
                checkbox.setToolTip("" if available else "Not available for this language.")
            chk_codes.setEnabled(ready)
            if ready:
                capability_label.setText(
                    "Available for this language: "
                    + ", ".join(labels[key] for key in option_keys if key in supported)
                    + ". Quality varies between languages, so check the results."
                )
            else:
                capability_label.setText("")
            _update_convert_enabled()

        language_combo.currentIndexChanged.connect(_sync_language_state)
        _sync_language_state()

        language_combo.currentIndexChanged.connect(_mark_outdated)
        for chk in all_checks:
            chk.toggled.connect(_mark_outdated)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None

        options = {key: False for key in option_keys}
        options["alphanumeric_codes"] = False
        return options

    def _open_number_conversion_dialog(self):
        if self._is_running:
            QMessageBox.warning(
                self.main,
                "Busy",
                "Cannot edit fragment text during active synthesis.",
            )
            return

        fragments = self._fragments if self.ctx_index == 0 else self._ebook_fragments
        raw_texts = [
            str(frag.get("text") or "")
            for frag in fragments
            if str(frag.get("text") or "").strip()
        ]
        digit_count = sum(
            1 for frag in fragments
            if any(char.isdigit() for char in str(frag.get("text") or ""))
        )
        if not digit_count:
            QMessageBox.information(
                self.main,
                "Numbers in text",
                "No fragments containing digits were found.",
            )
            return

        before_texts = {
            frag.get("index"): str(frag.get("text") or "")
            for frag in fragments
        }
        before = self._undo_begin()

        settings = self.main._get_generation_settings() if hasattr(self.main, "_get_generation_settings") else None
        language = detect_language(" ".join(raw_texts), settings=settings) if raw_texts else "unknown"

        accepted = self._ask_number_conversion(language, digit_count)
        if accepted is None:
            return

        prepared = {}
        changed = []

        for frag in fragments:
            index = frag.get("index")
            new_text = str(frag.get("text") or "")
            prepared[index] = new_text

            if new_text != before_texts.get(index, ""):
                frag["status"] = "waiting"
                frag["error_msg"] = None
                changed.append(index)

        if not changed:
            self.main._set_status("No fragment text was changed.")
            return

        if self.ctx_index == 0:
            for index in changed:
                self._update_tree_item(index)
            selected_items = self._tree.selectedItems()
            preview = self._preview_text
            filter_edit = self._filter_edit
            apply_filter = self._apply_filter
        else:
            for index in changed:
                self._update_ebook_tree_item(index)
            selected_items = self._ebook_tree.selectedItems()
            preview = self._ebook_preview_text
            filter_edit = self._ebook_filter_edit
            apply_filter = self._apply_ebook_filter

        if selected_items:
            selected_index = selected_items[0].data(
                COL_STATUS, Qt.ItemDataRole.UserRole
            )
            if selected_index in changed and preview is not None:
                preview.setPlainText(prepared[selected_index])

        if filter_edit is not None:
            apply_filter(filter_edit.text())

        self._undo_commit(
            f"number/text edits in {len(changed)} fragments",
            before,
        )

        self.main._set_status(
            f"Number/text changes applied: {len(changed)} fragment(s) updated.",
            C["success"],
        )

    def _finish_loaded_ebook(self, path: str, transcribed: bool = False):
        self._active_session_path = None
        self.main.undo_manager.clear()

        raw_texts = [
            str(frag.get("text") or "")
            for frag in self._ebook_fragments
        ]
        raw_texts = [text for text in raw_texts if text.strip()]

        original_texts = {
            frag.get("index"): str(frag.get("text") or "")
            for frag in self._ebook_fragments
        }

        settings = self.main._get_generation_settings() if hasattr(self.main, "_get_generation_settings") else None
        detected_lang = (
            detect_language(" ".join(raw_texts), settings=settings)
            if raw_texts else "unknown"
        )

        number_changes_count = 0
        digit_count = sum(
            1 for text in raw_texts
            if any(char.isdigit() for char in text)
        )

        if (
            digit_count
            and detected_lang != "unknown"
            and _number_words_supported(detected_lang)
        ):
            accepted = self._ask_number_conversion(detected_lang, digit_count)

            if accepted is not None:
                number_changes_count = sum(
                    1
                    for frag in self._ebook_fragments
                    if str(frag.get("text") or "")
                    != original_texts.get(frag.get("index"), "")
                )

        self._epub_path = path
        self._project_name = self._free_project_name(path)
        self._ebook_output_dir = str(self._session_dirs(path)[1])

        if self._audiobook_output_edit is not None:
            self._audiobook_output_edit.setText(self._ebook_output_dir)

        fname = Path(path).name

        if transcribed:
            self._epub_label.setText(
                f"🎬  {fname}  •  "
                f"{len(self._ebook_fragments)} fragments (transcribed)"
            )
            color = C["success"]
        else:
            self._epub_label.setText(
                f"📚  {fname}  •  "
                f"{len(self._ebook_fragments)} fragments"
            )
            color = C["accent"]

        self._epub_label.setStyleSheet(
            f"color:{color};font-size:11px;font-weight:600;"
        )

        self._btn_close_ebook.setEnabled(True)
        self._btn_numbers.setEnabled(True)
        self._btn_save_ebook_session.setEnabled(True)

        self.main._tabs.setCurrentIndex(1)

        self._populate_ebook_tree()
        self._sync_ebook_speaker_ui()
        self.main._update_action_buttons()

        numbers_note = (
            f" | number/text changes applied in {number_changes_count} fragment(s)"
            if number_changes_count else ""
        )

        if transcribed:
            self.main._set_status(
                f"Transcribed: {fname} — "
                f"{len(self._ebook_fragments)} fragments{numbers_note}"
            )
        else:
            self.main._set_status(
                f"Loaded: {fname} — "
                f"{len(self._ebook_fragments)} fragments"
                f" | language: {detected_lang}"
                f" | project: {self._project_name}"
                f"{numbers_note}"
            )

        logger.info(
            "Loaded ebook: %s -> %s fragments, language=%s, project=%s, transcribed=%s, number/text changes=%s",
            path,
            len(self._ebook_fragments),
            detected_lang,
            self._project_name,
            transcribed,
            number_changes_count,
        )

    def _close_ebook_file(self):
        if self._is_running:
            QMessageBox.warning(self.main, "Busy", "Cannot close file during active synthesis.")
            return
        reply = QMessageBox.question(
            self.main, "Close ebook",
            "Close current ebook file?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._active_session_path = None
        self.main.undo_manager.clear()
        self._ebook_fragments.clear()
        self._ebook_frag_items.clear()
        self._frag_by_index.clear()
        self._watch_queue.clear()
        self._ebook_chapter_item = None
        self._epub_path = None
        self._ebook_tree.clear()
        self._ebook_preview_text.clear()
        self._epub_label.setText("No ebook loaded")
        self._epub_label.setStyleSheet(
            f"color:{C['text3']};font-size:11px;font-style:italic;"
        )
        self._btn_close_ebook.setEnabled(False)
        self._btn_numbers.setEnabled(False)
        self._btn_save_ebook_session.setEnabled(False)
        self.main._update_action_buttons()
        self.main._set_status("Ebook file closed.")

    # ------------------------------------------------------------------
    # Tree Population
    # ------------------------------------------------------------------

    def _populate_ebook_tree(self):
        self._ebook_tree.clear()
        self._ebook_frag_items.clear()
        self._frag_by_index = {f['index']: f for f in self._ebook_fragments}
        self._ebook_speech_rate(rebuild=True)
        if not self._ebook_fragments:
            return

        epub_name = Path(self._epub_path).name if self._epub_path else "EPUB"

        ch_item = QTreeWidgetItem()
        ch_item.setText(COL_FRAGMENT, f"📚 {epub_name}")
        ch_item.setFont(COL_FRAGMENT, QFont("Segoe UI", 12, QFont.Weight.Bold))
        ch_item.setForeground(COL_FRAGMENT, QColor(C["accent"]))
        self._ebook_chapter_item = ch_item

        self._ebook_tree.setUpdatesEnabled(False)
        try:
            children = []
            for frag in self._ebook_fragments:
                item = self._create_ebook_tree_item(frag, parent=None)
                children.append(item)

            ch_item.addChildren(children)
            self._ebook_tree.addTopLevelItem(ch_item)
            ch_item.setExpanded(True)
        finally:
            self._ebook_tree.setUpdatesEnabled(True)

        if self._ebook_filter_edit is not None:
            self._apply_ebook_filter(self._ebook_filter_edit.text())
        self._update_preview_btn_state()

    def _frag_for_index(self, idx: int) -> Optional[Dict]:
        frag = self._frag_by_index.get(idx)
        if frag is not None and frag.get('index') == idx:
            return frag
        return next((f for f in self._ebook_fragments if f.get('index') == idx), None)

    def _ebook_speech_rate(self, rebuild: bool = False) -> Optional[float]:
        if rebuild:
            self._ebook_rate_cache = None
            self._ebook_rate_fixed = False
        cached = getattr(self, '_ebook_rate_cache', None)
        if cached is not None or getattr(self, '_ebook_rate_fixed', False):
            return cached

        rates: List[float] = []
        has_done = False
        for f in self._ebook_fragments:
            if f.get('status') != 'done':
                continue
            has_done = True
            path = f.get('output_path')
            if not path:
                continue
            parts = [
                (f.get('prefix') or '').strip(),
                (f.get('text') or '').strip(),
                (f.get('suffix') or '').strip(),
            ]
            chars = len(" ".join(p for p in parts if p))
            dur = _get_wav_duration(path)
            if chars <= 0 or not dur or dur <= 0:
                continue
            rates.append(chars / dur)

        needed = min(5, len(self._ebook_fragments))
        rate: Optional[float] = None
        if needed > 0 and len(rates) >= needed:
            rate = min(40.0, max(5.0, float(np.median(rates))))

        if rate is not None or has_done:
            self._ebook_rate_cache = rate
            self._ebook_rate_fixed = True
        return rate

    def _ebook_overflow_info(self, frag: Dict, dur: Optional[float]) -> Optional[Tuple[str, str]]:
        if dur is None or dur <= 0:
            return None
        rate = self._ebook_speech_rate()
        if rate is None:
            return None
        parts = [
            (frag.get('prefix') or '').strip(),
            (frag.get('text') or '').strip(),
            (frag.get('suffix') or '').strip(),
        ]
        chars = len(" ".join(p for p in parts if p))
        if chars <= 0:
            return None
        expected = max(chars / rate, 1.0)
        ratio = dur / expected
        if ratio <= 1.5:
            return None
        if ratio < 2.0:
            color = "#dddd00"
        elif ratio < 4.0:
            color = "#ff8800"
        else:
            color = "#ff4444"
        tip = (
            f"Audio {dur:.1f}s vs expected ~{expected:.1f}s "
            f"for {chars} characters ({ratio:.1f}x)"
        )
        return color, tip

    def _create_ebook_tree_item(self, frag: Dict, parent=None) -> QTreeWidgetItem:
        status = frag.get('status', 'waiting')
        icon = {
            'waiting': STATUS_WAITING,
            'running': STATUS_RUNNING,
            'done': STATUS_ENHANCED if frag.get('audio_enhanced') else STATUS_DONE,
            'error': STATUS_ERROR,
        }.get(status, STATUS_WAITING)

        num = frag['index'] + 1

        item = QTreeWidgetItem(parent) if parent is not None else QTreeWidgetItem()

        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(COL_STATUS, Qt.CheckState.Checked)
        item.setText(COL_STATUS, "")
        base_text = frag.get('text', '')[:75]
        prefix = (frag.get('prefix') or '').strip()
        suffix = (frag.get('suffix') or '').strip()
        display = " ".join(x for x in (prefix, base_text, suffix) if x)
        status_icon = get_fragment_status_icon(
            "enhanced" if status == 'done' and frag.get('audio_enhanced')
            else "done" if status == 'done'
            else "empty"
        )
        item.setIcon(COL_FRAGMENT, status_icon)
        status_prefix = "" if status == 'done' else icon
        item.setText(COL_FRAGMENT, f"{status_prefix}  #{num}  {display}")
        item.setText(COL_SPEAKER, frag.get('speaker') or "")
        if frag.get('audio_enhancement_error'):
            item.setToolTip(COL_FRAGMENT, f"Audio enhancement failed: {frag.get('audio_enhancement_error')}")
        elif frag.get('audio_enhanced'):
            item.setToolTip(COL_FRAGMENT, f"Audio enhanced with {frag.get('audio_enhancement_model') or 'selected model'}")
        elif status == 'done':
            item.setToolTip(COL_FRAGMENT, "TTS audio generated successfully")

        if status == 'error':
            item.setForeground(COL_FRAGMENT, QColor(C["error"]))

        if status == 'done':
            dur = _get_wav_duration(frag.get('output_path', ''))
            if dur is not None:
                dur_ms = int(dur * 1000)
                target_ms = frag.get('target_duration_ms')
                pre_ms = int(frag.get('pre_silence_ms') or 0)
                timing_txt = _fmt_ms(dur_ms)
                has_extra = bool(target_ms and target_ms > dur_ms)
                if has_extra:
                    extra_ms = target_ms - dur_ms
                    timing_txt += f" +{extra_ms} ms"
                if pre_ms > 0:
                    timing_txt = f"+{pre_ms} ms, " + timing_txt
                overflow = self._ebook_overflow_info(frag, dur)
                if overflow is not None:
                    item.setForeground(COL_TIMING, QColor(overflow[0]))
                    item.setToolTip(COL_TIMING, overflow[1])
                elif has_extra or pre_ms > 0:
                    item.setForeground(COL_TIMING, QColor(C["accent"]))
                else:
                    item.setForeground(COL_TIMING, QColor("#55bb55"))
                item.setText(COL_TIMING, timing_txt)
            else:
                item.setText(COL_TIMING, "—")
                item.setForeground(COL_TIMING, QColor(C["text3"]))
        else:
            item.setText(COL_TIMING, "—")
            item.setForeground(COL_TIMING, QColor(C["text3"]))

        item.setData(COL_STATUS, Qt.ItemDataRole.UserRole, frag['index'])
        self._ebook_frag_items[frag['index']] = item
        return item

    def _update_ebook_tree_item(self, idx: int):
        item = self._ebook_frag_items.get(idx)
        if not item:
            return
        frag = self._frag_for_index(idx)
        if not frag:
            return
        status = frag.get('status', 'waiting')
        icon = {
            'waiting': STATUS_WAITING,
            'running': STATUS_RUNNING,
            'done': STATUS_ENHANCED if frag.get('audio_enhanced') else STATUS_DONE,
            'error': STATUS_ERROR,
        }.get(status, STATUS_WAITING)

        num = frag['index'] + 1
        base_text = frag.get('text', '')[:75]
        prefix = (frag.get('prefix') or '').strip()
        suffix = (frag.get('suffix') or '').strip()
        display = " ".join(x for x in (prefix, base_text, suffix) if x)
        status_icon = get_fragment_status_icon(
            "enhanced" if status == 'done' and frag.get('audio_enhanced')
            else "done" if status == 'done'
            else "empty"
        )
        item.setIcon(COL_FRAGMENT, status_icon)
        status_prefix = "" if status == 'done' else icon
        item.setText(COL_FRAGMENT, f"{status_prefix}  #{num}  {display}")
        item.setText(COL_SPEAKER, frag.get('speaker') or "")
        if frag.get('audio_enhancement_error'):
            item.setToolTip(COL_FRAGMENT, f"Audio enhancement failed: {frag.get('audio_enhancement_error')}")
        elif frag.get('audio_enhanced'):
            item.setToolTip(COL_FRAGMENT, f"Audio enhanced with {frag.get('audio_enhancement_model') or 'selected model'}")
        elif status == 'done':
            item.setToolTip(COL_FRAGMENT, "TTS audio generated successfully")
        else:
            item.setToolTip(COL_FRAGMENT, "")

        if status == 'error':
            item.setForeground(COL_FRAGMENT, QColor(C["error"]))
        else:
            item.setForeground(COL_FRAGMENT, QColor(C["text"]))

        item.setToolTip(COL_TIMING, "")

        if status == 'done':
            dur = _get_wav_duration(frag.get('output_path', ''))
            if dur is not None:
                dur_ms = int(dur * 1000)
                target_ms = frag.get('target_duration_ms')
                pre_ms = int(frag.get('pre_silence_ms') or 0)
                timing_txt = _fmt_ms(dur_ms)
                has_extra = bool(target_ms and target_ms > dur_ms)
                if has_extra:
                    extra_ms = target_ms - dur_ms
                    timing_txt += f"  +{extra_ms} ms"
                if pre_ms > 0:
                    timing_txt = f"+{pre_ms} ms, " + timing_txt
                overflow = self._ebook_overflow_info(frag, dur)
                if overflow is not None:
                    item.setForeground(COL_TIMING, QColor(overflow[0]))
                    item.setToolTip(COL_TIMING, overflow[1])
                elif has_extra or pre_ms > 0:
                    item.setForeground(COL_TIMING, QColor(C["accent"]))
                else:
                    item.setForeground(COL_TIMING, QColor("#55bb55"))
                item.setText(COL_TIMING, timing_txt)
            else:
                item.setText(COL_TIMING, "—")
                item.setForeground(COL_TIMING, QColor(C["text3"]))
        else:
            item.setText(COL_TIMING, "—")
            item.setForeground(COL_TIMING, QColor(C["text3"]))

    # ------------------------------------------------------------------
    # Fragment Selection / Filtering
    # ------------------------------------------------------------------

    def _on_item_check_changed(self, item, column):
        if column != COL_STATUS:
            return
        idx = item.data(COL_STATUS, Qt.ItemDataRole.UserRole)
        if idx is None:
            return
        if 0 <= idx < len(self._ebook_fragments) and self._ebook_fragments[idx].get('index') == idx:
            frag = self._ebook_fragments[idx]
        else:
            frag = next((f for f in self._ebook_fragments if f['index'] == idx), None)
        if frag is not None:
            frag['_checked'] = item.checkState(COL_STATUS) == Qt.CheckState.Checked

    def _sync_checks_from_tree(self):
        if not self._ebook_chapter_item:
            return
        frag_map = {f['index']: f for f in self._ebook_fragments}
        for i in range(self._ebook_chapter_item.childCount()):
            child = self._ebook_chapter_item.child(i)
            idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
            frag = frag_map.get(idx)
            if frag is not None:
                frag['_checked'] = child.checkState(COL_STATUS) == Qt.CheckState.Checked

    def _apply_ebook_filter(self, text: str):
        if not self._ebook_chapter_item:
            return
        txt = " ".join(text.lower().split())
        frag_map = {f['index']: f for f in self._ebook_fragments}
        self._ebook_tree.setUpdatesEnabled(False)
        try:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                if not txt:
                    child.setHidden(False)
                    continue
                idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                frag = frag_map.get(idx)
                if frag is None:
                    child.setHidden(True)
                    continue
                haystack = " ".join(
                    p for p in (
                        (frag.get('prefix') or '').strip(),
                        (frag.get('text') or '').strip(),
                        (frag.get('suffix') or '').strip(),
                        (frag.get('speaker') or '').strip(),
                    ) if p
                ).lower()
                haystack = " ".join(haystack.split())
                child.setHidden(txt not in haystack)
        finally:
            self._ebook_tree.setUpdatesEnabled(True)
        self._update_preview_btn_state()

    def _show_all_fragments(self):
        if self._ebook_filter_edit is not None:
            self._ebook_filter_edit.setText("")
        if not self._ebook_chapter_item:
            return
        self._ebook_tree.setUpdatesEnabled(False)
        try:
            for i in range(self._ebook_chapter_item.childCount()):
                self._ebook_chapter_item.child(i).setHidden(False)
        finally:
            self._ebook_tree.setUpdatesEnabled(True)
        self._update_preview_btn_state()

    def _show_overlong_only(self):
        if not self._ebook_chapter_item:
            return
        overlong_colors = {"#dddd00", "#ff8800", "#ff4444"}
        self._ebook_tree.setUpdatesEnabled(False)
        try:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                color_name = child.foreground(COL_TIMING).color().name().lower()
                child.setHidden(color_name not in overlong_colors)
        finally:
            self._ebook_tree.setUpdatesEnabled(True)
        self._update_preview_btn_state()

    def _select_all_ebook(self, state: bool):
        if not self._ebook_chapter_item:
            return
        self._ebook_tree.setUpdatesEnabled(False)
        self._ebook_tree.blockSignals(True)
        try:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                checked = state and not child.isHidden()
                child.setCheckState(
                    COL_STATUS,
                    Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked,
                )
        finally:
            self._ebook_tree.blockSignals(False)
            self._ebook_tree.setUpdatesEnabled(True)
        self._sync_checks_from_tree()
        self._update_preview_btn_state()

    def _select_failed_ebook(self):
        if not self._ebook_chapter_item:
            return
        frag_map = {f['index']: f for f in self._ebook_fragments}
        self._ebook_tree.setUpdatesEnabled(False)
        self._ebook_tree.blockSignals(True)
        try:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                frag = frag_map.get(idx)
                cs = Qt.CheckState.Checked if (frag and frag.get('status') == 'error') else Qt.CheckState.Unchecked
                child.setCheckState(COL_STATUS, cs)
        finally:
            self._ebook_tree.blockSignals(False)
            self._ebook_tree.setUpdatesEnabled(True)
        self._update_preview_btn_state()

    def _select_all_ebook_reset(self, state: bool):
        self._ebook_sel_fail_btn.blockSignals(True)
        self._ebook_sel_fail_btn.setChecked(False)
        self._ebook_sel_fail_btn.blockSignals(False)
        self._select_all_ebook(state)

    def _select_ebook_fragment_predicate(self, predicate):
        if not self._ebook_chapter_item:
            return 0
        self._ebook_sel_fail_btn.blockSignals(True)
        self._ebook_sel_fail_btn.setChecked(False)
        self._ebook_sel_fail_btn.blockSignals(False)
        frag_map = {f['index']: f for f in self._ebook_fragments}
        selected = 0
        self._ebook_tree.setUpdatesEnabled(False)
        self._ebook_tree.blockSignals(True)
        try:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                frag = frag_map.get(idx)
                match = bool(frag is not None and not child.isHidden() and predicate(frag))
                child.setCheckState(
                    COL_STATUS,
                    Qt.CheckState.Checked if match else Qt.CheckState.Unchecked,
                )
                selected += int(match)
        finally:
            self._ebook_tree.blockSignals(False)
            self._ebook_tree.setUpdatesEnabled(True)
        self._sync_checks_from_tree()
        self._update_preview_btn_state()
        return selected

    def _show_ebook_pending_selection_dialog(self):
        if not self._ebook_chapter_item:
            return
        dialog = QMessageBox(self.main)
        dialog.setWindowTitle("Select pending fragments")
        dialog.setText("What would you like to select?")
        dialog.setInformativeText(
            "Text to speech\nSelect fragments that have not been generated by TTS yet.\n\n"
            "Audio Enhancement\nSelect fragments with successfully generated TTS audio (green check). "
            "Fragments already enhanced (star) are excluded.\n\n"
            "This only changes the fragment checkboxes. It does not start processing."
        )
        tts_button = dialog.addButton("Text to speech", QMessageBox.ButtonRole.AcceptRole)
        enhancement_button = dialog.addButton("Audio Enhancement", QMessageBox.ButtonRole.AcceptRole)
        dialog.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is tts_button:
            count = self._select_ebook_fragment_predicate(lambda frag: frag.get('status') == 'waiting')
            if count == 0:
                QMessageBox.information(self.main, "Text to speech", "No pending TTS fragments are available in the current view.")
        elif clicked is enhancement_button:
            count = self._select_ebook_fragment_predicate(
                lambda frag: frag.get('status') == 'done' and not frag.get('audio_enhanced', False)
            )
            if count == 0:
                QMessageBox.information(self.main, "Audio Enhancement", "No completed, not-yet-enhanced TTS fragments are available in the current view.")

    def _apply_ebook_status_filter(self):
        if not self._ebook_chapter_item:
            return
        want_failed = self._ebook_sel_fail_btn.isChecked()
        frag_map = {f['index']: f for f in self._ebook_fragments}
        self._ebook_tree.setUpdatesEnabled(False)
        self._ebook_tree.blockSignals(True)
        try:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                match = False
                if want_failed and not child.isHidden():
                    idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                    frag = frag_map.get(idx)
                    match = bool(frag is not None and frag.get('status', 'waiting') == 'error')
                child.setCheckState(
                    COL_STATUS,
                    Qt.CheckState.Checked if match else Qt.CheckState.Unchecked,
                )
        finally:
            self._ebook_tree.blockSignals(False)
            self._ebook_tree.setUpdatesEnabled(True)
        self._sync_checks_from_tree()
        self._update_preview_btn_state()

    def _ebook_overlong_level(self, frag: Dict) -> Optional[str]:
        if frag.get('status') != 'done':
            return None
        dur = _get_wav_duration(frag.get('output_path') or '')
        if dur is None or dur <= 0:
            return None
        rate = self._ebook_speech_rate()
        if rate is None:
            return None
        parts = [
            (frag.get('prefix') or '').strip(),
            (frag.get('text') or '').strip(),
            (frag.get('suffix') or '').strip(),
        ]
        chars = len(" ".join(p for p in parts if p))
        if chars <= 0:
            return None
        expected = max(chars / rate, 1.0)
        ratio = dur / expected
        if ratio <= 1.5:
            return None
        if ratio < 2.0:
            return 'yellow'
        if ratio < 4.0:
            return 'orange'
        return 'red'

    def _show_ebook_timing_issues_dialog(self):
        if not self._ebook_chapter_item:
            return
        if self._ebook_speech_rate() is None:
            self.main._set_status(
                "Overlong detection needs more synthesized fragments to estimate the expected duration.",
                C["warning"],
            )
            return

        dlg = TimingIssuesDialog(
            self.main,
            fragments=self._ebook_fragments,
            classify=self._ebook_overlong_level,
            yellow_text="🟡 Yellow (1.5× – 2.0×)",
            hint_text="Based on audio duration vs expected duration for the text length",
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        select_yellow = dlg.yellow_check.isChecked()
        select_orange = dlg.orange_check.isChecked()
        select_red = dlg.red_check.isChecked()

        if not any([select_yellow, select_orange, select_red]):
            return

        frag_map = {f['index']: f for f in self._ebook_fragments}
        self._ebook_tree.setUpdatesEnabled(False)
        self._ebook_tree.blockSignals(True)
        try:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                if idx is None:
                    continue

                match = False
                if not child.isHidden():
                    frag = frag_map.get(idx)
                    if frag is not None:
                        level = self._ebook_overlong_level(frag)
                        if level == 'yellow':
                            match = select_yellow
                        elif level == 'orange':
                            match = select_orange
                        elif level == 'red':
                            match = select_red

                child.setCheckState(
                    COL_STATUS,
                    Qt.CheckState.Checked if match else Qt.CheckState.Unchecked,
                )
        finally:
            self._ebook_tree.blockSignals(False)
            self._ebook_tree.setUpdatesEnabled(True)
        self._sync_checks_from_tree()
        self._update_preview_btn_state()

    def _on_ebook_selection_changed(self):
        items = self._ebook_tree.selectedItems()
        if not items:
            return
        item = items[0]
        idx = item.data(COL_STATUS, Qt.ItemDataRole.UserRole)
        if idx is None:
            return
        self._load_fragment_audio(idx)
        frag = self._frag_for_index(idx)
        if not frag:
            return
        self._ebook_preview_text.setPlainText(frag.get('text', ''))
        self._seek_preview_to_fragment(idx)

    def _load_fragment_audio(self, idx: int) -> bool:
        frag = self._frag_for_index(idx)
        if not frag or frag.get('status') != 'done':
            return False

        path = frag.get('output_path')
        if not path or not os.path.exists(path):
            return False

        try:
            audio, sr = sf.read(path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            self.main.ebook_player.load_audio(audio, sr, fragment_idx=idx)
            return True
        except Exception as e:
            self.main._set_status(f"Cannot load audio for fragment {idx}: {e}", C["error"])
            return False

    def _on_ebook_tree_item_double_clicked(self, item, column):
        idx = item.data(COL_STATUS, Qt.ItemDataRole.UserRole)
        if idx is None:
            return
        if self._load_fragment_audio(idx):
            self.main._start_play()

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------

    def _get_checked_ebook_fragments(self, retry_errors: bool = False) -> List[Dict]:
        result = []
        if not self._ebook_chapter_item:
            return result
        for i in range(self._ebook_chapter_item.childCount()):
            child = self._ebook_chapter_item.child(i)
            if child.checkState(COL_STATUS) != Qt.CheckState.Checked:
                continue
            if child.isHidden():
                continue
            idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
            frag = self._frag_for_index(idx)
            if not frag:
                continue
            if retry_errors:
                if frag.get('status') not in ('waiting', 'error'):
                    continue
            result.append(frag)
        return result

    def _start_ebook_synthesis(self, retry_errors: bool = False,
                               fragments: Optional[List[Dict]] = None,
                               on_finished=None) -> bool:
        if not self.main._model_is_loaded:
            QMessageBox.warning(self.main, "Model not loaded", "Load the model first.")
            return False

        explicit = fragments is not None
        if explicit:
            to_process = list(fragments)
        else:
            to_process = self._get_checked_ebook_fragments(retry_errors=retry_errors)
        if not to_process:
            QMessageBox.information(self.main, "Nothing to synthesize", "No fragments selected.")
            return False

        already_done = [] if explicit else [f for f in to_process if f.get('status') == 'done']
        if already_done:
            reply = QMessageBox.question(
                self.main,
                "Re-synthesize completed fragments?",
                f"{len(already_done)} fragment(s) already have generated audio.\n\n"
                "Do you want to re-synthesize them anyway?\n"
                "Existing audio files will be overwritten.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )

            if reply == QMessageBox.StandardButton.No:
                to_process = [f for f in to_process if f.get('status') != 'done']
                if not to_process:
                    QMessageBox.information(self.main, "Nothing to synthesize",
                                            "No pending fragments left to process.")
                    return False

        self._ebook_tree.setUpdatesEnabled(False)
        try:
            for frag in to_process:
                _clear_audio_enhancement_state(frag)
                frag["status"] = "waiting"
                frag["error_msg"] = None
                self._update_ebook_tree_item(frag["index"])
        finally:
            self._ebook_tree.setUpdatesEnabled(True)

        self._synthesis_source = 'ebook'
        self._is_running = True
        self._completed_count = 0
        self._synth_start_time = time.monotonic()
        self._synth_total = len(to_process)
        self.main._update_action_buttons()

        total = self._synth_total
        self._synth_progress.setMaximum(total)
        self._synth_progress.setValue(0)
        self._synth_progress.setVisible(True)
        self._eta_label.setText(f"0/{total}")
        self._eta_label.setVisible(True)

        os.makedirs(self._ebook_output_dir, exist_ok=True)
        reserved_paths = {f['output_path'] for f in self._ebook_fragments if f.get('output_path')}

        self._worker = TTSWorker(
            backend=self.main._backend,
            fragments=to_process,
            output_dir=self._ebook_output_dir,
            reference_audio=self.main._get_ref_audio(),
            reference_text=self.main._get_ref_text(),
            filename_prefix=Path(self._epub_path).stem if self._epub_path else "ebook_fragment",
            generation_settings=self.main._get_generation_settings(),
            speaker_voices=self._get_speaker_voices_dict(),
            reserved_paths=reserved_paths,
        )

        self._worker.progress.connect(self._on_progress)
        self._worker.item_done.connect(self._on_item_done)
        self._worker.finished.connect(self._on_synthesis_finished)
        if on_finished is not None:
            self._worker.finished.connect(on_finished)
        self._worker.start()

        self.main._set_status(f"Ebook synthesis started — {total} fragments queued…")
        logger.info(f"Ebook synthesis started: {total} fragments")
        return True

    def _on_progress(self, idx: int, msg: str, is_error: bool):
        if idx >= 0:
            frag = self._frag_for_index(idx)
            if frag:
                new_status = 'error' if is_error else 'running'
                if frag.get('status') != new_status:
                    frag['status'] = new_status
                    self._update_ebook_tree_item(idx)
        color = C["error"] if is_error else C["text2"]
        self.main._set_status(msg, color)

    def _on_item_done(self, idx: int, result: str, is_error: bool):
        frag = self._frag_for_index(idx)
        if not frag:
            return
        if is_error:
            frag['status'] = 'error'
            frag['error_msg'] = result
        else:
            _clear_audio_enhancement_state(frag)
            frag['status'] = 'done'
            frag['output_path'] = result
            frag['error_msg'] = None
            frag['_checked'] = False
            item = self._ebook_frag_items.get(idx)
            if item:
                self._ebook_tree.blockSignals(True)
                try:
                    item.setCheckState(COL_STATUS, Qt.CheckState.Unchecked)
                finally:
                    self._ebook_tree.blockSignals(False)
            if result and os.path.exists(result):
                self._watch_queue.append(result)

        self._update_ebook_tree_item(idx)

        self._update_preview_btn_state()

        if not is_error and frag.get('output_path') and os.path.exists(frag.get('output_path', '')):
            selected = self._ebook_tree.selectedItems()
            if selected:
                sel_idx = selected[0].data(COL_STATUS, Qt.ItemDataRole.UserRole)
                if sel_idx == idx:
                    try:
                        audio, sr = sf.read(frag['output_path'], dtype="float32")
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        self.main.ebook_player.load_audio(audio, sr, fragment_idx=idx)
                    except Exception as e:
                        self.main._set_status(f"Cannot load audio: {e}", C["error"])

        self._completed_count += 1
        self._synth_progress.setValue(self._completed_count)

        total = getattr(self, '_synth_total', 0)
        remaining = total - self._completed_count
        if remaining > 0 and getattr(self, '_synth_start_time', None) is not None:
            elapsed = time.monotonic() - self._synth_start_time
            avg = elapsed / self._completed_count
            eta_s = avg * remaining
            self._eta_label.setText(f"{self._completed_count}/{total}  ~{_fmt(eta_s)} left")
        else:
            self._eta_label.setText(f"{self._completed_count}/{total}")

    def _on_synthesis_finished(self):
        self._is_running = False
        self._synth_progress.setVisible(False)
        self._eta_label.setVisible(False)

        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()

        done = sum(1 for f in self._ebook_fragments if f.get("status") == "done")
        error = sum(1 for f in self._ebook_fragments if f.get("status") == "error")

        self._ebook_speech_rate(rebuild=True)
        self._ebook_tree.setUpdatesEnabled(False)
        try:
            for f in self._ebook_fragments:
                if f.get("status") == "done":
                    self._update_ebook_tree_item(f["index"])
        finally:
            self._ebook_tree.setUpdatesEnabled(True)

        self.main._set_status(
            f"Synthesis complete — {done} done, {error} errors.",
            C["success"] if error == 0 else C["warning"],
        )
        self.main._update_action_buttons()
        logger.info(f"Synthesis finished: {done} done, {error} errors")

        if self._watch_queue:
            self._watch_timer.start()

        auto = self._auto_ebook_session_path()
        if auto:
            if self._write_ebook_session_to(str(auto)):
                logger.info(f"Auto-saved ebook session: {auto}")

    def _flush_watch_queue(self):
        if not self._watch_queue:
            self._watch_timer.stop()
            return
        batch = self._watch_queue[:100]
        del self._watch_queue[:100]
        existing = [p for p in batch if os.path.exists(p)]
        if existing:
            self._file_watcher.addPaths(existing)
        if not self._watch_queue:
            self._watch_timer.stop()

    def _re_synthesize_ebook_fragment(self, frag: Dict):
        if not self.main._model_is_loaded:
            QMessageBox.warning(self.main, "Model not loaded", "Load the model first.")
            return

        self._synthesis_source = 'ebook'

        _clear_audio_enhancement_state(frag)
        frag["status"] = "waiting"
        frag["error_msg"] = None
        self._update_ebook_tree_item(frag["index"])

        self._is_running = True
        self._completed_count = 0
        self._synth_start_time = time.monotonic()
        self._synth_total = 1
        self.main._update_action_buttons()
        self._synth_progress.setMaximum(1)
        self._synth_progress.setValue(0)
        self._synth_progress.setVisible(True)
        self._eta_label.setText("0/1")
        self._eta_label.setVisible(True)

        reserved_paths = {
            f['output_path'] for f in self._ebook_fragments if f.get('output_path')
        }

        self._worker = TTSWorker(
            backend=self.main._backend,
            fragments=[frag],
            output_dir=self._ebook_output_dir,
            reference_audio=self.main._get_ref_audio(),
            reference_text=self.main._get_ref_text(),
            filename_prefix=Path(self._epub_path).stem if self._epub_path else "ebook_fragment",
            generation_settings=self.main._get_generation_settings(),
            speaker_voices=self._get_speaker_voices_dict(),
            reserved_paths=reserved_paths,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.item_done.connect(self._on_item_done)
        self._worker.finished.connect(self._on_synthesis_finished)
        self._worker.start()

    # ------------------------------------------------------------------
    # Context Menu
    # ------------------------------------------------------------------

    def _show_ebook_context_menu(self, pos):
        item = self._ebook_tree.itemAt(pos)
        if not item:
            return
        idx = item.data(COL_STATUS, Qt.ItemDataRole.UserRole)
        if idx is None:
            return
        frag = next((f for f in self._ebook_fragments if f["index"] == idx), None)
        if not frag:
            return

        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{ background:{C['panel']}; border:1px solid {C['border2']}; color:{C['text']}; padding:4px 0; }}
            QMenu::item {{ padding:5px 20px; }}
            QMenu::item:selected {{ background:{C['accent2']}; }}
            QMenu::separator {{ background:{C['border']}; height:1px; margin:4px 0; }}
        """)

        has_audio = bool(
            frag.get("output_path") and os.path.exists(frag.get("output_path", ""))
        )
        model_ok = self.main._model_is_loaded

        act_open = menu.addAction("📁  Open output folder")
        act_open.setEnabled(has_audio)
        act_open.triggered.connect(
            lambda: _open_file(os.path.dirname(frag["output_path"]))
        )

        menu.addSeparator()

        act_re = menu.addAction("🔄  Re-synthesize this fragment")
        act_re.setEnabled(model_ok and not self._is_running)
        act_re.triggered.connect(lambda: self._re_synthesize_ebook_fragment(frag))

        menu.addSeparator()

        act_txt = menu.addAction("✏️  Edit text")
        act_txt.triggered.connect(lambda: self._edit_ebook_fragment_text(frag))

        act_all = menu.addAction("✏️  Add text to selected")
        act_all.triggered.connect(self._add_text_to_selected_ebook)

        act_dur = menu.addAction("⏱  Edit duration / add silence")
        act_dur.setEnabled(has_audio)
        act_dur.setToolTip(
            "Add extra silence before and/or after this fragment during export/preview.\n"
            "Cannot set duration shorter than the actual audio."
        )
        act_dur.triggered.connect(lambda: self._edit_ebook_fragment_timing(frag))

        speaker = frag.get("speaker") or ""
        if speaker:
            act_spk = menu.addAction(f"✏️  Edit speaker  ({speaker})")
        else:
            act_spk = menu.addAction("➕  Add speaker")
        act_spk.triggered.connect(lambda: self._edit_ebook_speaker(frag))

        if speaker:
            act_clr = menu.addAction("✕  Remove speaker")
            act_clr.triggered.connect(lambda: self._edit_ebook_speaker(frag, clear=True))

        act_spk_sel = menu.addAction("✏️  Set speaker for selected")
        act_spk_sel.triggered.connect(self._set_speaker_for_selected_ebook)

        menu.addSeparator()

        pos_in_list = next(
            (i for i, f in enumerate(self._ebook_fragments) if f["index"] == idx), -1
        )

        act_add = menu.addAction("➕  Add fragment after")
        act_add.setEnabled(not self._is_running)
        act_add.triggered.connect(lambda: self._add_ebook_fragment_after(frag))

        act_del = menu.addAction("🗑  Remove fragment")
        act_del.setEnabled(not self._is_running)
        act_del.triggered.connect(lambda: self._remove_ebook_fragment(frag))

        act_up = menu.addAction("⬆  Move up")
        act_up.setEnabled(not self._is_running and pos_in_list > 0)
        act_up.triggered.connect(lambda: self._move_ebook_fragment(frag, -1))

        act_down = menu.addAction("⬇  Move down")
        act_down.setEnabled(
            not self._is_running and 0 <= pos_in_list < len(self._ebook_fragments) - 1
        )
        act_down.triggered.connect(lambda: self._move_ebook_fragment(frag, 1))

        menu.addSeparator()

        act_merge = menu.addAction("🔀  Merge fragments")
        act_merge.setEnabled(not self._is_running and len(self._ebook_fragments) > 1)
        act_merge.triggered.connect(lambda: self._merge_ebook_fragments(frag))

        menu.exec(self._ebook_tree.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------------
    # Fragment Editing
    # ------------------------------------------------------------------

    def _undo_begin(self, with_files: bool = False) -> Optional[Dict]:
        try:
            return snapshot_fragments(self._ebook_fragments, with_files)
        except Exception as e:
            logger.warning(f"Undo snapshot failed: {e}")
            self.main.undo_manager.clear()
            return None

    def _undo_commit(self, label: str, before: Optional[Dict]):
        if before is not None:
            self.main.undo_manager.push('ebook', label, before)

    def _undo_capture(self, with_files: bool = False) -> Dict:
        return snapshot_fragments(self._ebook_fragments, with_files)

    def _undo_restore(self, state: Dict) -> int:
        missing = restore_snapshot_files(state, self._ebook_fragments, self._file_watcher)
        missing_set = set(missing)
        fragments = copy.deepcopy(state['fragments'])
        for f in fragments:
            if f.get('output_path') in missing_set:
                f['status'] = 'waiting'
                f['output_path'] = None
        self._ebook_fragments = fragments
        if state.get('files') is not None:
            self.main._current_fragment_idx = None
            self.main._audio_data = None
            if hasattr(self.main, '_wave_out'):
                self.main._wave_out.clear()
            self.main._play_btn.setEnabled(False)
            self.main._stop_btn.setEnabled(False)
            self.main._time_lbl.setText("0:00 / 0:00")
        self._populate_ebook_tree()
        self._sync_ebook_speaker_ui()
        self.main._update_action_buttons()
        self._update_preview_btn_state()
        return len(missing)

    def _edit_ebook_fragment_text(self, frag: Dict):
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Edit fragment #{frag['index'] + 1}")
        dlg.resize(560, 260)
        dlg.setStyleSheet(self.main.styleSheet())

        lay = QVBoxLayout(dlg)
        lay.setSpacing(8)

        info = QLabel(f"Speaker: {frag.get('speaker') or '—'}")
        info.setStyleSheet(f"color:{C['text3']};font-size:11px;")
        lay.addWidget(info)

        editor = QPlainTextEdit()
        editor.setFont(QFont("Segoe UI", 13))
        editor.setPlainText(frag.get('text', ''))
        editor.selectAll()
        lay.addWidget(editor, 1)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        editor.setFocus()

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        new_text = editor.toPlainText().strip()
        if not new_text or new_text == frag.get('text', ''):
            return

        before = self._undo_begin()
        frag['text'] = new_text
        frag['status'] = 'waiting'
        frag['error_msg'] = None
        self._update_ebook_tree_item(frag['index'])
        self._ebook_preview_text.setPlainText(new_text)
        self._undo_commit(f"text edit of fragment #{frag['index'] + 1}", before)
        self.main._set_status(f"Fragment #{frag['index'] + 1} text updated — status reset to waiting.")
        
    def _prompt_ebook_speaker_name(self, title: str, message: str, current: str) -> Tuple[Optional[str], bool]:
        all_speakers = sorted(
            {
                (f.get('speaker') or "").strip()
                for f in self._ebook_fragments
                if (f.get('speaker') or "").strip()
            },
            key=str.lower,
        )

        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(380, 150)
        dlg.setStyleSheet(self.main.styleSheet())

        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)
        lay.setContentsMargins(14, 14, 14, 10)

        lbl = QLabel(message)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        lay.addWidget(lbl)

        combo = QComboBox()
        combo.setEditable(True)
        combo.addItems(all_speakers)
        combo.setCurrentText(current)
        combo.setMinimumHeight(26)
        combo.lineEdit().setPlaceholderText("Leave empty to clear / use default voice")
        lay.addWidget(combo)

        hint = QLabel(
            "Choose an existing speaker from the list, type a new name, "
            "or leave the field empty to clear the speaker / use the default voice."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{C['text3']};font-size:10px;font-style:italic;")
        lay.addWidget(hint)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        combo.lineEdit().selectAll()
        combo.setFocus()

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None, False

        return combo.currentText(), True

    def _edit_ebook_speaker(self, frag: Dict, clear: bool = False):
        if clear:
            before = self._undo_begin()
            frag['speaker'] = None
            self._update_ebook_tree_item(frag['index'])
            self._sync_ebook_speaker_ui()
            self._undo_commit(f"speaker removal on fragment #{frag['index'] + 1}", before)
            return

        current = frag.get('speaker') or ""
        name, ok = self._prompt_ebook_speaker_name(
            "Speaker name",
            "Select or enter speaker name:",
            current,
        )
        if ok:
            before = self._undo_begin()
            frag['speaker'] = name.strip() or None
            self._update_ebook_tree_item(frag['index'])
            self._sync_ebook_speaker_ui()
            self._undo_commit(f"speaker change on fragment #{frag['index'] + 1}", before)

    def _set_speaker_for_selected_ebook(self):
        if not self._ebook_fragments or not self._ebook_chapter_item:
            return

        checked_indices: set = set()
        for i in range(self._ebook_chapter_item.childCount()):
            child = self._ebook_chapter_item.child(i)
            if (not child.isHidden()
                    and child.checkState(COL_STATUS) == Qt.CheckState.Checked):
                idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                if idx is not None:
                    checked_indices.add(idx)

        if not checked_indices:
            QMessageBox.information(
                self.main, "Nothing selected",
                "No fragments are checked.\nCheck at least one fragment first."
            )
            return

        checked_frags = [f for f in self._ebook_fragments if f['index'] in checked_indices]
        current = checked_frags[0].get('speaker') or ""

        name, ok = self._prompt_ebook_speaker_name(
            "Speaker name",
            f"Set speaker for {len(checked_frags)} selected fragment(s):",
            current,
        )
        if not ok:
            return

        new_speaker = name.strip() or None
        before = self._undo_begin()
        for frag in checked_frags:
            frag['speaker'] = new_speaker
            self._update_ebook_tree_item(frag['index'])

        self._sync_ebook_speaker_ui()
        self._undo_commit(f"speaker change on {len(checked_frags)} fragment(s)", before)
        self.main._set_status(
            f"Speaker {'set to ' + new_speaker if new_speaker else 'cleared'} "
            f"for {len(checked_frags)} fragment(s).",
            C["accent"],
        )

    def _add_text_to_selected_ebook(self):
        if not self._ebook_fragments or not self._ebook_chapter_item:
            return

        checked_indices: set = set()
        for i in range(self._ebook_chapter_item.childCount()):
            child = self._ebook_chapter_item.child(i)
            if (not child.isHidden()
                    and child.checkState(COL_STATUS) == Qt.CheckState.Checked):
                idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                if idx is not None:
                    checked_indices.add(idx)

        if not checked_indices:
            QMessageBox.information(
                self.main, "Nothing selected",
                "No fragments are checked.\nCheck at least one fragment first."
            )
            return

        checked_frags = [f for f in self._ebook_fragments if f['index'] in checked_indices]

        dlg = QDialog(self)
        dlg.setWindowTitle("Add text to selected fragments")
        dlg.resize(540, 310)
        dlg.setStyleSheet(self.main.styleSheet())

        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)

        radio_row = QHBoxLayout()
        rb_prepend = QRadioButton("Prepend  (add before text)")
        rb_append = QRadioButton("Append  (add after text)")
        rb_prepend.setChecked(True)
        radio_row.addWidget(rb_prepend)
        radio_row.addWidget(rb_append)
        radio_row.addStretch()
        lay.addLayout(radio_row)

        state_lbl = QLabel()
        state_lbl.setStyleSheet(
            f"color:{C['text2']};font-size:11px;"
            f"background:{C['surface']};padding:6px 8px;"
            f"border:1px solid {C['border']};border-radius:3px;"
        )
        state_lbl.setWordWrap(True)
        lay.addWidget(state_lbl)

        field_lbl = QLabel()
        field_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        lay.addWidget(field_lbl)

        editor = QLineEdit()
        editor.setFont(QFont("Segoe UI", 12))
        lay.addWidget(editor)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        def _build_counts(use_prefix: bool) -> Dict[str, int]:
            key = 'prefix' if use_prefix else 'suffix'
            counts: Dict[str, int] = {}
            for f in checked_frags:
                v = (f.get(key) or '').strip()
                counts[v] = counts.get(v, 0) + 1
            return counts

        def _update_mode():
            is_prepend = rb_prepend.isChecked()
            mode_word = "prefix" if is_prepend else "suffix"
            counts = _build_counts(is_prepend)
            lines = []
            for v, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
                label = f'"{v}"' if v else "(none)"
                lines.append(f"  {label}  ·  {cnt} fragment(s)")
            state_lbl.setText(
                f"Current {mode_word} in {len(checked_indices)} checked fragment(s):\n"
                + "\n".join(lines)
            )
            field_lbl.setText(
                f"New {mode_word} for all checked fragments "
                f"(leave empty to clear):"
            )
            common = list(counts.keys())[0] if len(counts) == 1 else ""
            editor.setText(common)
            editor.selectAll()

        rb_prepend.toggled.connect(_update_mode)
        _update_mode()
        editor.setFocus()

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        new_text = editor.text().strip()
        is_prepend = rb_prepend.isChecked()
        key = 'prefix' if is_prepend else 'suffix'
        mode_word = "prefix" if is_prepend else "suffix"

        before = self._undo_begin()

        for frag in self._ebook_fragments:
            if frag['index'] not in checked_indices:
                continue
            frag[key] = new_text
            frag['status'] = 'waiting'
            frag['error_msg'] = None
            self._update_ebook_tree_item(frag['index'])

        self._undo_commit(f"{mode_word} change on {len(checked_indices)} fragment(s)", before)
        self._update_preview_btn_state()

        if new_text:
            self.main._set_status(
                f"{mode_word.capitalize()} '{new_text}' applied to {len(checked_indices)} "
                f"fragment(s) — status reset to waiting."
            )
        else:
            self.main._set_status(
                f"{mode_word.capitalize()} cleared for {len(checked_indices)} "
                f"fragment(s) — status reset to waiting."
            )

    def _edit_ebook_fragment_timing(self, frag: Dict):
        path = frag.get('output_path')
        if not path or not os.path.exists(path):
            QMessageBox.warning(
                self.main, "No audio",
                "Synthesize this fragment first before adjusting its duration."
            )
            return

        audio_dur_s = _get_wav_duration(path)
        if audio_dur_s is None:
            QMessageBox.warning(self.main, "Error", "Cannot read audio duration.")
            return

        audio_dur_ms = int(audio_dur_s * 1000)
        current_target = frag.get('target_duration_ms', audio_dur_ms)
        current_extra_ms = max(0, current_target - audio_dur_ms)
        current_pre_ms = int(frag.get('pre_silence_ms') or 0)

        checked_indices: set = set()
        if self._ebook_chapter_item:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                if (not child.isHidden()
                        and child.checkState(COL_STATUS) == Qt.CheckState.Checked):
                    cidx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                    if cidx is not None:
                        checked_indices.add(cidx)
        checked_count = len(checked_indices)

        dlg = QDialog(self)
        dlg.setWindowTitle(f"Edit duration — fragment #{frag['index'] + 1}")
        dlg.resize(420, 290)
        dlg.setStyleSheet(self.main.styleSheet())

        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)
        lay.setContentsMargins(14, 14, 14, 10)

        audio_lbl = QLabel(f"Audio duration:  {_fmt_ms(audio_dur_ms)}")
        audio_lbl.setStyleSheet(f"color:{C['text2']};font-size:12px;")
        lay.addWidget(audio_lbl)

        pre_row = QHBoxLayout()
        pre_lbl = QLabel("Extra silence before (ms):")
        pre_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        pre_spin = QSpinBox()
        pre_spin.setRange(0, 120000)
        pre_spin.setValue(current_pre_ms)
        pre_spin.setSingleStep(100)
        pre_spin.setMinimumWidth(110)
        pre_spin.setToolTip(
            "Extra silence inserted before this fragment during audiobook export and preview.\n"
            "Useful for pauses before a new paragraph, title or chapter heading."
        )
        pre_row.addWidget(pre_lbl)
        pre_row.addWidget(pre_spin)
        pre_row.addStretch()
        lay.addLayout(pre_row)

        sil_row = QHBoxLayout()
        sil_lbl = QLabel("Extra silence after (ms):")
        sil_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        sil_spin = QSpinBox()
        sil_spin.setRange(0, 120000)
        sil_spin.setValue(current_extra_ms)
        sil_spin.setSingleStep(100)
        sil_spin.setMinimumWidth(110)
        sil_spin.setToolTip(
            "Extra silence appended after this fragment during audiobook export and preview.\n"
            "0 = no extra silence (use global silence setting only)."
        )
        sil_row.addWidget(sil_lbl)
        sil_row.addWidget(sil_spin)
        sil_row.addStretch()
        lay.addLayout(sil_row)

        total_lbl = QLabel(
            f"Total duration (this fragment):  "
            f"{_fmt_ms(current_pre_ms + audio_dur_ms + current_extra_ms)}"
        )
        total_lbl.setStyleSheet(f"color:{C['accent']};font-size:11px;font-weight:600;")
        lay.addWidget(total_lbl)

        def _update_total_lbl():
            total_lbl.setText(
                f"Total duration (this fragment):  "
                f"{_fmt_ms(pre_spin.value() + audio_dur_ms + sil_spin.value())}"
            )

        sil_spin.valueChanged.connect(lambda _v: _update_total_lbl())
        pre_spin.valueChanged.connect(lambda _v: _update_total_lbl())

        scope_row = QHBoxLayout()
        rb_this = QRadioButton("This fragment only")
        rb_checked = QRadioButton(f"All checked fragments ({checked_count})")
        rb_this.setChecked(True)
        rb_checked.setEnabled(checked_count > 0)
        rb_checked.setToolTip(
            "Apply the silence before/after values to every checked fragment that has audio.\n"
            "Fragments without synthesized audio are skipped."
        )
        scope_row.addWidget(rb_this)
        scope_row.addWidget(rb_checked)
        scope_row.addStretch()
        lay.addLayout(scope_row)

        hint = QLabel(
            "Silence before/after is added during audiobook export/preview,\n"
            "in addition to the global 'Silence between fragments' setting."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{C['text3']};font-size:10px;font-style:italic;")
        lay.addWidget(hint)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        pre_ms = pre_spin.value()
        extra_ms = sil_spin.value()
        apply_to_checked = rb_checked.isChecked()

        targets: List[Tuple[Dict, int]] = []
        skipped = 0
        if apply_to_checked:
            for f in self._ebook_fragments:
                if f['index'] not in checked_indices:
                    continue
                f_path = f.get('output_path')
                if not f_path or not os.path.exists(f_path):
                    skipped += 1
                    continue
                f_dur_s = _get_wav_duration(f_path)
                if f_dur_s is None:
                    skipped += 1
                    continue
                targets.append((f, int(f_dur_s * 1000)))
        else:
            targets.append((frag, audio_dur_ms))

        if not targets:
            QMessageBox.information(
                self.main, "Nothing to update",
                "None of the checked fragments has synthesized audio."
            )
            return

        before = self._undo_begin()

        for f, f_dur_ms in targets:
            if pre_ms <= 0:
                f.pop('pre_silence_ms', None)
            else:
                f['pre_silence_ms'] = pre_ms

            if extra_ms <= 0:
                f.pop('target_duration_ms', None)
            else:
                f['target_duration_ms'] = f_dur_ms + extra_ms

            self._update_ebook_tree_item(f['index'])

        if apply_to_checked:
            self._undo_commit(f"duration change of {len(targets)} fragment(s)", before)
            skipped_txt = f" ({skipped} skipped — no audio)" if skipped else ""
            self.main._set_status(
                f"Silence before: {pre_ms} ms, silence after: {extra_ms} ms "
                f"applied to {len(targets)} fragment(s){skipped_txt}.",
                C["accent"],
            )
        else:
            self._undo_commit(f"duration change of fragment #{frag['index'] + 1}", before)
            self.main._set_status(
                f"Fragment #{frag['index'] + 1} — audio: {_fmt_ms(audio_dur_ms)}, "
                f"silence before: {pre_ms} ms, silence after: {extra_ms} ms.",
                C["accent"],
            )

    # ------------------------------------------------------------------
    # Speaker UI (Ebook)
    # ------------------------------------------------------------------

    def _sync_ebook_speaker_ui(self):
        self.main._ctx_call(1, self._sync_ebook_speaker_ui_inner)

    def _sync_ebook_speaker_ui_inner(self):
        freq: Dict[str, int] = {}
        for f in self._ebook_fragments:
            spk = f.get("speaker")
            if spk and str(spk).strip():
                k = str(spk).strip()
                freq[k] = freq.get(k, 0) + 1

        speakers = sorted(freq.keys(), key=lambda s: freq[s], reverse=True)

        if not speakers:
            if self._dubbing_mode:
                self._dubbing_mode = False
                self._speaker_list = []
                self._speaker_voices = {}
                while self.main._speakers_lay.count():
                    item = self.main._speakers_lay.takeAt(0)
                    if item.widget():
                        item.widget().deleteLater()
                self.main._speakers_container.setVisible(False)
                self.main._voice_single_container.setVisible(True)
                if hasattr(self.main, "_whisper_section_widget"):
                    self.main._whisper_section_widget.setVisible(True)
            return

        if set(speakers) == set(self._speaker_list) and self._dubbing_mode:
            return

        saved_paths: Dict[str, str] = {}
        saved_texts: Dict[str, str] = {}
        for spk, sv in self._speaker_voices.items():
            drop = sv.get("drop")
            ref_text = sv.get("ref_text")
            if drop and drop.file_path:
                saved_paths[spk] = drop.file_path
            if ref_text:
                t = ref_text.toPlainText()
                if t:
                    saved_texts[spk] = t

        self._speaker_list = speakers
        self._dubbing_mode = True
        self.main._rebuild_voice_cloning_for_speakers()

        for spk, path in saved_paths.items():
            if spk in self._speaker_voices and os.path.exists(path):
                sv = self._speaker_voices[spk]
                if "drop" not in sv:
                    continue
                sv["drop"]._set(path)
                sv["player"].load(path)
                sv["proc_btn"].setEnabled(True)
                sv["tr_btn"].setEnabled(
                    self.main._whisper_backend is not None
                    and self.main._whisper_backend.is_downloaded(self.main._w_size.currentData())
                )

        for spk, text in saved_texts.items():
            if spk in self._speaker_voices and text:
                sv = self._speaker_voices[spk]
                if "ref_text" in sv:
                    sv["ref_text"].setPlainText(text)

        self.main._set_status(
            f"{len(speakers)} speaker(s) — add reference audio for each in Voice cloning.",
            C["accent"],
        )

    def _rebuild_voice_cloning_for_speakers(self):
        self.main._ctx_call(1, self.main._rebuild_voice_cloning_for_speakers)

    def _get_speaker_voices_dict(self) -> Optional[Dict]:
        return self.main._ctx_call(1, self.main._get_speaker_voices_dict)

    # ------------------------------------------------------------------
    # Fragment Management
    # ------------------------------------------------------------------

    def _add_ebook_fragment_after(self, frag: Dict):
        dlg = QDialog(self)
        dlg.setWindowTitle("Add fragment")
        dlg.resize(520, 220)
        dlg.setStyleSheet(self.main.styleSheet())

        lay = QVBoxLayout(dlg)
        lay.setSpacing(8)

        lbl = QLabel("Enter text for the new fragment:")
        lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        lay.addWidget(lbl)

        editor = QPlainTextEdit()
        editor.setFont(QFont("Segoe UI", 13))
        lay.addWidget(editor, 1)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        editor.setFocus()

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        new_text = editor.toPlainText().strip()
        if not new_text:
            return

        pos = next((i for i, f in enumerate(self._ebook_fragments) if f['index'] == frag['index']), -1)
        if pos < 0:
            return

        before = self._undo_begin(True)

        new_frag = {
            'index': 0,
            'text': new_text,
            'speaker': frag.get('speaker'),
            'status': 'waiting',
            'output_path': None,
            'error_msg': None,
        }
        self._ebook_fragments.insert(pos + 1, new_frag)

        for i, f in enumerate(self._ebook_fragments):
            f['index'] = i

        self._rename_ebook_outputs_to_match_order()
        self._populate_ebook_tree()
        self.main._update_action_buttons()
        self._undo_commit("adding a fragment", before)

        new_item = self._ebook_frag_items.get(pos + 1)
        if new_item:
            self._ebook_tree.setCurrentItem(new_item)

    def _remove_ebook_fragment(self, frag: Dict):
        checked_indices = set()
        if self._ebook_chapter_item:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                if child.checkState(COL_STATUS) == Qt.CheckState.Checked and not child.isHidden():
                    idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                    if idx is not None:
                        checked_indices.add(idx)

        checked_count = len(checked_indices)
        is_checked = frag['index'] in checked_indices

        dlg = QDialog(self)
        dlg.setWindowTitle("Remove fragment")
        dlg.setStyleSheet(self.main.styleSheet())
        dlg.resize(420, 160)
        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)

        msg_lbl = QLabel(
            f"Remove fragment #{frag['index'] + 1}?\n\"{frag.get('text', '')[:70]}\""
        )
        msg_lbl.setWordWrap(True)
        msg_lbl.setStyleSheet(f"color:{C['text']};font-size:12px;")
        lay.addWidget(msg_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_this = QPushButton("Remove this one")
        btn_all = QPushButton(f"Remove all checked  ({checked_count})")
        btn_all.setEnabled(checked_count > 0 and is_checked)
        btn_all.setToolTip("Removes all fragments that have a checked checkbox")
        btn_cancel = QPushButton("Cancel")

        btn_this.setStyleSheet(_btn(C["error"]))
        btn_all.setStyleSheet(_btn(C["error"]))

        btn_row.addWidget(btn_this)
        btn_row.addWidget(btn_all)
        btn_row.addStretch()
        btn_row.addWidget(btn_cancel)
        lay.addLayout(btn_row)

        result = {"action": None}
        btn_this.clicked.connect(lambda: (result.update({"action": "one"}), dlg.accept()))
        btn_all.clicked.connect(lambda: (result.update({"action": "all"}), dlg.accept()))
        btn_cancel.clicked.connect(dlg.reject)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        if result["action"] == "all":
            self._remove_ebook_fragments_by_index(checked_indices)
        else:
            self._remove_ebook_fragments_by_index({frag['index']})

    def _remove_ebook_fragments_by_index(self, indices: Set[int]) -> Optional[Dict[int, int]]:
        removed_fragments = [f for f in self._ebook_fragments if f['index'] in indices]
        if not removed_fragments:
            return None

        before = self._undo_begin(True)

        old_indices = {id(f): f['index'] for f in self._ebook_fragments}
        self._ebook_fragments = [f for f in self._ebook_fragments if f['index'] not in indices]

        try:
            srt_tab = getattr(self.main, 'srt_tab', None)
            if srt_tab is not None and hasattr(srt_tab, '_release_audio_file_locks'):
                srt_tab._release_audio_file_locks()
        except Exception:
            pass

        try:
            self.main._stop_play()
        except Exception:
            pass
        QApplication.processEvents()

        for f in removed_fragments:
            p = f.get('output_path', '')
            if not p or not os.path.exists(p):
                continue
            try:
                self._file_watcher.removePath(p)
            except Exception:
                pass
            try:
                dst = move_to_trash(p)
                logger.info(f"Moved removed audio to trash: {dst}")
            except Exception as e:
                logger.error(f"Cannot move {p} to trash: {e}")
                self.main._set_status(
                    f"Could not move file to trash: {Path(p).name} "
                    f"(close any player or Explorer window and retry)",
                    C["warning"],
                )

        for i, f in enumerate(self._ebook_fragments):
            f['index'] = i

        mapping = {old_indices[id(f)]: f['index'] for f in self._ebook_fragments}

        self._rename_ebook_outputs_to_match_order()
        self._populate_ebook_tree()
        self.main._update_action_buttons()
        self._update_preview_btn_state()
        self._undo_commit(f"removal of {len(removed_fragments)} fragment(s)", before)
        self.main._set_status(f"Fragment(s) removed. {len(self._ebook_fragments)} fragments remaining.")
        return mapping

    def _rename_ebook_outputs_to_match_order(self):
        if not self._ebook_output_dir:
            return

        try:
            srt_tab = getattr(self.main, 'srt_tab', None)
            if srt_tab is not None and hasattr(srt_tab, '_release_audio_file_locks'):
                srt_tab._release_audio_file_locks()
        except Exception:
            pass
        QApplication.processEvents()

        try:
            prefix = Path(self._epub_path).stem if self._epub_path else "ebook_fragment"

            def _norm(p: str) -> str:
                return os.path.normcase(os.path.abspath(p))

            to_rename: List[Dict] = []
            seen_paths = set()
            for frag in self._ebook_fragments:
                p = frag.get('output_path')
                if not p or not os.path.exists(p):
                    continue
                key = _norm(p)
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                to_rename.append(frag)
            if not to_rename:
                return

            desired = {
                frag['index']: os.path.join(
                    self._ebook_output_dir, f"{prefix}_{frag['index'] + 1:03d}.wav"
                )
                for frag in to_rename
            }

            if all(
                _norm(frag['output_path']) == _norm(desired[frag['index']])
                for frag in to_rename
            ):
                return

            for frag in to_rename:
                try:
                    self._file_watcher.removePath(frag['output_path'])
                except Exception:
                    pass

            def _safe_rename(src: str, dst: str, retries: int = 15, delay: float = 0.1) -> Tuple[bool, Optional[Exception]]:
                last_exc: Optional[Exception] = None
                for attempt in range(retries):
                    if os.path.exists(dst):
                        return False, FileExistsError(dst)
                    try:
                        os.rename(src, dst)
                        return True, None
                    except FileNotFoundError as e:
                        return False, e
                    except OSError as e:
                        last_exc = e
                        if attempt < retries - 1:
                            QApplication.processEvents()
                            time.sleep(delay)
                return False, last_exc

            protected_keys = ("audio_enhancement_original_path", "audio_enhancement_previous_path")

            def _is_protected(path: str) -> bool:
                key = _norm(path)
                for other in self._ebook_fragments:
                    for protected_key in protected_keys:
                        value = other.get(protected_key)
                        if value and _norm(value) == key:
                            return True
                return False

            def _retarget_protected(old_path: str, new_path: str) -> None:
                old_key = _norm(old_path)
                for other in self._ebook_fragments:
                    for protected_key in protected_keys:
                        value = other.get(protected_key)
                        if value and _norm(value) == old_key:
                            other[protected_key] = new_path

            def _relocate_protected(path: str) -> Optional[str]:
                keep_dir = os.path.join(os.path.dirname(path), "audio_enhanced", "_originals")
                try:
                    os.makedirs(keep_dir, exist_ok=True)
                except OSError as mk_err:
                    logger.warning(f"Cannot create originals folder {keep_dir}: {mk_err}")
                    return None
                stem, ext = os.path.splitext(os.path.basename(path))
                candidate = os.path.join(keep_dir, f"{stem}{ext}")
                n = 1
                while os.path.exists(candidate):
                    candidate = os.path.join(keep_dir, f"{stem}_{n}{ext}")
                    n += 1
                try:
                    self._file_watcher.removePath(path)
                except Exception:
                    pass
                ok, err = _safe_rename(path, candidate)
                if not ok:
                    logger.warning(f"Cannot relocate protected audio {path}: {err}")
                    return None
                _retarget_protected(path, candidate)
                logger.info(f"Relocated original audio {path} -> {candidate}")
                return candidate

            owned = {
                _norm(f['output_path']) for f in self._ebook_fragments if f.get('output_path')
            }

            def _temp_path(src: str) -> str:
                if '.__reorder__' in os.path.basename(src):
                    return src
                root, ext = os.path.splitext(src)
                candidate = f"{root}.__reorder__{ext}"
                n = 1
                while os.path.exists(candidate) or _norm(candidate) in owned or _is_protected(candidate):
                    candidate = f"{root}.__reorder__{n}{ext}"
                    n += 1
                return candidate

            def _owner_of(path: str, exclude_index: int) -> Optional[Dict]:
                key = _norm(path)
                for other in self._ebook_fragments:
                    other_path = other.get('output_path')
                    if other['index'] == exclude_index or not other_path:
                        continue
                    if _norm(other_path) == key:
                        return other
                return None

            for frag in to_rename:
                src = frag['output_path']
                tmp = _temp_path(src)
                if tmp == src:
                    continue
                ok, err = _safe_rename(src, tmp)
                if ok:
                    frag['output_path'] = tmp
                    owned.add(_norm(tmp))
                    _retarget_protected(src, tmp)
                else:
                    logger.warning(f"Reorder phase 1 failed for {src}: {err}")

            backup_dir = os.path.join(self._ebook_output_dir, "__undo_backup")
            ts = int(time.time() * 1000)
            failed_count = 0
            pending = list(to_rename)

            while pending:
                progress = False
                next_pending: List[Dict] = []
                for frag in pending:
                    idx = frag['index']
                    cur = frag['output_path']
                    dst = desired[idx]

                    if _norm(cur) == _norm(dst):
                        frag['output_path'] = dst
                        progress = True
                        continue

                    if os.path.exists(dst):
                        if _owner_of(dst, idx) is not None:
                            next_pending.append(frag)
                            continue
                        cleared = False
                        if _is_protected(dst):
                            cleared = _relocate_protected(dst) is not None
                        else:
                            try:
                                os.remove(dst)
                                cleared = True
                                logger.info(f"Removed orphan reorder target: {dst}")
                            except Exception as rm_err:
                                logger.warning(f"Cannot remove orphan target {dst}: {rm_err}")
                            if not cleared:
                                try:
                                    os.makedirs(backup_dir, exist_ok=True)
                                    bdst = os.path.join(backup_dir, f"{ts}_{os.path.basename(dst)}")
                                    shutil.move(dst, bdst)
                                    cleared = True
                                    logger.info(f"Moved orphan target to backup: {bdst}")
                                except Exception as mv_err:
                                    logger.error(f"Cannot move orphan target {dst}: {mv_err}")
                        if not cleared:
                            failed_count += 1
                            continue

                    ok, err = _safe_rename(cur, dst)
                    if ok:
                        frag['output_path'] = dst
                        _retarget_protected(cur, dst)
                        progress = True
                    else:
                        failed_count += 1
                        logger.warning(
                            f"Reorder phase 2 failed {cur} -> {dst}: {err}; "
                            f"file kept at {cur}"
                        )

                if not next_pending:
                    break
                if not progress:
                    failed_count += len(next_pending)
                    for frag in next_pending:
                        logger.warning(
                            f"Reorder blocked for fragment {frag['index']}: "
                            f"target occupied, file kept at {frag['output_path']}"
                        )
                    break
                pending = next_pending

            for frag in self._ebook_fragments:
                p = frag.get('output_path')
                if p and os.path.exists(p):
                    try:
                        self._file_watcher.addPath(p)
                    except Exception:
                        pass

            if failed_count:
                logger.warning(f"Reorder completed with {failed_count} file(s) not renamed")
                self.main._set_status(
                    f"{failed_count} audio file(s) could not be renamed and were kept "
                    f"under temporary names; they will be fixed on the next reorder.",
                    C["warning"],
                )
        finally:
            self._sanitize_ebook_outputs()

    def _sanitize_ebook_outputs(self) -> int:
        prefix = Path(self._epub_path).stem if self._epub_path else "ebook_fragment"

        def _norm(p: str) -> str:
            return os.path.normcase(os.path.abspath(p))

        def _expected(frag: Dict) -> str:
            return f"{prefix}_{frag['index'] + 1:03d}.wav"

        ordered = sorted(
            self._ebook_fragments,
            key=lambda f: 0 if os.path.basename(f.get('output_path') or "") == _expected(f) else 1,
        )

        claimed = set()
        reset_count = 0
        for frag in ordered:
            if frag.get('status') != 'done':
                continue
            path = frag.get('output_path')
            valid = False
            if path:
                try:
                    valid = os.path.isfile(path) and os.path.getsize(path) > 0
                except OSError:
                    valid = False
            if valid:
                key = _norm(path)
                if key in claimed:
                    valid = False
                else:
                    claimed.add(key)
            if not valid:
                logger.warning(
                    f"Fragment {frag['index'] + 1} marked done but audio is missing, "
                    f"empty or shared: {path}; reset to waiting"
                )
                frag['status'] = 'waiting'
                frag['output_path'] = None
                frag['error_msg'] = None
                reset_count += 1

        if reset_count:
            self.main._set_status(
                f"{reset_count} fragment(s) had missing or invalid audio and were reset to waiting.",
                C["warning"],
            )
        return reset_count

    def _move_ebook_fragment(self, frag: Dict, direction: int):
        pos = next((i for i, f in enumerate(self._ebook_fragments) if f['index'] == frag['index']), -1)
        if pos < 0:
            return
        new_pos = pos + direction
        if new_pos < 0 or new_pos >= len(self._ebook_fragments):
            return

        label = f"moving fragment #{frag['index'] + 1} {'down' if direction > 0 else 'up'}"
        before = self._undo_begin(True)

        self._ebook_fragments[pos], self._ebook_fragments[new_pos] = \
            self._ebook_fragments[new_pos], self._ebook_fragments[pos]

        for i, f in enumerate(self._ebook_fragments):
            f['index'] = i

        self._rename_ebook_outputs_to_match_order()
        self._populate_ebook_tree()
        self._undo_commit(label, before)

        moved_item = self._ebook_frag_items.get(new_pos)
        if moved_item:
            self._ebook_tree.setCurrentItem(moved_item)

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def _plan_ebook_length_merge(
        self, fragments: List[Dict], min_len: int, max_len: int
    ) -> List[List[Dict]]:
        pos_by_index = {f['index']: i for i, f in enumerate(self._ebook_fragments)}

        def text_len(f: Dict) -> int:
            return len((f.get('text') or '').strip())

        def speaker_key(f: Dict) -> str:
            return str(f.get('speaker') or '').strip().casefold()

        def joined_len(total: int, extra: int) -> int:
            if total > 0 and extra > 0:
                return total + 1 + extra
            return total + extra

        ordered = sorted(
            [f for f in fragments if f['index'] in pos_by_index],
            key=lambda f: pos_by_index[f['index']],
        )

        runs: List[List[Dict]] = []
        current: List[Dict] = []
        for f in ordered:
            if current:
                prev = current[-1]
                contiguous = pos_by_index[f['index']] == pos_by_index[prev['index']] + 1
                same_speaker = speaker_key(f) == speaker_key(prev)
                if not (contiguous and same_speaker):
                    runs.append(current)
                    current = []
            current.append(f)
        if current:
            runs.append(current)

        result: List[List[Dict]] = []
        for run in runs:
            groups: List[Tuple[List[Dict], int]] = []
            i = 0
            n = len(run)
            while i < n:
                group = [run[i]]
                total = text_len(run[i])
                i += 1
                while i < n and total < min_len:
                    candidate = joined_len(total, text_len(run[i]))
                    if candidate > max_len:
                        break
                    group.append(run[i])
                    total = candidate
                    i += 1
                groups.append((group, total))

            merged_groups: List[Tuple[List[Dict], int]] = []
            for group, total in groups:
                if merged_groups and total < min_len:
                    prev_group, prev_total = merged_groups[-1]
                    candidate = joined_len(prev_total, total)
                    if candidate <= max_len:
                        merged_groups[-1] = (prev_group + group, candidate)
                        continue
                merged_groups.append((group, total))

            for group, _total in merged_groups:
                if len(group) >= 2:
                    result.append(group)

        return result

    def _merge_ebook_fragments(self, frag: Dict):
        pos = next(
            (i for i, f in enumerate(self._ebook_fragments) if f['index'] == frag['index']), -1
        )
        if pos < 0:
            return

        checked_indices: set = set()
        if self._ebook_chapter_item:
            for i in range(self._ebook_chapter_item.childCount()):
                child = self._ebook_chapter_item.child(i)
                if (child.checkState(COL_STATUS) == Qt.CheckState.Checked
                        and not child.isHidden()):
                    idx = child.data(COL_STATUS, Qt.ItemDataRole.UserRole)
                    if idx is not None:
                        checked_indices.add(idx)

        can_merge_next = pos + 1 < len(self._ebook_fragments)
        is_checked = frag['index'] in checked_indices
        checked_count = len(checked_indices)
        can_merge_checked = is_checked and checked_count >= 2
        can_auto_all = len(self._ebook_fragments) > 1
        can_auto_checked = checked_count >= 2

        dlg = QDialog(self)
        dlg.setWindowTitle("Merge fragments")
        dlg.setMinimumWidth(580)
        dlg.setStyleSheet(self.main.styleSheet())
        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)
        lay.setContentsMargins(14, 14, 14, 10)

        msg = QLabel(f"Fragment #{frag['index'] + 1}:  \"{frag.get('text', '')[:70]}\"")
        msg.setWordWrap(True)
        msg.setStyleSheet(f"color:{C['text']};font-size:12px;")
        lay.addWidget(msg)

        hint = QLabel(
            "Available audio will be concatenated in order. Fragments without audio are skipped.\n"
            "Orphan audio files are deleted automatically."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{C['text3']};font-size:10px;font-style:italic;")
        lay.addWidget(hint)

        chk_auto = QCheckBox("Merge small fragments by length (better TTS quality)")
        chk_auto.setChecked(False)
        lay.addWidget(chk_auto)

        len_widget = QWidget()
        len_lay = QVBoxLayout(len_widget)
        len_lay.setContentsMargins(20, 0, 0, 0)
        len_lay.setSpacing(6)

        len_row = QHBoxLayout()
        len_row.setSpacing(8)
        lbl_min = QLabel("Minimum length:")
        spin_min = QSpinBox()
        spin_min.setRange(1, 100000)
        spin_min.setValue(100)
        spin_min.setSuffix(" chars")
        lbl_max = QLabel("Maximum length:")
        spin_max = QSpinBox()
        spin_max.setRange(1, 100000)
        spin_max.setValue(250)
        spin_max.setSuffix(" chars")
        spin_max.setMinimum(spin_min.value())
        spin_min.valueChanged.connect(lambda v: spin_max.setMinimum(v))
        len_row.addWidget(lbl_min)
        len_row.addWidget(spin_min)
        len_row.addSpacing(12)
        len_row.addWidget(lbl_max)
        len_row.addWidget(spin_max)
        len_row.addStretch()
        len_lay.addLayout(len_row)

        auto_hint = QLabel(
            "Neighbouring fragments of the same speaker are joined until the minimum length "
            "is reached, never exceeding the maximum. Fragments already at least as long as "
            "the minimum are left untouched."
        )
        auto_hint.setWordWrap(True)
        auto_hint.setStyleSheet(f"color:{C['text3']};font-size:10px;font-style:italic;")
        len_lay.addWidget(auto_hint)
        len_widget.setVisible(False)
        lay.addWidget(len_widget)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_next = QPushButton("Merge with next fragment")
        btn_checked = QPushButton(f"Merge all checked  ({checked_count})")
        btn_cancel = QPushButton("Cancel")

        btn_next.setStyleSheet(_btn(C["accent"]))
        btn_checked.setStyleSheet(_btn(C["accent"]))

        def refresh_state():
            auto = chk_auto.isChecked()
            len_widget.setVisible(auto)
            if auto:
                btn_next.setText("Auto-merge all fragments")
                btn_checked.setText(f"Auto-merge checked  ({checked_count})")
                btn_next.setEnabled(can_auto_all and not self._is_running)
                btn_checked.setEnabled(can_auto_checked and not self._is_running)
            else:
                btn_next.setText("Merge with next fragment")
                btn_checked.setText(f"Merge all checked  ({checked_count})")
                btn_next.setEnabled(can_merge_next and not self._is_running)
                btn_checked.setEnabled(can_merge_checked and not self._is_running)
            dlg.adjustSize()

        chk_auto.toggled.connect(lambda _checked: refresh_state())
        refresh_state()

        result = {"action": None, "auto": False, "min": 0, "max": 0}

        def choose(action: str):
            result.update({
                "action": action,
                "auto": chk_auto.isChecked(),
                "min": spin_min.value(),
                "max": spin_max.value(),
            })
            dlg.accept()

        btn_next.clicked.connect(lambda: choose("next"))
        btn_checked.clicked.connect(lambda: choose("checked"))
        btn_cancel.clicked.connect(dlg.reject)

        btn_row.addWidget(btn_next)
        btn_row.addWidget(btn_checked)
        btn_row.addStretch()
        btn_row.addWidget(btn_cancel)
        lay.addLayout(btn_row)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        if result["auto"]:
            if result["max"] < result["min"]:
                return
            if result["action"] == "next" and can_auto_all:
                scope = list(self._ebook_fragments)
            elif result["action"] == "checked" and can_auto_checked:
                scope = [f for f in self._ebook_fragments if f['index'] in checked_indices]
            else:
                return

            groups = self._plan_ebook_length_merge(scope, result["min"], result["max"])
            if not groups:
                QMessageBox.information(
                    self,
                    "Merge fragments",
                    "No fragments could be merged with the given length limits.",
                )
                return
            self._do_merge_ebook_fragments(groups)
            return

        if result["action"] == "next" and can_merge_next:
            to_merge = [frag, self._ebook_fragments[pos + 1]]
        elif result["action"] == "checked" and can_merge_checked:
            to_merge = sorted(
                [f for f in self._ebook_fragments if f['index'] in checked_indices],
                key=lambda f: f['index'],
            )
        else:
            return

        if len(to_merge) < 2:
            return

        self._do_merge_ebook_fragments([to_merge])

    def _do_merge_ebook_fragments(self, groups: List[List[Dict]]):
        groups = [g for g in groups if len(g) >= 2]
        if not groups:
            return

        try:
            srt_tab = getattr(self.main, 'srt_tab', None)
            if srt_tab is not None and hasattr(srt_tab, '_release_audio_file_locks'):
                srt_tab._release_audio_file_locks()
        except Exception:
            pass
        QApplication.processEvents()

        before = self._undo_begin(True)

        self.main._stop_play()

        pos_by_index = {f['index']: i for i, f in enumerate(self._ebook_fragments)}

        import torch
        import torchaudio.functional as TAF

        indices_to_remove: Set[int] = set()
        merged_by_first_index: Dict[int, Dict] = {}
        all_fragments: List[Dict] = []
        any_waiting = False

        for group in groups:
            ordered = sorted(group, key=lambda f: pos_by_index.get(f['index'], 0))
            all_fragments.extend(ordered)

            combined_text = " ".join(
                f.get('text', '').strip() for f in ordered if f.get('text', '').strip()
            )
            speaker = ordered[0].get('speaker', '')
            target_sr = _enhanced_fragments_sample_rate(ordered) or 44100
            enhanced_parts = [f for f in ordered if f.get('audio_enhanced')]

            parts: List[np.ndarray] = []
            loaded_count = 0
            for df in ordered:
                ap = df.get('output_path', '')
                if df.get('status') == 'done' and ap and os.path.exists(ap):
                    try:
                        audio, sr = sf.read(ap, dtype='float32')
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        if sr != target_sr:
                            t = torch.from_numpy(audio).unsqueeze(0)
                            t = TAF.resample(t, sr, target_sr)
                            audio = t.squeeze(0).numpy()
                        parts.append(audio.astype(np.float32))
                        loaded_count += 1
                    except Exception as e:
                        logger.warning(f"Ebook merge: cannot load {ap}: {e}")

            merged_audio_path: Optional[str] = None
            merged_status = 'waiting'

            if parts and loaded_count == len(ordered):
                try:
                    os.makedirs(self._ebook_output_dir, exist_ok=True)
                    stamp = time.time_ns()
                    tmp_path = os.path.join(self._ebook_output_dir, f"__merge_tmp_{stamp}.wav")
                    while os.path.exists(tmp_path):
                        stamp += 1
                        tmp_path = os.path.join(self._ebook_output_dir, f"__merge_tmp_{stamp}.wav")
                    combined = np.concatenate(parts)
                    sf.write(tmp_path, combined, target_sr, subtype='PCM_16')
                    merged_audio_path = tmp_path
                    merged_status = 'done'
                except Exception as e:
                    logger.warning(f"Ebook merge audio write failed: {e}")

            if merged_status != 'done':
                any_waiting = True

            merged_frag: Dict = {
                'index': 0,
                'text': combined_text,
                'speaker': speaker,
                'status': merged_status,
                'output_path': merged_audio_path,
                'error_msg': None,
            }
            if merged_status == 'done' and enhanced_parts:
                merged_frag['audio_enhanced'] = True
                merged_frag['audio_enhancement_model'] = enhanced_parts[0].get('audio_enhancement_model')

            group_indices = {f['index'] for f in ordered}
            indices_to_remove |= group_indices
            first_index = min(group_indices, key=lambda i: pos_by_index.get(i, 0))
            merged_by_first_index[first_index] = merged_frag

        kept_paths = {
            os.path.normcase(os.path.abspath(f['output_path']))
            for f in self._ebook_fragments
            if f['index'] not in indices_to_remove and f.get('output_path')
        }

        for f in all_fragments:
            p = f.get('output_path', '')
            if p and os.path.exists(p):
                try:
                    self._file_watcher.removePath(p)
                except Exception:
                    pass
                if os.path.normcase(os.path.abspath(p)) in kept_paths:
                    continue
                try:
                    os.remove(p)
                except Exception as e:
                    logger.warning(f"Could not delete orphan audio {p}: {e}")

        new_fragments: List[Dict] = []
        for f in self._ebook_fragments:
            if f['index'] in indices_to_remove:
                replacement = merged_by_first_index.get(f['index'])
                if replacement is not None:
                    new_fragments.append(replacement)
                continue
            new_fragments.append(f)

        self._ebook_fragments = new_fragments

        for i, f in enumerate(self._ebook_fragments):
            f['index'] = i

        self._rename_ebook_outputs_to_match_order()

        for mf in merged_by_first_index.values():
            final_path = mf.get('output_path')
            if final_path and os.path.exists(final_path):
                try:
                    self._file_watcher.addPath(final_path)
                except Exception:
                    pass

        if self.main._current_fragment_idx in indices_to_remove:
            self.main._current_fragment_idx = None
            self.main._audio_data = None
            if hasattr(self.main, '_wave_out'):
                self.main._wave_out.clear()
            self.main._play_btn.setEnabled(False)
            self.main._stop_btn.setEnabled(False)
            self.main._time_lbl.setText("0:00 / 0:00")

        self._populate_ebook_tree()
        self.main._update_action_buttons()
        self._update_preview_btn_state()

        total_merged = len(all_fragments)
        if len(groups) == 1:
            undo_label = f"merge of {total_merged} fragments"
            status_text = f"Merged {total_merged} ebook fragments into one."
        else:
            undo_label = f"auto-merge of {total_merged} fragments into {len(groups)}"
            status_text = f"Merged {total_merged} ebook fragments into {len(groups)}."

        self._undo_commit(undo_label, before)

        self.main._set_status(
            status_text + ("  Re-synthesis required." if any_waiting else ""),
            C["accent"],
        )

    # ------------------------------------------------------------------
    # Audiobook Export / Preview
    # ------------------------------------------------------------------

    def _build_audiobook_section(self):
        """Build the Audiobook export UI section."""
        hint = QLabel(
            "Concatenates all synthesized fragments into a single audiobook file."
        )
        hint.setStyleSheet(f"color:{C['text3']};font-size:10px;")
        hint.setWordWrap(True)
        self.main._audiobook_section.add_widget(hint)

        out_row = QHBoxLayout()
        out_row.setSpacing(6)
        out_lbl = QLabel("Output:")
        out_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        out_lbl.setFixedWidth(46)
        self._audiobook_output_edit = QLineEdit(self._ebook_output_dir)
        self._audiobook_output_edit.setFixedHeight(26)
        self._audiobook_output_edit.textChanged.connect(
            lambda t: setattr(self, "_ebook_output_dir", t)
        )
        btn_browse_ab = QPushButton("…")
        btn_browse_ab.setFixedSize(28, 26)
        btn_browse_ab.clicked.connect(self._browse_audiobook_output)
        out_row.addWidget(out_lbl)
        out_row.addWidget(self._audiobook_output_edit)
        out_row.addWidget(btn_browse_ab)
        self.main._audiobook_section.add_layout(out_row)

        opt_row = QHBoxLayout()
        opt_row.setSpacing(8)
        sil_lbl = QLabel("Silence between fragments (ms):")
        sil_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        self._audiobook_silence_spin = QSpinBox()
        self._audiobook_silence_spin.setRange(0, 5000)
        self._audiobook_silence_spin.setValue(500)
        self._audiobook_silence_spin.setSingleStep(100)
        self._audiobook_silence_spin.setMinimumWidth(90)
        opt_row.addWidget(sil_lbl)
        opt_row.addWidget(self._audiobook_silence_spin)
        opt_row.addStretch()
        self.main._audiobook_section.add_layout(opt_row)

        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(8)
        fmt_lbl = QLabel("Format:")
        fmt_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        self._audiobook_fmt_combo = QComboBox()
        self._audiobook_fmt_combo.addItem("WAV", "wav")
        self._audiobook_fmt_combo.addItem("MP3  (requires ffmpeg)", "mp3")
        self._audiobook_fmt_combo.addItem("FLAC", "flac")
        self._audiobook_fmt_combo.addItem("OGG  (requires ffmpeg)", "ogg")
        self._audiobook_fmt_combo.addItem("OPUS  (requires ffmpeg)", "opus")
        fmt_row.addWidget(fmt_lbl)
        fmt_row.addWidget(self._audiobook_fmt_combo)
        fmt_row.addStretch()
        self.main._audiobook_section.add_layout(fmt_row)

        self._audiobook_norm_check = QCheckBox("Normalize audio")
        self._audiobook_norm_check.setToolTip(
            "Each fragment is peak-normalized, then the final file is loudness-normalized "
            "with ffmpeg (peak normalization if ffmpeg is not available)."
        )
        self.main._audiobook_section.add_widget(self._audiobook_norm_check)

        exp_row = QHBoxLayout()
        self._audiobook_export_btn = QPushButton("🎧  Export audiobook")
        self._audiobook_export_btn.setStyleSheet(_btn(C["accent"]))
        self._audiobook_export_btn.clicked.connect(self._export_audiobook)
        exp_row.addWidget(self._audiobook_export_btn)
        self._audiobook_subtitles_btn = QPushButton("📝  Export subtitles")
        self._audiobook_subtitles_btn.setStyleSheet(_btn(C["accent"]))
        self._audiobook_subtitles_btn.clicked.connect(self._export_subtitles)
        exp_row.addWidget(self._audiobook_subtitles_btn)
        self._audiobook_text_btn = QPushButton("📄  Export TXT")
        self._audiobook_text_btn.setStyleSheet(_btn(C["accent"]))
        self._audiobook_text_btn.clicked.connect(self._export_text)
        exp_row.addWidget(self._audiobook_text_btn)
        exp_row.addStretch()
        self.main._audiobook_section.add_layout(exp_row)

        self._audiobook_status_lbl = QLabel("")
        self._audiobook_status_lbl.setStyleSheet(
            f"color:{C['text3']};font-size:10px;font-style:italic;"
        )
        self.main._audiobook_section.add_widget(self._audiobook_status_lbl)

    def _browse_audiobook_output(self):
        d = QFileDialog.getExistingDirectory(
            self.main, "Select output folder",
            _get_last_dir("output", str(OUTPUTS_DIR))
        )
        if d:
            _set_last_dir("output", d)
            self._audiobook_output_edit.setText(d)
            self._ebook_output_dir = d

    def _export_audiobook(self):
        if not self._ebook_fragments:
            QMessageBox.warning(self.main, "No ebook loaded", "Load an EPUB or TXT first.")
            return

        done_frags = [
            f for f in self._ebook_fragments
            if f.get('status') == 'done'
            and f.get('output_path')
            and os.path.exists(f.get('output_path', ''))
        ]
        if not done_frags:
            QMessageBox.warning(self.main, "No audio", "No fragments have been synthesized yet.")
            return

        done_frags = sorted(done_frags, key=lambda f: f['index'])

        fmt = (
            self._audiobook_fmt_combo.currentData()
            if self._audiobook_fmt_combo is not None
            else "wav"
        )
        fmt = fmt or "wav"

        silence_ms = (
            self._audiobook_silence_spin.value()
            if self._audiobook_silence_spin is not None
            else 500
        )

        normalize = (
            self._audiobook_norm_check is not None
            and self._audiobook_norm_check.isChecked()
        )

        base_name = Path(self._epub_path).stem if self._epub_path else "audiobook"
        default_path = str(
            Path(_get_last_dir("output", self._ebook_output_dir)) / f"{base_name}.{fmt}"
        )

        path, _ = QFileDialog.getSaveFileName(
            self.main,
            "Save audiobook",
            default_path,
            f"Audio {fmt.upper()} (*.{fmt});;All files (*)",
        )
        if not path:
            return
        if not path.lower().endswith(f".{fmt}"):
            path += f".{fmt}"

        _set_last_dir("output", path)

        self.main._set_status("Exporting audiobook...")
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)

        try:
            all_audio = []
            sr = _enhanced_fragments_sample_rate(done_frags) or 44100
            import torch
            import torchaudio.functional as TAF
            for i, frag in enumerate(done_frags):
                audio, frag_sr = sf.read(frag['output_path'], dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if frag_sr != sr:
                    audio = np.ascontiguousarray(
                        TAF.resample(
                            torch.from_numpy(audio), frag_sr, sr
                        ).numpy(),
                        dtype=np.float32,
                    )

                if normalize:
                    audio = _peak_normalize(audio)

                pre_arr, post_arr = self._ebook_fragment_silence_arrays(frag, audio, sr)
                if len(pre_arr):
                    all_audio.append(pre_arr)
                all_audio.append(audio)
                if len(post_arr):
                    all_audio.append(post_arr)

                if i < len(done_frags) - 1 and silence_ms > 0:
                    silence = np.zeros(int(sr * silence_ms / 1000), dtype=np.float32)
                    all_audio.append(silence)

            full_audio = np.concatenate(all_audio)

            if normalize and (fmt in ("wav", "flac") or not self.main._ffmpeg_ok):
                full_audio = _normalize_final(full_audio, sr, self.main._ffmpeg_ok)

            if fmt == "wav":
                sf.write(path, full_audio, sr, subtype="PCM_16")
            elif fmt == "flac":
                sf.write(path, full_audio, sr, format="FLAC", subtype="PCM_16")
            elif not self.main._ffmpeg_ok:
                path = os.path.splitext(path)[0] + ".wav"
                sf.write(path, full_audio, sr, subtype="PCM_16")
            else:
                codec_args = {
                    "mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
                    "ogg": ["-c:a", "libvorbis", "-q:a", "5"],
                    "opus": ["-c:a", "libopus", "-b:a", "96k"],
                }.get(fmt, [])
                af_args = (
                    ["-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,aresample={sr}"]
                    if normalize else []
                )
                tmp_wav = tempfile.mktemp(suffix=".wav")
                try:
                    sf.write(tmp_wav, full_audio, sr, subtype="PCM_16")
                    result = subprocess.run(
                        ["ffmpeg", "-y", "-i", tmp_wav, *af_args, *codec_args, path],
                        capture_output=True,
                        timeout=600,
                    )
                    if result.returncode != 0:
                        err_tail = result.stderr.decode(errors="replace").strip()[-500:]
                        raise RuntimeError(f"ffmpeg failed to encode {fmt.upper()}: {err_tail}")
                finally:
                    try:
                        os.unlink(tmp_wav)
                    except Exception:
                        pass

            self._progress.setVisible(False)
            self.main._set_status(f"Audiobook saved: {path}", C["success"])

            reply = QMessageBox.information(
                self.main, "Export complete",
                f"Audiobook saved successfully:\n{path}\n\nOpen output folder?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                _open_file(os.path.dirname(path))

        except Exception:
            self._progress.setVisible(False)
            self.main._on_error("Audiobook export error", traceback.format_exc())

    def _export_subtitles(self):
        if not self._ebook_fragments:
            QMessageBox.warning(self.main, "No ebook loaded", "Load an EPUB or TXT first.")
            return

        done_frags = [
            f for f in self._ebook_fragments
            if f.get('status') == 'done'
            and f.get('output_path')
            and os.path.exists(f.get('output_path', ''))
        ]
        if not done_frags:
            QMessageBox.warning(self.main, "No audio", "No fragments have been synthesized yet.")
            return

        done_frags = sorted(done_frags, key=lambda f: f['index'])

        silence_ms = (
            self._audiobook_silence_spin.value()
            if self._audiobook_silence_spin is not None
            else 500
        )

        base_name = Path(self._epub_path).stem if self._epub_path else "audiobook"
        default_path = str(
            Path(_get_last_dir("output", self._ebook_output_dir)) / f"{base_name}.srt"
        )

        path, _ = QFileDialog.getSaveFileName(
            self.main,
            "Save subtitles",
            default_path,
            "SubRip subtitles (*.srt);;All files (*)",
        )
        if not path:
            return
        if not path.lower().endswith(".srt"):
            path += ".srt"

        _set_last_dir("output", path)

        try:
            entries = []
            cursor_ms = 0.0
            for i, frag in enumerate(done_frags):
                dur = _get_wav_duration(frag.get('output_path', ''))
                dur_ms = int(round(dur * 1000)) if dur is not None else 0
                pre_ms = int(frag.get('pre_silence_ms') or 0)
                target_ms = frag.get('target_duration_ms')
                extra_ms = 0
                if target_ms and target_ms > dur_ms:
                    extra_ms = int(target_ms) - dur_ms

                start_ms = cursor_ms + pre_ms
                end_ms = start_ms + dur_ms
                entries.append((frag.get('text', '').strip(), start_ms, end_ms))

                cursor_ms = end_ms + extra_ms
                if i < len(done_frags) - 1 and silence_ms > 0:
                    cursor_ms += silence_ms

            lines = []
            for i, (text, start_ms, end_ms) in enumerate(entries, start=1):
                lines.append(str(i))
                lines.append(
                    f"{self._ms_to_srt_timestamp(start_ms)} --> {self._ms_to_srt_timestamp(end_ms)}"
                )
                lines.append(text if text else " ")
                lines.append("")

            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines))

            self.main._set_status(f"Subtitles saved: {path}", C["success"])

            reply = QMessageBox.information(
                self.main, "Export complete",
                f"Subtitles saved successfully:\n{path}\n\nOpen output folder?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                _open_file(os.path.dirname(path))

        except Exception:
            self.main._on_error("Subtitles export error", traceback.format_exc())

    def _export_text(self):
        if not self._ebook_fragments:
            QMessageBox.warning(self.main, "No ebook loaded", "Load an EPUB or TXT first.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Export TXT")
        dlg.setStyleSheet(self.main.styleSheet())
        dlg.resize(480, 0)
        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)
        lay.setContentsMargins(16, 16, 16, 12)
        title_lbl = QLabel("Speaker tags in the exported file")
        title_lbl.setStyleSheet(f"color:{C['text']};font-size:13px;font-weight:bold;")
        lay.addWidget(title_lbl)
        rb_speakers = QRadioButton("Include speaker tags:   [Speaker]text")
        rb_plain = QRadioButton("No speaker tags:   one fragment per line")
        remembered = bool(getattr(self, '_txt_export_with_speakers', True))
        rb_speakers.setChecked(remembered)
        rb_plain.setChecked(not remembered)
        rb_speakers.setStyleSheet(f"color:{C['text']};font-size:12px;")
        rb_plain.setStyleSheet(f"color:{C['text']};font-size:12px;")
        lay.addWidget(rb_speakers)
        lay.addWidget(rb_plain)
        time_chk = QCheckBox("Include time:   [start][end] before each fragment")
        time_chk.setChecked(bool(getattr(self, '_txt_export_with_time', False)))
        time_chk.setStyleSheet(f"color:{C['text']};font-size:12px;")
        time_chk.setToolTip(
            "Start and end times (in 1/100 s) are calculated from the synthesized audio,\n"
            "including the silence between fragments and the per-fragment extra silence.\n"
            "Only synthesized fragments are exported in this mode."
        )
        lay.addWidget(time_chk)
        hint_lbl = QLabel(
            "Without time, the file can be loaded again with 'Load Ebook'.\n"
            "The first line is a format header. Keep it in the file, otherwise the text\n"
            "is split into sentences again instead of restoring the exported fragments.\n"
            "With time, only synthesized fragments are exported, the header is\n"
            "#TTS-TXT VIDEO v1 and the file can be loaded with 'Load File' in the SRT tab."
        )
        hint_lbl.setWordWrap(True)
        hint_lbl.setStyleSheet(f"color:{C['text3']};font-size:10px;font-style:italic;")
        lay.addWidget(hint_lbl)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        with_speakers = rb_speakers.isChecked()
        with_time = time_chk.isChecked()
        self._txt_export_with_speakers = with_speakers
        self._txt_export_with_time = with_time
        frags = sorted(self._ebook_fragments, key=lambda f: f['index'])
        if with_time:
            frags = [
                f for f in frags
                if f.get('status') == 'done'
                and f.get('output_path')
                and os.path.exists(f.get('output_path', ''))
            ]
            if not frags:
                QMessageBox.warning(self.main, "No audio", "No fragments have been synthesized yet.")
                return
        silence_ms = (
            self._audiobook_silence_spin.value()
            if self._audiobook_silence_spin is not None
            else 500
        )
        fallback_speaker = "Person 0"
        if with_speakers:
            used_speakers = {
                str(f.get('speaker') or '').strip().casefold()
                for f in self._ebook_fragments
            }
            used_speakers.discard("")
            fallback_idx = 0
            while f"person {fallback_idx}" in used_speakers:
                fallback_idx += 1
            fallback_speaker = f"Person {fallback_idx}"
        lines = []
        cursor_ms = 0
        for pos, frag in enumerate(frags):
            start_cs = 0
            end_cs = 0
            if with_time:
                dur = _get_wav_duration(frag.get('output_path', ''))
                dur_ms = int(round(dur * 1000)) if dur is not None else 0
                pre_ms = int(frag.get('pre_silence_ms') or 0)
                target_ms = frag.get('target_duration_ms')
                extra_ms = 0
                if target_ms and target_ms > dur_ms:
                    extra_ms = int(target_ms) - dur_ms
                start_ms = cursor_ms + pre_ms
                end_ms = start_ms + dur_ms
                cursor_ms = end_ms + extra_ms
                if pos < len(frags) - 1 and silence_ms > 0:
                    cursor_ms += silence_ms
                start_cs = int(round(start_ms / 10.0))
                end_cs = max(start_cs + 1, int(round(end_ms / 10.0)))
            parts = [
                (frag.get('prefix') or '').strip(),
                (frag.get('text') or '').strip(),
                (frag.get('suffix') or '').strip(),
            ]
            text = " ".join(" ".join(p for p in parts if p).split())
            if not text:
                continue
            time_tag = f"[{start_cs}][{end_cs}]" if with_time else ""
            if with_speakers:
                speaker = str(frag.get('speaker') or '').strip() or fallback_speaker
                speaker = " ".join(speaker.replace("[", "(").replace("]", ")").split())
                lines.append(f"{time_tag}[{speaker}]{text}")
            else:
                lines.append(f"{time_tag}{text}")
        if not lines:
            QMessageBox.warning(self.main, "No text", "There is no text to export.")
            return
        header = "#TTS-TXT VIDEO v1" if with_time else "#TTS-TXT EBOOK v1"
        base_name = Path(self._epub_path).stem if self._epub_path else "audiobook"
        default_path = str(
            Path(_get_last_dir("output", self._ebook_output_dir)) / f"{base_name}.txt"
        )
        path, _ = QFileDialog.getSaveFileName(
            self.main,
            "Save text",
            default_path,
            "Text files (*.txt);;All files (*)",
        )
        if not path:
            return
        if not path.lower().endswith(".txt"):
            path += ".txt"
        _set_last_dir("output", path)
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join([header] + lines) + "\n")
            self.main._set_status(f"Text saved: {path}", C["success"])
            reply = QMessageBox.information(
                self.main, "Export complete",
                f"Text saved successfully:\n{path}\n\nOpen output folder?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                _open_file(os.path.dirname(path))
        except Exception:
            self.main._on_error("Text export error", traceback.format_exc())

    def _ms_to_srt_timestamp(self, ms: float) -> str:
        total_ms = max(0, int(round(ms)))
        hours, rem = divmod(total_ms, 3600000)
        minutes, rem = divmod(rem, 60000)
        seconds, millis = divmod(rem, 1000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"

    def _get_preview_range(self) -> Tuple[int, int]:
        if getattr(self, '_preview_from_spin', None) is None or getattr(self, '_preview_to_spin', None) is None:
            return 0, -1
        a = self._preview_from_spin.value() - 1
        b = self._preview_to_spin.value() - 1
        return (a, b) if a <= b else (b, a)

    def _close_preview_waveform(self):
        self._disconnect_preview_signals()
        self._clear_preview_highlight()
        self._preview_timeline = []
        self._preview_starts = []
        if getattr(self, '_preview_wave_active', False):
            try:
                self.main._ebook_preview_player.clear()
            except Exception as e:
                logger.warning(f"Closing preview waveform failed: {e}")
        self._preview_wave_active = False
        if getattr(self, '_preview_close_btn', None) is not None:
            self._preview_close_btn.setVisible(False)
        self.main._set_status("Preview closed.")

    def _preview_selected_fragments(self):
        if not self._ebook_fragments:
            return

        lo, hi = self._get_preview_range()
        range_frags = [f for f in self._ebook_fragments if lo <= f['index'] <= hi]
        done_frags = [
            f for f in range_frags
            if f.get('status') == 'done'
            and f.get('output_path')
            and os.path.exists(f['output_path'])
        ]
        done_frags.sort(key=lambda f: f['index'])

        if not done_frags:
            QMessageBox.warning(
                self.main, "Nothing to preview",
                "No synthesized fragments in the selected range. Run synthesis first."
            )
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("Preview selected fragments")
        dlg.resize(380, 150)
        dlg.setStyleSheet(self.main.styleSheet())
        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)
        lay.setContentsMargins(14, 14, 14, 10)

        skipped = len(range_frags) - len(done_frags)
        info_txt = (
            f"Stitch and preview {len(done_frags)} synthesized fragment(s) "
            f"(#{lo + 1} – #{hi + 1})."
        )
        if skipped > 0:
            info_txt += f" {skipped} not synthesized fragment(s) will be skipped."
        info = QLabel(info_txt)
        info.setWordWrap(True)
        info.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        lay.addWidget(info)

        norm_chk = QCheckBox("Normalize audio")
        norm_init = (
            self._audiobook_norm_check.isChecked()
            if self._audiobook_norm_check is not None
            else False
        )
        norm_chk.setChecked(norm_init)
        lay.addWidget(norm_chk)

        sil_row = QHBoxLayout()
        sil_lbl = QLabel("Global silence between fragments (ms):")
        sil_lbl.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        sil_spin = QSpinBox()
        sil_spin.setRange(0, 5000)
        sil_spin.setSingleStep(100)
        sil_spin.setFixedWidth(90)
        sil_spin.setValue(
            self._audiobook_silence_spin.value()
            if self._audiobook_silence_spin is not None
            else 500
        )
        sil_row.addWidget(sil_lbl)
        sil_row.addWidget(sil_spin)
        sil_row.addStretch()
        lay.addLayout(sil_row)

        hint = QLabel("Per-fragment extra silence (set via 'Edit duration') is applied additionally.")
        hint.setStyleSheet(f"color:{C['text3']};font-size:10px;font-style:italic;")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        normalize = norm_chk.isChecked()
        silence_ms = sil_spin.value()

        self.main._set_status("Building preview…")
        QApplication.processEvents()

        built = self._build_preview_audio(done_frags, normalize, silence_ms)
        if built is None:
            QMessageBox.warning(self.main, "Preview failed", "Could not load any audio fragments.")
            return
        combined, target_sr, timeline = built

        if not self._load_preview_audio(combined, target_sr, timeline):
            return

        dur = len(combined) / target_sr
        self.main._set_status(
            f"Preview ready — {len(done_frags)} fragments | {_fmt(dur)}", C["success"]
        )

    def _build_preview_audio(
            self, done_frags: List[Dict], normalize: bool, silence_ms: int
    ) -> Optional[Tuple[np.ndarray, int, List[Tuple[int, int, int]]]]:
        target_sr = _enhanced_fragments_sample_rate(done_frags)
        if target_sr is None:
            for frag in done_frags:
                try:
                    info_sf = sf.info(frag['output_path'])
                    target_sr = int(info_sf.samplerate)
                    break
                except Exception:
                    pass
        if target_sr is None:
            target_sr = 44100

        silence_samples = int(target_sr * silence_ms / 1000)
        global_silence = np.zeros(silence_samples, dtype=np.float32)

        parts: List[np.ndarray] = []
        timeline_samples: List[Tuple[int, int, int]] = []
        offset = 0
        import torch
        import torchaudio.functional as TAF
        for frag in done_frags:
            try:
                audio, sr = sf.read(frag['output_path'], dtype='float32')
                sr = int(sr)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                audio = np.ascontiguousarray(audio, dtype=np.float32)
                if sr != target_sr:
                    tensor = torch.from_numpy(audio).unsqueeze(0)
                    tensor = TAF.resample(tensor, sr, target_sr)
                    audio = np.ascontiguousarray(tensor.squeeze(0).numpy(), dtype=np.float32)

                if normalize:
                    audio = _peak_normalize(audio)

                pre_arr, post_arr = self._ebook_fragment_silence_arrays(frag, audio, target_sr)
                frag_parts: List[np.ndarray] = []
                if len(pre_arr):
                    frag_parts.append(pre_arr)
                frag_parts.append(audio)
                if len(post_arr):
                    frag_parts.append(post_arr)
                if silence_ms > 0:
                    frag_parts.append(global_silence.copy())

                frag_len = sum(len(p) for p in frag_parts)
                parts.extend(frag_parts)
                timeline_samples.append((offset, offset + frag_len, int(frag['index'])))
                offset += frag_len
            except Exception as e:
                logger.warning(f"Preview: skipping fragment {frag['index']}: {e}")

        if not parts:
            return None

        combined = np.concatenate(parts).astype(np.float32)
        built_len = len(combined)

        if normalize:
            combined = _normalize_final(combined, target_sr, self.main._ffmpeg_ok)

        scale = (len(combined) / built_len) if built_len > 0 else 1.0
        timeline: List[Tuple[int, int, int]] = [
            (
                int(round(s * scale * 1000.0 / target_sr)),
                int(round(e * scale * 1000.0 / target_sr)),
                i,
            )
            for s, e, i in timeline_samples
        ]
        return combined, target_sr, timeline

    def _load_preview_audio(
            self, combined: np.ndarray, target_sr: int,
            timeline: List[Tuple[int, int, int]]
    ) -> bool:
        self._disconnect_preview_signals()
        self._clear_preview_highlight()
        self._preview_timeline = []
        self._preview_starts = []

        preview_wav = tempfile.mktemp(suffix="_ebook_preview.wav")
        try:
            sf.write(preview_wav, combined, target_sr, subtype="PCM_16")
            self.main._ebook_preview_player.load(preview_wav)
        except Exception as e:
            logger.warning(f"Preview waveform load failed: {e}")
            QMessageBox.warning(self.main, "Preview failed", f"Could not load preview waveform:\n{e}")
            return False
        finally:
            try:
                if os.path.exists(preview_wav):
                    os.remove(preview_wav)
            except Exception:
                pass

        self._preview_wave_active = True
        self._preview_timeline = timeline
        self._preview_starts = [t[0] for t in timeline]
        self._connect_preview_signals()
        if getattr(self, '_preview_close_btn', None) is not None:
            self._preview_close_btn.setVisible(True)
        return True

    def _connect_preview_signals(self):
        if getattr(self, '_preview_signal_connected', False):
            return
        self.main._ebook_preview_player.position_updated.connect(self._on_preview_position)
        self._preview_signal_connected = True

    def _disconnect_preview_signals(self):
        if not getattr(self, '_preview_signal_connected', False):
            return
        try:
            self.main._ebook_preview_player.position_updated.disconnect(self._on_preview_position)
        except (TypeError, RuntimeError):
            pass
        self._preview_signal_connected = False

    def _on_preview_position(self, pos_s: float):
        if not getattr(self, '_preview_wave_active', False):
            return
        player = self.main._ebook_preview_player
        if pos_s <= 0.0 and not player.is_playing():
            self._clear_preview_highlight()
            return
        idx = self._find_preview_fragment_at(int(pos_s * 1000))
        if idx is None:
            return
        self._set_preview_highlight(
            idx, scroll=not getattr(self, '_preview_seek_from_tree', False)
        )

    def _find_preview_fragment_at(self, pos_ms: int) -> Optional[int]:
        timeline = getattr(self, '_preview_timeline', None)
        starts = getattr(self, '_preview_starts', None)
        if not timeline or not starts:
            return None
        pos = bisect.bisect_right(starts, pos_ms) - 1
        if pos < 0:
            return None
        return timeline[pos][2]

    def _seek_preview_to_fragment(self, idx: int):
        if not getattr(self, '_preview_wave_active', False):
            return
        player = self.main._ebook_preview_player
        for start_ms, end_ms, i in getattr(self, '_preview_timeline', []):
            if i == idx:
                self._preview_seek_from_tree = True
                try:
                    player.seek_seconds(start_ms / 1000.0)
                finally:
                    self._preview_seek_from_tree = False
                self._set_preview_highlight(idx, scroll=False)
                return

    def _set_preview_highlight(self, idx: int, scroll: bool = True):
        item = self._ebook_frag_items.get(idx)
        if item is None:
            return
        prev = getattr(self, '_preview_hl_item', None)
        if prev is item:
            return
        color = QColor(C["accent"])
        color.setAlpha(80)
        brush = QBrush(color)
        cols = range(self._ebook_tree.columnCount())
        self._ebook_tree.blockSignals(True)
        try:
            if prev is not None:
                try:
                    for col in cols:
                        prev.setBackground(col, QBrush())
                except RuntimeError:
                    pass
            for col in cols:
                item.setBackground(col, brush)
        finally:
            self._ebook_tree.blockSignals(False)
        self._preview_hl_item = item
        if scroll:
            self._ebook_tree.scrollToItem(item, QTreeWidget.ScrollHint.PositionAtCenter)
        frag = self._frag_for_index(idx)
        if frag and self._ebook_preview_text is not None:
            self._ebook_preview_text.setPlainText(frag.get('text', ''))

    def _clear_preview_highlight(self):
        prev = getattr(self, '_preview_hl_item', None)
        self._preview_hl_item = None
        if prev is None or self._ebook_tree is None:
            return
        self._ebook_tree.blockSignals(True)
        try:
            for col in range(self._ebook_tree.columnCount()):
                prev.setBackground(col, QBrush())
        except RuntimeError:
            pass
        finally:
            self._ebook_tree.blockSignals(False)

    def _ebook_fragment_silence_arrays(
            self, frag: Dict, audio: np.ndarray, sr: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        pre_ms = int(frag.get('pre_silence_ms') or 0)
        pre_arr = (
            np.zeros(int(sr * pre_ms / 1000), dtype=np.float32)
            if pre_ms > 0 else np.zeros(0, dtype=np.float32)
        )

        post_arr = np.zeros(0, dtype=np.float32)
        target_ms = frag.get('target_duration_ms')
        if target_ms is not None:
            audio_dur_ms = int(round(len(audio) / sr * 1000))
            extra_ms = max(0, int(target_ms) - audio_dur_ms)
            if extra_ms > 0:
                post_arr = np.zeros(int(sr * extra_ms / 1000), dtype=np.float32)

        return pre_arr, post_arr

    def _update_preview_btn_state(self):
        self._preview_timer.start()

    def _do_update_preview_btn_state(self):
        if self._preview_audiobook_btn is None:
            return

        from_spin = getattr(self, '_preview_from_spin', None)
        to_spin = getattr(self, '_preview_to_spin', None)
        total = len(self._ebook_fragments)
        if from_spin is not None and to_spin is not None:
            if getattr(self, '_preview_range_total', 0) != total:
                self._preview_range_total = total
                top = max(1, total)
                for spin in (from_spin, to_spin):
                    spin.blockSignals(True)
                    spin.setRange(1, top)
                    spin.blockSignals(False)
                from_spin.blockSignals(True)
                to_spin.blockSignals(True)
                from_spin.setValue(1)
                to_spin.setValue(top)
                from_spin.blockSignals(False)
                to_spin.blockSignals(False)

        if not self._ebook_fragments:
            self._preview_audiobook_btn.setEnabled(False)
            return

        lo, hi = self._get_preview_range()
        has_done = any(
            lo <= f['index'] <= hi
            and f.get('status') == 'done'
            and f.get('output_path')
            and os.path.exists(f['output_path'])
            for f in self._ebook_fragments
        )
        self._preview_audiobook_btn.setEnabled(has_done)

    # ------------------------------------------------------------------
    # Session Management (Ebook)
    # ------------------------------------------------------------------

    def _save_ebook_session(self):
        if not self._epub_path:
            return
        user_path = self._user_ebook_session_path()
        if user_path is not None:
            os.makedirs(os.path.dirname(str(user_path)), exist_ok=True)
            default_path = str(user_path)
        else:
            default_path = str(
                Path(_get_last_dir("session", str(OUTPUTS_DIR))) / "ebook_session.json"
            )
        path, _ = QFileDialog.getSaveFileName(
            self.main, "Save ebook session", default_path,
            "JSON (*.json);;All files (*)",
        )
        if not path:
            return
        _set_last_dir("session", path)
        if self._write_manual_ebook_session_to(path):
            self._active_session_path = os.path.abspath(path)
            self.main._set_status(f"Ebook session saved: {path}", C["success"])
        else:
            QMessageBox.critical(
                self.main, "Save error",
                f"Could not write session to:\n{path}\n\n"
                "A manual session cannot be saved into the autosession folder."
            )

    def _load_session(self):
        path, _ = QFileDialog.getOpenFileName(
            self.main, "Load session", _get_last_dir("session", str(OUTPUTS_DIR)),
            "JSON (*.json);;All files (*)",
        )
        if not path:
            return
        _set_last_dir("session", path)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as e:
            QMessageBox.critical(self.main, "Load error", str(e))
            return

        if not isinstance(data, dict) or data.get("session_type") != "ebook":
            QMessageBox.warning(
                self.main, "Wrong session type",
                "This session was saved in the SRT tab and cannot be opened here.\n\n"
                "Use the Load session button in the SRT tab instead."
            )
            return

        self._active_session_path = os.path.abspath(path)
        self.main.undo_manager.clear()
        self._restore_ebook_session_data(data)

    def _session_dirs(self, path: str) -> Tuple[Path, Path]:
        name = getattr(self, '_project_name', None)
        if not name:
            src = Path(path)
            name = src.stem
            if src.suffix.lower() == ".txt":
                name = f"{name}_txt"
        root = Path(OUTPUTS_DIR) / name
        return root / name, root / f"{name}_autosession"

    def _free_project_name(self, source_path: str) -> str:
        src = Path(source_path)
        base = src.stem or "project"
        if src.suffix.lower() == ".txt":
            base = f"{base}_txt"
        name = base
        idx = 0
        while (Path(OUTPUTS_DIR) / name).exists():
            idx += 1
            name = f"{base}_{idx:02d}"
        return name

    def _project_name_from_data(self, data: dict) -> Optional[str]:
        out_dir = str(data.get("ebook_output_dir") or "")
        if not out_dir:
            return None
        try:
            rel = Path(out_dir).resolve().relative_to(Path(OUTPUTS_DIR).resolve())
        except (ValueError, OSError):
            return None
        if not rel.parts:
            return None
        return rel.parts[0]

    def _manual_ebook_session_dir(self) -> Optional[Path]:
        if not self._epub_path:
            return None
        return self._session_dirs(self._epub_path)[0]

    def _auto_ebook_session_dir(self) -> Optional[Path]:
        if not self._epub_path:
            return None
        return self._session_dirs(self._epub_path)[1]

    def _auto_ebook_session_path(self) -> Optional[Path]:
        auto_dir = self._auto_ebook_session_dir()
        if auto_dir is None:
            return None
        return auto_dir / "ebook_autosession.json"

    def _user_ebook_session_path(self) -> Optional[Path]:
        manual_dir = self._manual_ebook_session_dir()
        if manual_dir is None:
            return None
        return manual_dir / "ebook_session.json"

    def _build_ebook_session_data(self) -> dict:
        return self.main._ctx_call(1, self._build_ebook_session_data_inner)

    def _build_ebook_session_data_inner(self) -> dict:
        ref_audio = self.main._drop.file_path
        return {
            "session_type": "ebook",
            "version": 1,
            "epub_path": self._epub_path,
            "ebook_output_dir": self._ebook_output_dir,
            "reference_audio": ref_audio,
            "reference_audio_hash": _ref_audio_hash(ref_audio),
            "reference_text": self.main._ref_text.toPlainText(),
            "generation_params": self.main._get_generation_settings(),
            "audiobook_silence_ms": self._audiobook_silence_spin.value() if self._audiobook_silence_spin is not None else 500,
            "audiobook_format": self._audiobook_fmt_combo.currentData() if self._audiobook_fmt_combo is not None else "wav",
            "fragments": [
                {k: v for k, v in f.items()}
                for f in self._ebook_fragments
            ],
        }

    def _write_ebook_session_to(self, path: str) -> bool:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self._build_ebook_session_data(), fh, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            logger.warning(f"Ebook session write failed: {e}")
            return False

    def _write_manual_ebook_session_to(self, path: str) -> bool:
        def _norm(p: str) -> str:
            return os.path.normcase(os.path.abspath(p))

        try:
            target_dir = os.path.dirname(os.path.abspath(path))
            auto_dir = self._auto_ebook_session_dir()
            if auto_dir is not None and _norm(str(auto_dir)) == _norm(target_dir):
                logger.warning("Manual ebook session cannot be written into the autosession folder")
                return False
            os.makedirs(target_dir, exist_ok=True)

            previous: Set[str] = set()
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        old_data = json.load(fh)
                    path_keys = ("output_path", "audio_enhancement_original_path", "audio_enhancement_previous_path")
                    for old_frag in old_data.get("fragments", []):
                        for path_key in path_keys:
                            old_path = old_frag.get(path_key)
                            if old_path and os.path.dirname(_norm(old_path)) == _norm(target_dir):
                                previous.add(_norm(old_path))
                except Exception:
                    previous = set()

            data = self._build_ebook_session_data()
            mapping: Dict[str, str] = {}
            used: Set[str] = set()
            path_keys = ("output_path", "audio_enhancement_original_path", "audio_enhancement_previous_path")
            for frag in data["fragments"]:
                for path_key in path_keys:
                    src = frag.get(path_key)
                    if not src or not os.path.isfile(src):
                        continue
                    key = _norm(src)
                    if key not in mapping:
                        dst = os.path.join(target_dir, os.path.basename(src))
                        root, ext = os.path.splitext(dst)
                        n = 1
                        while _norm(dst) in used:
                            dst = f"{root}_{n}{ext}"
                            n += 1
                        if _norm(dst) != key:
                            shutil.copy2(src, dst)
                        used.add(_norm(dst))
                        mapping[key] = dst
                    frag[path_key] = mapping[key]
            data["ebook_output_dir"] = target_dir

            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)

            prefix = Path(self._epub_path).stem if self._epub_path else "ebook_fragment"
            audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a"}
            delete_targets: Set[str] = set(previous)
            if prefix:
                try:
                    for entry in os.scandir(target_dir):
                        if not entry.is_file():
                            continue
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext not in audio_exts:
                            continue
                        name = entry.name
                        if (
                            name.startswith(prefix + "_")
                            or name.startswith("__merge_tmp_")
                            or name.startswith("_lektor_track_tmp")
                        ):
                            delete_targets.add(_norm(entry.path))
                except OSError:
                    pass

            for stale in delete_targets - used:
                try:
                    os.remove(stale)
                except OSError:
                    pass
            return True
        except Exception as e:
            logger.warning(f"Manual ebook session write failed: {e}")
            return False

    def _recover_ebook_missing_audio(self, data: dict) -> dict:
        epub_path = data.get("epub_path") or ""
        if not epub_path:
            return data
        def _norm(p: str) -> str:
            return os.path.normcase(os.path.abspath(p))
        stem = Path(epub_path).stem
        manual_dir, auto_dir = self._session_dirs(epub_path)
        candidate_dirs: List[str] = []
        seen: Set[str] = set()
        for raw in (
            str(manual_dir),
            str(auto_dir),
            data.get("ebook_output_dir") or "",
        ):
            if not raw:
                continue
            ad = os.path.abspath(raw)
            if not os.path.isdir(ad):
                continue
            key = _norm(ad)
            if key in seen:
                continue
            seen.add(key)
            candidate_dirs.append(ad)
        if not candidate_dirs:
            return data
        fragments = [dict(f) for f in data.get("fragments", [])]
        changed = False
        for frag in fragments:
            existing = frag.get("output_path")
            if frag.get("audio_enhanced") and (
                not existing or not os.path.isfile(existing) or os.path.getsize(existing) <= 0
            ):
                _clear_audio_enhancement_state(frag)
                changed = True
                existing = frag.get("output_path")
                if existing and os.path.isfile(existing) and os.path.getsize(existing) > 0:
                    frag["status"] = "done"
                    frag["error_msg"] = None
            if existing:
                try:
                    if os.path.isfile(existing) and os.path.getsize(existing) > 0:
                        continue
                except OSError:
                    pass
            idx = frag.get("index")
            if idx is None:
                continue
            try:
                idx_int = int(idx)
            except (TypeError, ValueError):
                continue
            expected_name = f"{stem}_{idx_int + 1:03d}.wav"
            for d in candidate_dirs:
                candidate = os.path.join(d, expected_name)
                try:
                    if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
                        frag["output_path"] = candidate
                        frag["status"] = "done"
                        frag["error_msg"] = None
                        changed = True
                        logger.info(
                            f"Recovered missing ebook audio for fragment #{idx_int + 1}: {candidate}"
                        )
                        break
                except OSError:
                    continue
        if not changed:
            return data
        result = dict(data)
        result["fragments"] = fragments
        return result

    def _relocate_ebook_session_data(self, data: dict) -> dict:
        epub_path = data.get("epub_path") or ""
        if not epub_path:
            return data
        data = self._recover_ebook_missing_audio(data)

        def _norm(p: str) -> str:
            return os.path.normcase(os.path.abspath(p))

        auto_dir = os.path.abspath(str(self._session_dirs(epub_path)[1]))
        auto_key = _norm(auto_dir)
        fragments = [dict(f) for f in data.get("fragments", [])]

        path_keys = ("output_path", "audio_enhancement_original_path", "audio_enhancement_previous_path")
        sources = [
            frag.get(path_key)
            for frag in fragments
            for path_key in path_keys
            if frag.get(path_key) and os.path.isfile(frag[path_key])
        ]
        if any(os.path.dirname(_norm(s)) != auto_key for s in sources):
            try:
                srt_tab = getattr(self.main, 'srt_tab', None)
                if srt_tab is not None and hasattr(srt_tab, '_release_audio_file_locks'):
                    srt_tab._release_audio_file_locks()
            except Exception:
                pass

        os.makedirs(auto_dir, exist_ok=True)
        used: Set[str] = {_norm(s) for s in sources if os.path.dirname(_norm(s)) == auto_key}
        mapping: Dict[str, Optional[str]] = {}
        for frag in fragments:
            for path_key in path_keys:
                src = frag.get(path_key)
                if not src:
                    continue
                if not os.path.isfile(src) or os.path.getsize(src) <= 0:
                    frag[path_key] = None
                    if path_key == "output_path":
                        frag["status"] = "waiting"
                        if frag.get("audio_enhanced"):
                            _clear_audio_enhancement_state(frag)
                            restored = frag.get("output_path")
                            if restored and os.path.isfile(restored) and os.path.getsize(restored) > 0:
                                frag["status"] = "done"
                                frag["error_msg"] = None
                    continue
                key = _norm(src)
                if key not in mapping:
                    if os.path.dirname(key) == auto_key:
                        mapping[key] = src
                    else:
                        dst = os.path.join(auto_dir, os.path.basename(src))
                        root, ext = os.path.splitext(dst)
                        n = 1
                        while _norm(dst) in used:
                            dst = f"{root}_{n}{ext}"
                            n += 1
                        try:
                            shutil.copy2(src, dst)
                            used.add(_norm(dst))
                            mapping[key] = dst
                        except OSError as e:
                            logger.warning(f"Could not copy {src} to {dst}: {e}")
                            mapping[key] = None
                frag[path_key] = mapping[key]
                if mapping[key] is None and path_key == "output_path":
                    frag["status"] = "waiting"
                    if frag.get("audio_enhanced"):
                        _clear_audio_enhancement_state(frag)
                        restored = frag.get("output_path")
                        if restored and os.path.isfile(restored) and os.path.getsize(restored) > 0:
                            frag["status"] = "done"
                            frag["error_msg"] = None

        result = dict(data)
        result["fragments"] = fragments
        result["ebook_output_dir"] = auto_dir
        return result

    def _restore_ebook_session_data(self, data: dict):
        if not self.main._switch_tab(1):
            return
        self._project_name = self._project_name_from_data(data)
        self._apply_ebook_session_data(self._relocate_ebook_session_data(data))

    def _apply_ebook_session_data(self, data: dict):
        self._apply_ebook_session_data_inner(data)
        self.main._ctx_call(1, self.main._restore_generation_params, data.get("generation_params", {}))

    def _apply_ebook_session_data_inner(self, data: dict):
        self._epub_path = data.get("epub_path", "")
        self._ebook_output_dir = data.get("ebook_output_dir", str(OUTPUTS_DIR))
        if self._audiobook_output_edit is not None:
            self._audiobook_output_edit.setText(self._ebook_output_dir)
        self._ebook_fragments = data.get("fragments", [])
        ref_audio = data.get("reference_audio")
        saved_hash = data.get("reference_audio_hash")
        if ref_audio and os.path.exists(ref_audio):
            current_hash = _ref_audio_hash(ref_audio)
            if saved_hash and current_hash and current_hash != saved_hash:
                QMessageBox.warning(
                    self.main, "Reference audio changed",
                    f"The reference audio file has changed since the session was saved:\n"
                    f"{ref_audio}\n\nFragments marked as done may not match the current voice.",
                )
            self.main._drop._set(ref_audio)
            self.main._ref_player.load(ref_audio)
        elif ref_audio:
            self.main._set_status(
                f"Reference audio not found: {Path(ref_audio).name}", C["warning"]
            )
        self.main._ref_text.setPlainText(data.get("reference_text", ""))
        params = data.get("generation_params", {})
        for key, value in params.items():
            widget = self.main._param_widgets.get(key) if hasattr(self.main, "_param_widgets") else None
            if widget is None:
                continue
            if isinstance(widget, QSlider):
                widget.setValue(int(value * 100))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(value))
        if self._audiobook_silence_spin is not None:
            self._audiobook_silence_spin.setValue(data.get("audiobook_silence_ms", 500))
        if self._audiobook_fmt_combo is not None:
            fmt = data.get("audiobook_format", "wav")
            for i in range(self._audiobook_fmt_combo.count()):
                if self._audiobook_fmt_combo.itemData(i) == fmt:
                    self._audiobook_fmt_combo.setCurrentIndex(i)
                    break
        missing = 0
        for f in self._ebook_fragments:
            output_path = f.get("output_path")
            output_exists = bool(output_path and os.path.isfile(output_path) and os.path.getsize(output_path) > 0)
            if f.get("audio_enhanced"):
                if output_exists:
                    f["status"] = "done"
                else:
                    _clear_audio_enhancement_state(f)
            output_path = f.get("output_path")
            output_exists = bool(output_path and os.path.isfile(output_path) and os.path.getsize(output_path) > 0)
            if f.get("status") == "done" and not output_exists:
                f["status"] = "waiting"
                f["output_path"] = None
                missing += 1
        fname = Path(self._epub_path).name if self._epub_path else "session"
        done = sum(1 for f in self._ebook_fragments if f.get("status") == "done")
        self._epub_label.setText(
            f"📚 {fname} • {len(self._ebook_fragments)} fragments"
        )
        self._epub_label.setStyleSheet(
            f"color:{C['accent']};font-size:11px;font-weight:600;"
        )
        self._btn_close_ebook.setEnabled(True)
        self._btn_numbers.setEnabled(True)
        self._btn_save_ebook_session.setEnabled(True)
        self.main._tabs.setCurrentIndex(1)
        self._populate_ebook_tree()
        self.main._update_action_buttons()

        self._update_preview_btn_state()

        status_msg = f"Ebook session loaded: {len(self._ebook_fragments)} fragments, {done} already synthesized."
        if missing:
            status_msg = f"Ebook session loaded — {missing} audio file(s) missing on disk, reset to waiting."
            self.main._set_status(status_msg, C["warning"])
        else:
            self.main._set_status(status_msg, C["success"])

    # ------------------------------------------------------------------
    # Public methods for MainWindow
    # ------------------------------------------------------------------

    def start_synthesis(self, retry_errors: bool = False):
        """Public entry point for synthesis."""
        self._start_ebook_synthesis(retry_errors)

    def stop_synthesis(self):
        """Public entry point to stop synthesis."""
        if self._worker:
            self._worker.request_cancel()
        self.main._set_status("Stop requested — waiting for current fragment to finish…", C["warning"])

    def has_fragments(self) -> bool:
        """Return True if any fragments are loaded."""
        return bool(self._ebook_fragments)

    def populate_tree(self):
        """Public method to refresh tree."""
        self._populate_ebook_tree()

    def update_tree_item_duration(self, idx: int, dur: float):
        """Update tree item with new duration."""
        self._update_ebook_tree_item(idx)

    def update_preview_btn_state(self):
        """Update preview button state."""
        self._update_preview_btn_state()