# audio_cleanup.py
import json
import logging
import math
import os
import tempfile
import time
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QDialog, QDialogButtonBox,
    QLabel, QMessageBox, QRadioButton, QVBoxLayout, QHBoxLayout,
)

from config import C, WHISPERX_ALIGN_DIR, WHISPERX_TIMEOUT_S
from undo_manager import discard_snapshot
from workers import BaseWorker
from asr_backends.whisperx_backend import _run_asr_script
import alignment_engines

logger = logging.getLogger(__name__)

DEFAULT_HOLD_MS = 30
DEFAULT_FADE_MS = 180
MIN_OUTPUT_S = 0.05

ALIGN_LANGUAGE_CODES = {
    "ar", "ca", "cs", "da", "de", "el", "en", "es", "eu", "fa", "fi", "fr", "gl", "he",
    "hi", "hr", "hu", "id", "it", "ja", "ka", "ko", "lv", "ml", "nl", "nn", "no", "pl",
    "pt", "ro", "ru", "sk", "sl", "sv", "te", "tl", "tr", "uk", "ur", "vi", "zh",
}


def detect_language(text: str) -> Optional[str]:
    from utils import _detect_language_code
    return _detect_language_code(text, frozenset(ALIGN_LANGUAGE_CODES))


def _number_converter():
    try:
        from utils import _convert_numbers_in_text
        return _convert_numbers_in_text
    except ImportError:
        pass
    try:
        from config import _convert_numbers_in_text
        return _convert_numbers_in_text
    except ImportError:
        return None


def build_text(item: Dict, convert_numbers: bool = False, language: Optional[str] = None) -> str:
    from utils import _normalize_text_for_tts
    parts = [
        str(item.get(key) or "").strip()
        for key in ("prefix", "text", "suffix")
    ]
    text = " ".join(p for p in parts if p)
    if not text:
        return ""
    if convert_numbers and language:
        converter = _number_converter()
        if converter is not None:
            try:
                text = converter(text, language)
            except Exception:
                pass
    return " ".join(_normalize_text_for_tts(text).split())


def compute_fade_out(
    last_word_end: float, duration: float, hold_s: float, fade_s: float
) -> Tuple[float, float, List[str]]:
    warnings: List[str] = []
    wanted_start = last_word_end + max(0.0, hold_s)
    fade_start = min(wanted_start, duration)
    if wanted_start > duration:
        warnings.append("final word ends too close to the end of the file; hold shortened")
    available = duration - fade_start
    if fade_s <= 0 or available < 0.001:
        warnings.append("no audio tail after the final word; no fade-out applied")
        return fade_start, 0.0, warnings
    effective = min(fade_s, available)
    if effective < fade_s - 1e-6:
        warnings.append(f"fade-out shortened to {effective * 1000:.0f} ms")
    return fade_start, effective, warnings


def compute_fade_in(
    first_word_start: float, hold_s: float, fade_s: float
) -> Tuple[float, float, List[str]]:
    warnings: List[str] = []
    wanted_end = first_word_start - max(0.0, hold_s)
    fade_end = max(0.0, wanted_end)
    if wanted_end < 0:
        warnings.append("first word starts too close to the beginning; hold shortened")
    if fade_s <= 0 or fade_end < 0.001:
        warnings.append("no audio before the first word; no fade-in applied")
        return 0.0, 0.0, warnings
    effective = min(fade_s, fade_end)
    if effective < fade_s - 1e-6:
        warnings.append(f"fade-in shortened to {effective * 1000:.0f} ms")
    return fade_end - effective, effective, warnings


def render_cleaned(
    audio: np.ndarray,
    sr: int,
    trim_start: float,
    fade_in_s: float,
    fade_start: float,
    fade_out_s: float,
) -> np.ndarray:
    total = audio.shape[0]
    i0 = max(0, min(total, int(round(trim_start * sr))))
    if fade_out_s > 0:
        i1 = max(i0, min(total, int(round((fade_start + fade_out_s) * sr))))
    else:
        i1 = total
    chunk = np.array(audio[i0:i1], dtype=np.float32, copy=True)
    if chunk.shape[0] == 0:
        raise ValueError("Cleanup would produce empty audio.")

    n_in = min(int(round(fade_in_s * sr)), chunk.shape[0])
    if n_in > 0:
        x = np.arange(n_in, dtype=np.float32) / n_in
        gain = 0.5 * (1.0 - np.cos(math.pi * x))
        chunk[:n_in] *= gain[:, None]

    if fade_out_s > 0:
        s = max(0, int(round((fade_start - trim_start) * sr)))
        m = min(int(round(fade_out_s * sr)), chunk.shape[0] - s)
        if m > 0:
            x = np.arange(m, dtype=np.float32) / m
            gain = 0.5 * (1.0 + np.cos(math.pi * x))
            chunk[s:s + m] *= gain[:, None]
            chunk[s + m:] = 0.0
    return chunk


def render_to_temp(
    path: str,
    timing: Dict,
    hold_ms: int = DEFAULT_HOLD_MS,
    fade_ms: int = DEFAULT_FADE_MS,
) -> Tuple[str, str]:
    info = sf.info(path)
    fmt = info.format
    subtype = info.subtype
    if not sf.check_format(fmt, subtype):
        subtype = "PCM_16"
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    duration = audio.shape[0] / max(1, sr)

    first_start = float(timing["first_start"])
    last_end = min(float(timing["last_end"]), duration)
    hold_s = max(0.0, hold_ms / 1000.0)
    fade_s = max(0.0, fade_ms / 1000.0)

    trim_start, fade_in_s, in_warn = compute_fade_in(first_start, hold_s, fade_s)
    fade_start, fade_out_s, out_warn = compute_fade_out(last_end, duration, hold_s, fade_s)

    cleaned = render_cleaned(audio, sr, trim_start, fade_in_s, fade_start, fade_out_s)
    new_duration = cleaned.shape[0] / max(1, sr)
    if new_duration < MIN_OUTPUT_S:
        raise ValueError(f"Cleaned audio is too short ({new_duration:.3f}s).")

    tmp_path = f"{path}.cleanup.tmp"
    try:
        sf.write(tmp_path, cleaned, sr, subtype=subtype, format=fmt)
        check = sf.info(tmp_path)
        if check.frames <= 0:
            raise ValueError("Written file is empty.")
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    message = f"{duration:.2f}s -> {new_duration:.2f}s"
    warnings = in_warn + out_warn
    if warnings:
        message += " (" + "; ".join(warnings) + ")"
    return tmp_path, message



class AudioCleanupWorker(BaseWorker):
    item_done = pyqtSignal(int, bool, str)
    finished = pyqtSignal(dict)

    def __init__(self, items: List[Dict], hold_ms: int = DEFAULT_HOLD_MS,
                 fade_ms: int = DEFAULT_FADE_MS, convert_numbers: bool = False,
                 language: Optional[str] = None):
        super().__init__()
        self.items = list(items)
        self.hold_ms = int(hold_ms)
        self.fade_ms = int(fade_ms)
        self.convert_numbers = bool(convert_numbers)
        self.language = language
        self.align_engine_id = str(_LAST_CHOICE.get("alignment_engine") or "whisperx")
        self.align_model_id = str(_LAST_CHOICE.get("alignment_model") or "auto")
        self.align_device = str(_LAST_CHOICE.get("alignment_device") or "cpu")
        self._cancelled = False
        self._cancel_flag = ""

    def request_cancel(self) -> None:
        self._cancelled = True
        if self._cancel_flag:
            try:
                with open(self._cancel_flag, "w", encoding="utf-8"):
                    pass
            except OSError:
                pass

    def _fail(self, summary: Dict, idx: int, msg: str) -> None:
        summary["failed"][idx] = msg
        self.item_done.emit(idx, False, msg)

    def run(self) -> None:
        summary: Dict = {"ok": [], "failed": {}, "cancelled": False}
        flag_fd, flag_path = tempfile.mkstemp(
            suffix=".flag",
            prefix="cleanup_cancel_",
        )
        os.close(flag_fd)
        os.unlink(flag_path)
        self._cancel_flag = flag_path

        if self._cancelled:
            with open(flag_path, "w", encoding="utf-8"):
                pass

        try:
            self.status.emit("Preparing audio cleanup…")
            language = self.language or detect_language(
                " ".join(
                    " ".join(str(item.get(key) or "") for key in ("prefix", "text", "suffix"))
                    for item in self.items
                )
            )

            payload: List[Dict] = []
            for item in self.items:
                index = item["index"]
                if not language:
                    self._fail(
                        summary,
                        index,
                        "Could not detect the language of the text.",
                    )
                    continue

                text = build_text(item, self.convert_numbers, language)
                if not text:
                    self._fail(summary, index, "Fragment has no text.")
                    continue

                payload.append({
                    "key": index,
                    "audio_path": item["path"],
                    "text": text,
                    "language": language,
                })

            if not payload or self._cancelled:
                summary["cancelled"] = self._cancelled
                self.finished.emit(summary)
                return

            engine = alignment_engines.get_engine(self.align_engine_id)
            if engine is None:
                error_message = f"Unknown alignment engine: {self.align_engine_id}"
                for item in payload:
                    self._fail(summary, item["key"], error_message)
                summary["cancelled"] = self._cancelled
                self.finished.emit(summary)
                return

            try:
                result = engine.align(
                    payload,
                    model=self.align_model_id,
                    language=language,
                    device=self.align_device,
                    status_cb=lambda message: self.status.emit(message),
                    item_cb=None,
                    cancel_flag=flag_path,
                    options={"strict_edges": True},
                )
            except Exception as exc:
                error_message = str(exc) or exc.__class__.__name__
                for item in payload:
                    self._fail(summary, item["key"], error_message)
                summary["cancelled"] = self._cancelled
                self.finished.emit(summary)
                return

            by_key = {
                aligned_item.get("key"): aligned_item
                for aligned_item in result.get("results", [])
                if isinstance(aligned_item, dict)
                and aligned_item.get("key") is not None
            }
            alignment_cancelled = bool(result.get("cancelled"))
            paths = {item["index"]: item["path"] for item in self.items}

            for item in payload:
                index = item["key"]
                aligned_item = by_key.get(index)
                if aligned_item is None:
                    if alignment_cancelled or self._cancelled:
                        summary["cancelled"] = True
                        break
                    self._fail(summary, index, "No alignment result returned.")
                    continue

                if not aligned_item.get("ok"):
                    self._fail(
                        summary,
                        index,
                        str(aligned_item.get("error") or "Alignment failed."),
                    )
                    continue

                path = paths[index]
                temporary_path = ""
                try:
                    temporary_path, message = render_to_temp(
                        path,
                        aligned_item,
                        self.hold_ms,
                        self.fade_ms,
                    )
                    replaced = False
                    last_error: Optional[Exception] = None
                    for _ in range(20):
                        try:
                            os.replace(temporary_path, path)
                            replaced = True
                            break
                        except PermissionError as exc:
                            last_error = exc
                            time.sleep(0.25)
                    if not replaced:
                        raise PermissionError(
                            f"Output file is locked by another process: {path}"
                        ) from last_error

                    summary["ok"].append(index)
                    self.item_done.emit(index, True, message)
                except Exception as exc:
                    self._fail(summary, index, str(exc))
                finally:
                    if temporary_path and os.path.exists(temporary_path):
                        try:
                            os.remove(temporary_path)
                        except OSError:
                            pass

            if self._cancelled or alignment_cancelled:
                summary["cancelled"] = True
            self.finished.emit(summary)
        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            try:
                if os.path.exists(flag_path):
                    os.remove(flag_path)
            except OSError:
                pass
            self._cancel_flag = ""


LANGUAGE_NAMES = {
    "ar": "Arabic", "ca": "Catalan", "cs": "Czech", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish", "eu": "Basque", "fa": "Persian",
    "fi": "Finnish", "fr": "French", "gl": "Galician", "he": "Hebrew", "hi": "Hindi",
    "hr": "Croatian", "hu": "Hungarian", "id": "Indonesian", "it": "Italian",
    "ja": "Japanese", "ka": "Georgian", "ko": "Korean", "lv": "Latvian",
    "ml": "Malayalam", "nl": "Dutch", "nn": "Norwegian Nynorsk", "no": "Norwegian",
    "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sk": "Slovak", "sl": "Slovenian", "sv": "Swedish", "te": "Telugu",
    "tl": "Tagalog", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu",
    "vi": "Vietnamese", "zh": "Chinese",
}

_LAST_CHOICE: Dict[str, Optional[str]] = {
    "scope": "checked",
    "language": None,
    "alignment_engine": "whisperx",
    "alignment_model": "auto",
    "alignment_device": "cpu",
}


class CleanupOptionsDialog(QDialog):
    def __init__(self, parent, checked_count: int, all_count: int):
        super().__init__(parent)
        self.setWindowTitle("Audio cleanup")
        self.setModal(True)
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        layout.addWidget(QLabel("Fragments to process:"))
        self._radio_checked = QRadioButton(f"Checked fragments ({checked_count})")
        self._radio_all = QRadioButton(f"All fragments ({all_count})")
        self._group = QButtonGroup(self)
        self._group.addButton(self._radio_checked)
        self._group.addButton(self._radio_all)
        layout.addWidget(self._radio_checked)
        layout.addWidget(self._radio_all)

        want_all = _LAST_CHOICE.get("scope") == "all" or checked_count == 0
        self._radio_all.setChecked(want_all)
        self._radio_checked.setChecked(not want_all)
        self._radio_checked.setEnabled(checked_count > 0)
        self._radio_all.setEnabled(all_count > 0)

        layout.addSpacing(6)
        layout.addWidget(QLabel("Language of the audio:"))
        self._combo = QComboBox()
        self._combo.addItem("Auto-detect", "")
        for code, name in sorted(LANGUAGE_NAMES.items(), key=lambda item: item[1]):
            if code in ALIGN_LANGUAGE_CODES:
                self._combo.addItem(f"{name} ({code})", code)
        language_index = self._combo.findData(_LAST_CHOICE.get("language") or "")
        self._combo.setCurrentIndex(language_index if language_index >= 0 else 0)
        layout.addWidget(self._combo)

        hint = QLabel(
            "Auto-detect guesses one language from the text of all processed fragments. "
            "Choose the language manually if the result looks wrong."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        layout.addSpacing(6)
        layout.addWidget(QLabel("Forced alignment engine:"))

        engine_row = QHBoxLayout()
        engine_row.addWidget(QLabel("Engine:"))
        self._align_engine_combo = QComboBox()
        for engine in alignment_engines.registered_engines():
            self._align_engine_combo.addItem(
                engine.display_name,
                engine.engine_id,
            )
        engine_index = self._align_engine_combo.findData(
            _LAST_CHOICE.get("alignment_engine") or "whisperx"
        )
        if engine_index < 0 and self._align_engine_combo.count():
            engine_index = 0
        if engine_index >= 0:
            self._align_engine_combo.setCurrentIndex(engine_index)
        engine_row.addWidget(self._align_engine_combo, 1)
        layout.addLayout(engine_row)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self._align_model_combo = QComboBox()
        model_row.addWidget(self._align_model_combo, 1)
        layout.addLayout(model_row)

        device_row = QHBoxLayout()
        device_row.addWidget(QLabel("Device:"))
        self._align_device_combo = QComboBox()
        self._align_device_combo.addItem("CPU", "cpu")
        self._align_device_combo.addItem("CUDA (GPU)", "cuda")
        device_index = self._align_device_combo.findData(
            _LAST_CHOICE.get("alignment_device") or "cpu"
        )
        self._align_device_combo.setCurrentIndex(
            device_index if device_index >= 0 else 0
        )
        device_row.addWidget(self._align_device_combo, 1)
        layout.addLayout(device_row)

        self._align_status = QLabel("")
        self._align_status.setWordWrap(True)
        layout.addWidget(self._align_status)

        self._align_engine_combo.currentIndexChanged.connect(
            self._refresh_alignment_models
        )
        self._refresh_alignment_models()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Start")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _refresh_alignment_models(self, *_args) -> None:
        engine_id = str(self._align_engine_combo.currentData() or "")
        engine = alignment_engines.get_engine(engine_id)

        self._align_model_combo.blockSignals(True)
        self._align_model_combo.clear()
        if engine is not None:
            for model_id, model_label in engine.models():
                self._align_model_combo.addItem(model_label, model_id)

            preferred = str(_LAST_CHOICE.get("alignment_model") or "")
            target = preferred or engine.default_model()
            model_index = self._align_model_combo.findData(target)
            if model_index < 0 and self._align_model_combo.count():
                model_index = 0
            if model_index >= 0:
                self._align_model_combo.setCurrentIndex(model_index)

            model_id = str(self._align_model_combo.currentData() or "")
            ready, reason = engine.is_ready(model_id)
            self._align_status.setText(
                f"{engine.display_name} is ready."
                if ready else reason or "Alignment engine is not ready."
            )
        else:
            self._align_status.setText("No alignment engine is available.")

        self._align_model_combo.setEnabled(self._align_model_combo.count() > 0)
        self._align_model_combo.blockSignals(False)

    def scope(self) -> str:
        return "all" if self._radio_all.isChecked() else "checked"

    def language(self) -> Optional[str]:
        return str(self._combo.currentData() or "") or None

    def alignment_engine_id(self) -> str:
        return str(self._align_engine_combo.currentData() or "whisperx")

    def alignment_model_id(self) -> str:
        return str(self._align_model_combo.currentData() or "auto")

    def alignment_device(self) -> str:
        return str(self._align_device_combo.currentData() or "cpu")

    def accept(self) -> None:
        _LAST_CHOICE.update({
            "alignment_engine": self.alignment_engine_id(),
            "alignment_model": self.alignment_model_id(),
            "alignment_device": self.alignment_device(),
        })
        super().accept()

class CleanupController:
    def __init__(self, tab):
        self.tab = tab
        self.worker: Optional[AudioCleanupWorker] = None
        self.active = False
        self.before = None
        self.ok: List[int] = []
        self.failed: Dict[int, str] = {}

    @property
    def main(self):
        return self.tab.main

    def _context(self) -> Optional[Dict]:
        tab = self.tab
        if tab.ctx_index == 0:
            return {
                "fragments": tab._fragments,
                "get_checked": tab._get_checked_fragments,
                "update_item": tab._update_tree_item,
                "player": self.main.srt_player,
                "convert_numbers": True,
            }
        if tab.ctx_index == 1:
            return {
                "fragments": tab._ebook_fragments,
                "get_checked": tab._get_checked_ebook_fragments,
                "update_item": tab._update_ebook_tree_item,
                "player": self.main.ebook_player,
                "convert_numbers": True,
            }
        return None

    def _set_busy(self, busy: bool) -> None:
        self.active = busy
        ctx = self._context()
        if ctx is None:
            return
        btn = getattr(ctx["player"], "_cleanup_btn", None)
        if btn is not None:
            btn.setText("Cancel cleanup" if busy else "Cleanup (alignment)")

    def _collect_items(self, ctx: Dict, scope: str) -> List[Dict]:
        by_index = {f.get("index"): f for f in ctx["fragments"]}
        if scope == "all":
            candidates = list(ctx["fragments"])
        else:
            candidates = []
            for entry in ctx["get_checked"]() or []:
                if isinstance(entry, dict):
                    candidates.append(by_index.get(entry.get("index"), entry))
                else:
                    candidates.append(by_index.get(entry))

        items: List[Dict] = []
        for frag in candidates:
            if frag is None or frag.get("status") != "done":
                continue
            path = frag.get("output_path")
            if not path or not os.path.isfile(path):
                continue
            if not any(str(frag.get(k) or "").strip() for k in ("prefix", "text", "suffix")):
                continue
            items.append({
                "index": frag.get("index"),
                "path": path,
                "prefix": frag.get("prefix"),
                "text": frag.get("text"),
                "suffix": frag.get("suffix"),
            })
        return items

    def start(self) -> None:
        ctx = self._context()
        if ctx is None:
            return
        tab = self.tab

        if self.active:
            self.cancel()
            return

        if getattr(tab, "_is_running", False):
            self.main._set_status(
                "Wait for the running synthesis to finish before audio cleanup.", C["warning"]
            )
            return

        if self.worker is not None:
            try:
                if self.worker.isRunning():
                    self.worker.wait(3000)
            except RuntimeError:
                pass

        checked_items = self._collect_items(ctx, "checked")
        all_items = self._collect_items(ctx, "all")

        if not all_items:
            QMessageBox.information(
                self.main,
                "Audio cleanup",
                "No fragment has finished audio and text.",
            )
            return

        dialog = CleanupOptionsDialog(self.main, len(checked_items), len(all_items))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        scope = dialog.scope()
        language = dialog.language()
        _LAST_CHOICE["scope"] = scope
        _LAST_CHOICE["language"] = language

        items = all_items if scope == "all" else checked_items
        if not items:
            QMessageBox.information(
                self.main,
                "Audio cleanup",
                "Check at least one fragment that has finished audio and text.",
            )
            return

        try:
            ctx["player"]._stop_play()
        except Exception:
            pass
        release = getattr(tab, "_release_audio_file_locks", None)
        if callable(release):
            try:
                release()
            except Exception:
                pass

        try:
            self.before = tab._undo_begin(with_files=True)
        except Exception as exc:
            QMessageBox.warning(self.main, "Audio cleanup", f"Cannot create undo snapshot:\n{exc}")
            return

        self.ok = []
        self.failed = {}

        worker = AudioCleanupWorker(
            items, convert_numbers=ctx["convert_numbers"], language=language
        )
        worker.status.connect(lambda m: self.main._set_status(m))
        worker.item_done.connect(self._on_item_done)
        worker.finished.connect(self._on_finished)
        worker.error.connect(self._on_error)
        self.worker = worker

        _register_shutdown()
        self._set_busy(True)
        self.main._progress.setVisible(True)
        self.main._progress.setRange(0, 0)
        self.main._set_status(f"Audio cleanup: starting for {len(items)} fragment(s)…")
        worker.start()

    def cancel(self) -> None:
        worker = self.worker
        if worker is None or not self.active:
            return
        try:
            if worker.isRunning():
                worker.request_cancel()
                self.main._set_status(
                    "Audio cleanup: cancelling after the current fragment…", C["warning"]
                )
        except RuntimeError:
            pass

    def _on_item_done(self, idx: int, ok: bool, message: str) -> None:
        ctx = self._context()
        if ok:
            self.ok.append(idx)
            if ctx is not None:
                try:
                    ctx["update_item"](idx)
                except Exception:
                    pass
            self.main._set_status(f"Fragment {idx + 1} cleaned: {message}")
        else:
            self.failed[idx] = message
            self.main._set_status(f"Fragment {idx + 1} cleanup failed: {message}", C["error"])

    def _on_finished(self, summary: dict) -> None:
        ctx = self._context()
        self.main._progress.setVisible(False)
        self._set_busy(False)

        ok_list = list(self.ok)
        failed = dict(self.failed)
        before = self.before
        self.before = None
        undo_failed = False

        if before is not None:
            if ok_list:
                try:
                    self.tab._undo_commit(f"Audio cleanup ({len(ok_list)} fragment(s))", before)
                except Exception:
                    logger.error(f"Audio cleanup undo commit failed:\n{traceback.format_exc()}")
                    discard_snapshot(before)
                    undo_failed = True
            else:
                discard_snapshot(before)

        if ctx is not None and ok_list:
            current = getattr(ctx["player"], "_current_fragment_idx", None)
            if current in ok_list:
                try:
                    self.tab._load_fragment_audio(current)
                except Exception:
                    pass

        cancelled = bool(summary.get("cancelled"))
        parts = [f"{len(ok_list)} cleaned"]
        if failed:
            parts.append(f"{len(failed)} failed")
        if cancelled:
            parts.append("cancelled")
        if undo_failed:
            parts.append("undo unavailable")
        color = (
            C["success"]
            if ok_list and not failed and not cancelled and not undo_failed
            else C["warning"]
        )
        self.main._set_status("Audio cleanup finished: " + ", ".join(parts) + ".", color)

        if failed:
            lines = [f"Fragment {i + 1}: {msg}" for i, msg in sorted(failed.items())[:10]]
            more = f"\n… and {len(failed) - 10} more." if len(failed) > 10 else ""
            QMessageBox.warning(
                self.main, "Audio cleanup", "Some fragments failed:\n\n" + "\n".join(lines) + more
            )

    def _on_error(self, tb: str) -> None:
        before = self.before
        self.before = None
        if before is not None:
            if self.ok:
                try:
                    self.tab._undo_commit(f"Audio cleanup ({len(self.ok)} fragment(s))", before)
                except Exception:
                    logger.error(f"Audio cleanup undo commit failed:\n{traceback.format_exc()}")
                    discard_snapshot(before)
            else:
                discard_snapshot(before)

        def _reset():
            self.main._progress.setVisible(False)
            self._set_busy(False)

        self.main._on_error("Audio cleanup error", tb, reset_fn=_reset)

    def shutdown(self) -> None:
        worker = self.worker
        if worker is None:
            return
        try:
            if worker.isRunning():
                worker.request_cancel()
                worker.wait(15000)
                if worker.isRunning():
                    worker.terminate()
                    worker.wait(3000)
        except RuntimeError:
            pass


_CONTROLLERS: List[CleanupController] = []
_SHUTDOWN_REGISTERED = False


def _register_shutdown() -> None:
    global _SHUTDOWN_REGISTERED
    if _SHUTDOWN_REGISTERED:
        return
    app = QApplication.instance()
    if app is not None:
        app.aboutToQuit.connect(_shutdown_all)
        _SHUTDOWN_REGISTERED = True


def _shutdown_all() -> None:
    for ctrl in _CONTROLLERS:
        ctrl.shutdown()


def get_controller(tab) -> CleanupController:
    ctrl = getattr(tab, "_cleanup_controller", None)
    if ctrl is None:
        ctrl = CleanupController(tab)
        tab._cleanup_controller = ctrl
        _CONTROLLERS.append(ctrl)
    return ctrl


def start_alignment_cleanup(tab) -> None:
    get_controller(tab).start()


ALIGN_SCRIPT = r"""
import sys
import os
import json
import traceback
import unicodedata
import numpy as np


def status(msg):
    sys.stderr.write("[status] " + msg + "\n")
    sys.stderr.flush()


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def norm(word):
    folded = unicodedata.normalize("NFC", word).casefold()
    return "".join(ch for ch in folded if ch.isalnum())


def lexical(token):
    return any(ch.isalnum() for ch in token)


def to_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def load_audio(path):
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        except ImportError:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), 16000)
            audio = resample_poly(audio, 16000 // g, int(sr) // g)
    return np.ascontiguousarray(audio, dtype=np.float32)


def edge_words(result, text, lang, duration):
    if lang in ("ja", "zh"):
        tokens = [c for c in text if lexical(c)]
    else:
        tokens = [t for t in text.split() if lexical(t)]
    if not tokens:
        raise RuntimeError("Transcript contains no lexical words.")
    exp_first = norm(tokens[0])
    exp_last = norm(tokens[-1])

    words = []
    for seg in result.get("segments") or []:
        words.extend(seg.get("words") or [])
    lex = [w for w in words if lexical(str(w.get("word", "")))]
    if not lex:
        raise RuntimeError("Alignment returned no words.")
    first = lex[0]
    last = lex[-1]

    if norm(str(first.get("word", ""))) != exp_first:
        raise RuntimeError(
            "First aligned word '" + str(first.get("word")) +
            "' does not match first transcript word '" + tokens[0] + "'."
        )
    if norm(str(last.get("word", ""))) != exp_last:
        raise RuntimeError(
            "Final aligned word '" + str(last.get("word")) +
            "' does not match final transcript word '" + tokens[-1] + "'."
        )

    fs = to_float(first.get("start"))
    fe = to_float(first.get("end"))
    ls = to_float(last.get("start"))
    le = to_float(last.get("end"))
    if fs is None or fe is None:
        raise RuntimeError("First word has no alignment timestamp.")
    if ls is None or le is None:
        raise RuntimeError("Final word has no alignment timestamp.")
    if le <= 0:
        raise RuntimeError("Final word end timestamp is not positive.")
    if le > duration + 0.05:
        raise RuntimeError("Final word end exceeds audio duration.")
    if fs < 0 or fs > fe or ls < 0 or ls > le:
        raise RuntimeError("Word timestamps are inconsistent.")
    if fs > le:
        raise RuntimeError("First word starts after the final word ends.")

    return {
        "first_word": str(first.get("word")),
        "first_start": fs,
        "last_word": str(last.get("word")),
        "last_start": ls,
        "last_end": min(le, duration),
    }


def dump(it, audio, text, lang, method, aligned):
    import importlib.metadata as md
    import soundfile as sf

    def version(name):
        try:
            return md.version(name)
        except Exception:
            return "?"

    def num(value):
        try:
            return "%.3f" % float(value)
        except (TypeError, ValueError):
            return "None"

    def rms(chunk):
        return float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0

    def show(word):
        return "%s[%s-%s s=%s]" % (word.get("word"), num(word.get("start")), num(word.get("end")), num(word.get("score")))

    try:
        info = sf.info(it["audio_path"])
        words = []
        for seg in aligned.get("segments") or []:
            words.extend(seg.get("words") or [])
        edge = int(16000 * 0.1)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        log("DBG file=%s src_sr=%s ch=%s probe_dur=%.3f | a16 n=%d dur=%.3f peak=%.4f rms=%.5f lead_rms=%.5f tail_rms=%.5f | lang=%s method=%s words=%d | first=%s | last=%s | py=%s whisperx=%s torch=%s transformers=%s | text=%s" % (
            os.path.basename(it["audio_path"]), info.samplerate, info.channels, info.duration,
            audio.size, audio.size / 16000.0, peak, rms(audio), rms(audio[:edge]), rms(audio[-edge:]),
            lang, method, len(words),
            " ".join(show(w) for w in words[:2]), " ".join(show(w) for w in words[-2:]),
            sys.executable, version("whisperx"), version("torch"), version("transformers"), text[:60]))
    except Exception as exc:
        log("DBG failed: " + str(exc))

def main():
    in_json, align_dir, cancel_flag, out_json = sys.argv[1:5]
    with open(in_json, "r", encoding="utf-8") as fh:
        items = json.load(fh)["items"]

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    status("Importing whisperX…")
    import whisperx
    from whisperx.alignment import DEFAULT_ALIGN_MODELS_TORCH, DEFAULT_ALIGN_MODELS_HF
    supported = set(DEFAULT_ALIGN_MODELS_TORCH) | set(DEFAULT_ALIGN_MODELS_HF)

    groups = {}
    for it in items:
        groups.setdefault(it["language"], []).append(it)

    os.makedirs(align_dir, exist_ok=True)
    total = len(items)
    done = 0
    cancelled = False
    results = []

    for lang, group in groups.items():
        if cancelled:
            break
        if lang not in supported:
            for it in group:
                results.append({"key": it["key"], "ok": False,
                                "error": "No alignment model available for language '" + lang + "'."})
            done += len(group)
            continue
        status("Loading alignment model (" + lang + ")…")
        try:
            model, metadata = whisperx.load_align_model(
                language_code=lang, device=device, model_dir=align_dir,
            )
        except Exception as exc:
            log(traceback.format_exc())
            for it in group:
                results.append({"key": it["key"], "ok": False,
                                "error": "Could not load alignment model for '" + lang + "': " + str(exc)})
            done += len(group)
            continue

        for it in group:
            if os.path.exists(cancel_flag):
                cancelled = True
                break
            done += 1
            status("Aligning " + str(done) + "/" + str(total) + "…")
            try:
                audio = load_audio(it["audio_path"])
                if audio.size < 1600:
                    raise RuntimeError("Audio is too short for forced alignment.")
                duration = audio.size / 16000.0
                text = " ".join(it["text"].split())
                outcome = None
                last_error = None
                for method in ("nearest", "linear"):
                    try:
                        segments = [{"text": text, "start": 0.0, "end": duration}]
                        aligned = whisperx.align(
                            segments, model, metadata, audio, device,
                            interpolate_method=method,
                            return_char_alignments=False,
                            print_progress=False,
                        )
                        dump(it, audio, text, lang, method, aligned)
                        outcome = edge_words(aligned, text, lang, duration)
                        break
                    except Exception as exc:
                        last_error = exc
                        log("Alignment attempt (" + method + ") failed: " + str(exc))
                if outcome is None:
                    raise RuntimeError("Forced alignment failed: " + str(last_error))
                outcome["key"] = it["key"]
                outcome["ok"] = True
                log("[%s] lang=%s first '%s' %.3fs | last '%s' %.3f-%.3fs of %.3fs | text: %s" % (it["key"], lang, outcome["first_word"], outcome["first_start"], outcome["last_word"], outcome["last_start"], outcome["last_end"], duration, text[:80]))
                results.append(outcome)
            except Exception as exc:
                log(traceback.format_exc())
                results.append({"key": it["key"], "ok": False, "error": str(exc)})

        del model
        try:
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass

    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({"results": results, "cancelled": cancelled}, fh, ensure_ascii=False)
    status("Alignment finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
"""
