# tabs/base_tab.py
"""
Base class for all tab widgets in the application.
"""
import os
import re
import subprocess
import shutil

from PyQt6.QtWidgets import QWidget


class BaseTab(QWidget):
    """Base class for all tab widgets."""

    ctx_index = 0

    def __init__(self, main_window):
        super().__init__()
        self.main = main_window

    def _ctx_get(self, name):
        return self.main._ctxs[self.ctx_index].get(name)

    def _ctx_set(self, name, value):
        self.main._ctxs[self.ctx_index][name] = value

    @property
    def _dubbing_mode(self):
        return self._ctx_get("_dubbing_mode")

    @_dubbing_mode.setter
    def _dubbing_mode(self, value):
        self._ctx_set("_dubbing_mode", value)

    @property
    def _speaker_list(self):
        return self._ctx_get("_speaker_list")

    @_speaker_list.setter
    def _speaker_list(self, value):
        self._ctx_set("_speaker_list", value)

    @property
    def _speaker_voices(self):
        return self._ctx_get("_speaker_voices")

    @_speaker_voices.setter
    def _speaker_voices(self, value):
        self._ctx_set("_speaker_voices", value)

    @property
    def backend(self):
        return self.main._backend

    @property
    def whisper(self):
        return self.main._whisper_backend

    @property
    def preprocessor(self):
        return self.main._preprocessor

    def _normalize_ffmpeg(self, input_path: str, output_path: str) -> bool:
        """Normalize audio using ffmpeg volumedetect."""
        try:
            cmd_detect = [
                "ffmpeg", "-y", "-i", input_path,
                "-af", "volumedetect", "-f", "null", "-"
            ]
            result = subprocess.run(cmd_detect, capture_output=True, timeout=300)
            stderr = result.stderr.decode(errors="replace")
            match = re.search(r"max_volume:\s+(-?\d+\.?\d*)\s+dB", stderr)
            if not match:
                shutil.copy2(input_path, output_path)
                return True
            max_vol_db = float(match.group(1))
            target_db = -1.0
            gain_db = target_db - max_vol_db
            if abs(gain_db) < 0.1:
                shutil.copy2(input_path, output_path)
                return True
            cmd_gain = [
                "ffmpeg", "-y", "-i", input_path,
                "-af", f"volume={gain_db:.2f}dB",
                output_path
            ]
            r2 = subprocess.run(cmd_gain, capture_output=True, timeout=300)
            return r2.returncode == 0
        except Exception:
            return False