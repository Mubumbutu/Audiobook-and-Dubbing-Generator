# utils.py
import sys, os, re, json, subprocess, logging, hashlib, tempfile
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Callable

import numpy as np
import soundfile as sf
import torchaudio
from lingua import LanguageDetectorBuilder
from num2words import num2words
from input_formats.srt_format import _ms_to_srt_ts as _ms_to_ts

logger = logging.getLogger(__name__)

_LAST_DIRS: Dict[str, str] = {}


def _get_last_dir(key: str, fallback: str = "") -> str:
    return _LAST_DIRS.get(key) or fallback or str(Path.home())


def _set_last_dir(key: str, path: str) -> None:
    d = path if os.path.isdir(path) else str(Path(path).parent)
    if os.path.isdir(d):
        _LAST_DIRS[key] = d


def _fmt(s: float) -> str:
    s = int(s)
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:02d}"

def _fmt_ms(ms: int) -> str:
    ms  = int(ms)
    m   = ms // 60000
    s   = (ms % 60000) // 1000
    rem = ms % 1000
    return f"{m}:{s:02d}.{rem:03d}"

def _open_file(path: str) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as e:
        logger.error(f"Cannot open file: {e}")


def _check_ffmpeg() -> bool:
    try:
        r = subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _get_wav_duration(path: str) -> Optional[float]:
    try:
        info = sf.info(path)
        if info.samplerate > 0:
            return info.frames / info.samplerate
    except Exception:
        pass
    try:
        info = torchaudio.info(path)
        return info.num_frames / info.sample_rate
    except Exception:
        return None


_ISO_ALIASES = {"nb": "no"}
_NUM2WORDS_ALIASES = {"nb": "no", "nn": "no"}
_LANGUAGE_DETECTORS: Dict = {}

_COMMA_DECIMAL_LANGS = frozenset({
    "bg", "ca", "cs", "da", "de", "el", "es", "et", "eu", "fi", "fr", "gl", "hr", "hu",
    "id", "it", "lt", "lv", "nb", "nl", "nn", "no", "pl", "pt", "ro", "ru", "sk", "sl",
    "sr", "sv", "tr", "uk", "vi",
})

_DOT_THOUSANDS_LANGS = frozenset({
    "ca", "da", "de", "el", "es", "eu", "gl", "hr", "id", "it", "nl", "pt", "ro", "sl",
    "sr", "tr", "vi",
})


def _detect_language_code(text: str, allowed: Optional[frozenset] = None) -> Optional[str]:
    text = (text or "").strip()
    if not text:
        return None
    detector = _LANGUAGE_DETECTORS.get(allowed)
    if detector is None:
        from lingua import Language
        if allowed:
            languages = []
            for language in Language.all():
                code = language.iso_code_639_1.name.lower()
                if _ISO_ALIASES.get(code, code) in allowed:
                    languages.append(language)
            detector = LanguageDetectorBuilder.from_languages(*languages).build()
        else:
            detector = LanguageDetectorBuilder.from_all_languages().build()
        _LANGUAGE_DETECTORS[allowed] = detector
    language = detector.detect_language_of(text)
    if language is None:
        return None
    code = language.iso_code_639_1.name.lower()
    return _ISO_ALIASES.get(code, code)


def _detect_srt_language(texts) -> str:
    if isinstance(texts, str):
        sample = texts[:3000]
    else:
        sample = " ".join(texts[:40])[:3000]
    try:
        return _detect_language_code(sample) or "en"
    except Exception as e:
        logger.warning(f"Language detection failed: {e} — defaulting to 'en'")
        return "en"


def _number_to_words(value, lang: str) -> Optional[str]:
    tag = (lang or "en").strip().replace("-", "_")
    candidates: List[str] = []
    for code in (tag, tag.split("_")[0].lower()):
        code = _NUM2WORDS_ALIASES.get(code, code)
        if code and code not in candidates:
            candidates.append(code)
    for code in candidates:
        try:
            words = num2words(value, lang=code)
        except Exception:
            continue
        if words:
            return str(words)
    return None


def _number_words_supported(lang: str) -> bool:
    return _number_to_words(1, lang) is not None


def _convert_numbers_in_text(text: str, lang: str = "en", options: Optional[Dict[str, bool]] = None) -> str:
    if not text or not any(ch.isdigit() for ch in text):
        return text

    opts = {
        "numbers": True,
        "decimals": True,
        "times": True,
        "alphanumeric_codes": False,
    }
    if options:
        opts.update(options)

    code = (lang or "en").strip().replace("-", "_").split("_")[0].lower()
    comma_decimal = code in _COMMA_DECIMAL_LANGS

    if comma_decimal:
        group_sep = (
            r"[ \u00a0\u202f.]"
            if code in _DOT_THOUSANDS_LANGS
            else r"[ \u00a0\u202f]"
        )
        decimal_sep = ","
    else:
        group_sep = r"[,\u00a0\u202f]"
        decimal_sep = r"\."

    def _digits_to_words(digits: str) -> Optional[str]:
        words = []

        for digit in digits:
            word = _number_to_words(int(digit), lang)
            if not word:
                return None
            words.append(str(word))

        return " ".join(words)

    if opts["numbers"]:
        chapter_pattern = re.compile(
            r"(?P<label>\b(?:chapter|rozdzia[łl])\s*)"
            r"(?P<number>\d{1,4})(?=[^\W\d_])",
            re.IGNORECASE | re.UNICODE,
        )

        def _replace_chapter(match):
            raw = match.group("number")

            if len(raw) > 1 and raw.startswith("0"):
                return match.group(0)

            words = _number_to_words(int(raw), lang)
            if not words:
                return match.group(0)

            return f"{match.group('label')}{words} "

        text = chapter_pattern.sub(_replace_chapter, text)

    if opts["alphanumeric_codes"]:

        isbn_pattern = re.compile(
            r"(?i)(?<!\w)"
            r"(?P<label>ISBN(?:-1[03])?)"
            r"(?P<separator>\s*:?\s*)"
            r"(?P<code>\d(?:[\d -]*\d))"
            r"(?!\w)"
        )

        def _replace_isbn(match):
            digits = re.sub(r"\D", "", match.group("code"))

            if len(digits) not in (10, 13):
                return match.group(0)

            spoken = _digits_to_words(digits)
            if not spoken:
                return match.group(0)

            label = match.group("label").upper()
            prefix = "I S B N"

            if "-" in label:
                suffix = label.rsplit("-", 1)[1]
                suffix_words = _number_to_words(int(suffix), lang)

                if suffix_words:
                    prefix += f" {suffix_words}"

            return f"{prefix} {spoken}"

        text = isbn_pattern.sub(_replace_isbn, text)

        plain_serial_pattern = re.compile(
            r"(?<!\w)(?:\d{10}|\d{13})(?!\w)"
        )

        def _replace_plain_serial(match):
            spoken = _digits_to_words(match.group(0))
            return spoken if spoken else match.group(0)

        text = plain_serial_pattern.sub(_replace_plain_serial, text)

        spaced_serial_pattern = re.compile(
            r"(?<!\w)"
            r"(?:\d{1,6}[ \u00a0\u202f]){1,2}"
            r"\d(?:[ \u00a0\u202f]\d){3,}"
            r"(?!\w)"
        )

        def _replace_spaced_serial(match):
            digits = re.sub(r"\D", "", match.group(0))

            if len(digits) < 6:
                return match.group(0)

            spoken = _digits_to_words(digits)
            return spoken if spoken else match.group(0)

        text = spaced_serial_pattern.sub(
            _replace_spaced_serial,
            text,
        )

        hyphen_serial_pattern = re.compile(
            r"(?<!\w)\d+(?:-\d+){3,}(?!\w)"
        )

        def _replace_hyphen_serial(match):
            digits = re.sub(r"\D", "", match.group(0))

            if len(digits) < 6:
                return match.group(0)

            spoken = _digits_to_words(digits)
            return spoken if spoken else match.group(0)

        text = hyphen_serial_pattern.sub(
            _replace_hyphen_serial,
            text,
        )

        code_pattern = re.compile(
            r"(?<!\w)[^\W_]+(?:-[^\W_]+)*(?!\w)",
            re.UNICODE,
        )

        def _replace_code(match):
            raw = match.group(0)

            if not any(ch.isalpha() for ch in raw):
                return raw

            if not any(ch.isdigit() for ch in raw):
                return raw

            parts = raw.split("-")

            first_numeric = next(
                (
                    i for i, part in enumerate(parts)
                    if any(ch.isdigit() for ch in part)
                ),
                None,
            )

            if first_numeric is None:
                return raw

            result = []

            for i, part in enumerate(parts):
                has_digit = any(ch.isdigit() for ch in part)

                if has_digit:
                    tokens = re.findall(
                        r"[^\W\d_]+|\d+",
                        part,
                        re.UNICODE,
                    )

                    spoken = []

                    for token in tokens:
                        if token.isdigit():
                            words = _number_to_words(int(token), lang)

                            if not words:
                                return raw

                            spoken.append(str(words))
                        else:
                            spoken.extend(list(token.upper()))

                    result.append(" ".join(spoken))

                elif i < first_numeric:
                    result.append(" ".join(list(part.upper())))

                else:
                    result.append(part)

            return " ".join(result)

        text = code_pattern.sub(_replace_code, text)

    pattern = re.compile(
        r"(?P<keep>"
        r"(?i:\bISBN(?:-1[03])?\s*:?\s*\d(?:[- ]?\d){9,12}(?![\d-]))"
        r"|(?<![\w.])\d+(?:-\d+){2,4}(?!\w)"
        r"|(?<![\w.])\d{1,4}[./-]\d{1,2}[./-]\d{2,4}(?!\w)"
        r"|(?<![\w.])\d+(?:\.\d+){2,}(?!\w)"
        r"|(?<![\w:])\d{1,2}(?::\d{2}){2,}(?![\w:])"
        r")"
        r"|(?P<time>(?<![\w:.,])(?:[01]?\d|2[0-3]):[0-5]\d(?![\w:]))"
        r"|(?P<num>(?<![\w.,])(?:\d{1,3}(?:" + group_sep + r"\d{3})+|\d+)(?:" + decimal_sep + r"\d+)?(?!\w|[.,]\d))"
    )

    def _replace(match):
        raw = match.group(0)

        if match.group("keep"):
            return raw

        if match.group("time"):
            if not opts["times"]:
                return raw

            hour, minute = raw.split(":")
            hour_words = _number_to_words(int(hour), lang)

            if hour_words is None:
                return raw

            if minute == "00":
                return hour_words

            minute_words = _number_to_words(int(minute), lang)

            if minute_words is None:
                return raw

            if minute.startswith("0"):
                zero_words = _number_to_words(0, lang)

                if zero_words is None:
                    return raw

                minute_words = f"{zero_words} {minute_words}"

            return f"{hour_words} {minute_words}"

        if comma_decimal:
            int_part, _, frac = raw.partition(",")
            int_clean = re.sub(r"[ \u00a0\u202f.]", "", int_part)
        else:
            int_part, _, frac = raw.partition(".")
            int_clean = re.sub(r"[, \u00a0\u202f]", "", int_part)

        if len(int_clean) > 1 and int_clean.startswith("0"):
            return raw

        if frac:
            if not opts["decimals"] or len(int_clean) + len(frac) > 15:
                return raw

            value = float(f"{int_clean}.{frac}")

            if "e" in repr(value).lower():
                return raw

        else:
            if not opts["numbers"] or len(int_clean) > 15:
                return raw

            value = int(int_clean)

        words = _number_to_words(value, lang)
        return words if words else raw

    return pattern.sub(_replace, text)

def _normalize_text_for_tts(text: str) -> str:
    text = text.replace("\u2026", "...")
    def _fix_token(m: re.Match) -> str:
        token = m.group(0)
        alpha_chars = [c for c in token if c.isalpha()]
        if len(alpha_chars) >= 2 and all(c.isupper() for c in alpha_chars):
            return token.title()
        return token
    return re.sub(r"\S+", _fix_token, text)

def _trim_silence_wav(path: str) -> None:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    abs_audio = np.abs(audio)
    noise_floor = np.percentile(np.sort(abs_audio)[:max(1, len(abs_audio) // 10)], 95)
    threshold = max(noise_floor * 3, 0.005)
    above = np.where(abs_audio > threshold)[0]
    if len(above) == 0:
        return
    pad = int(sr * 0.01)
    start = max(0, above[0] - pad)
    end   = min(len(audio), above[-1] + pad)
    trimmed = audio[start:end]
    if len(trimmed) < sr * 0.1:
        return
    sf.write(path, trimmed, sr, subtype="PCM_16")

def _enhanced_fragments_sample_rate(fragments: List[Dict]) -> Optional[int]:
    best = 0
    for frag in fragments:
        if not frag.get("audio_enhanced"):
            continue
        path = frag.get("output_path")
        if not path or not os.path.isfile(path):
            continue
        try:
            rate = int(sf.info(path).samplerate)
        except Exception:
            continue
        best = max(best, rate)
    return best or None

def _peak_normalize(audio: np.ndarray, target_dbfs: float = -0.7) -> np.ndarray:
    if audio is None or len(audio) == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0:
        return audio
    gain = (10.0 ** (target_dbfs / 20.0)) / peak
    return np.ascontiguousarray(audio * gain, dtype=np.float32)

def _normalize_final(audio: np.ndarray, sr: int, use_ffmpeg: bool, target_dbfs: float = -0.7) -> np.ndarray:
    if audio is None or len(audio) == 0:
        return audio
    if use_ffmpeg and len(audio) >= sr * 3:
        tmp_in = tempfile.mktemp(suffix="_ln_in.wav")
        tmp_out = tempfile.mktemp(suffix="_ln_out.wav")
        try:
            sf.write(tmp_in, audio, sr, subtype="FLOAT")
            result = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", tmp_in,
                    "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,aresample={sr}",
                    "-c:a", "pcm_f32le", tmp_out,
                ],
                capture_output=True,
                timeout=600,
            )
            if result.returncode == 0:
                out, out_sr = sf.read(tmp_out, dtype="float32")
                if out.ndim > 1:
                    out = out.mean(axis=1)
                if int(out_sr) == int(sr) and len(out) > 0:
                    return np.ascontiguousarray(out, dtype=np.float32)
            logger.warning("loudnorm failed, falling back to peak normalization")
        except Exception as e:
            logger.warning(f"loudnorm error, falling back to peak normalization: {e}")
        finally:
            for p in (tmp_in, tmp_out):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass
    return _peak_normalize(audio, target_dbfs)

def _compute_trim_bounds(audio: np.ndarray, sr: int, aggressiveness: float):
    if aggressiveness <= 0.0 or len(audio) == 0:
        return 0, 0, 0, 0
    abs_audio   = np.abs(audio)
    noise_floor = np.percentile(np.sort(abs_audio)[:max(1, len(abs_audio) // 10)], 95)
    threshold   = max(noise_floor * (1.0 + aggressiveness * 0.5), aggressiveness * 0.001)
    above       = np.where(abs_audio > threshold)[0]
    if len(above) == 0:
        return 0, 0, 0, 0
    pad           = int(sr * 0.005)
    lead_samples  = max(0, above[0] - pad)
    trail_samples = max(0, len(audio) - 1 - above[-1] - pad)
    lead_ms       = int(lead_samples  / max(1, sr) * 1000)
    trail_ms      = int(trail_samples / max(1, sr) * 1000)
    return lead_ms, trail_ms, lead_samples, trail_samples


def _ref_audio_hash(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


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


def _video_audio_info_str(video_path: str) -> str:
    try:
        cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_streams", "-show_format", "-select_streams", "a", video_path
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=10)
        if result.returncode != 0:
            return ""
        data = json.loads(result.stdout.decode(errors="replace"))
        streams = data.get("streams", [])
        if not streams:
            return "No audio stream"
        s = streams[0]
        codec = s.get("codec_name", "unknown").upper()
        sr = int(s.get("sample_rate", 0))
        sr_str = f"{sr/1000:.1f} kHz" if sr >= 1000 else f"{sr} Hz"
        channels = s.get("channels", 0)
        ch_str = "Mono" if channels == 1 else "Stereo" if channels == 2 else f"{channels}ch"
        bit_depth = s.get("bits_per_raw_sample") or s.get("bits_per_sample") or ""
        if not bit_depth and codec in ("AAC", "MP3", "AC3", "EAC3"):
            bit_depth = "(lossy)"
        bit_str = f"{bit_depth}" if bit_depth else ""
        duration = float(s.get("duration", 0)) or float(data.get("format", {}).get("duration", 0))
        dur_str = _fmt(duration) if duration > 0 else ""
        bitrate = s.get("bit_rate") or data.get("format", {}).get("bit_rate")
        bitrate_str = ""
        if bitrate:
            br = int(bitrate)
            if br > 1000:
                bitrate_str = f"{br/1000:.0f} kbps"
            else:
                bitrate_str = f"{br} bps"
        parts = [ch_str, bit_str, sr_str, bitrate_str, codec, dur_str]
        return " • ".join(p for p in parts if p)
    except Exception:
        return ""
