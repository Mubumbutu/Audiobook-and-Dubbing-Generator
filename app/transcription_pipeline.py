"""Shared ASR/alignment data contract and audio preparation helpers.

This module intentionally has no Qt or model-runtime imports so its data
normalisation and segmentation functions can be tested independently.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

TARGET_SAMPLE_RATE = 16000


def finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _normalise_word(row: Any, index: int = 0) -> Optional[Dict[str, Any]]:
    if isinstance(row, str):
        token = row.strip()
        if not token:
            return None
        return {"index": index, "word": token, "score": None, "start": None, "end": None}
    if not isinstance(row, dict):
        return None

    token = str(row.get("word") or row.get("text") or row.get("token") or "").strip()
    if not token:
        return None

    start = finite_float(row.get("start"))
    end = finite_float(row.get("end"))
    if start is None or end is None or start < 0 or end <= start:
        start = end = None

    score = finite_float(row.get("score"))
    if score is None:
        score = finite_float(row.get("probability"))

    result: Dict[str, Any] = {
        "index": int(row.get("index", index)) if str(row.get("index", index)).lstrip("-+").isdigit() else index,
        "word": token,
        "score": score,
        "start": round(start, 4) if start is not None else None,
        "end": round(end, 4) if end is not None else None,
    }
    speaker = row.get("speaker")
    if speaker not in (None, ""):
        result["speaker"] = str(speaker)
    return result


def normalise_words(rows: Any) -> List[Dict[str, Any]]:
    if not isinstance(rows, (list, tuple)):
        return []
    result: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        normalised = _normalise_word(row, index)
        if normalised is not None:
            result.append(normalised)
    return result


def _segment_words(segment: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = segment.get("words")
    if not rows:
        rows = segment.get("word_scores")
    return normalise_words(rows)


def normalise_asr_entry(
    entry: Dict[str, Any],
    duration: float,
    default_language: str = "",
) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Return (text, language, segments) from any supported ASR result shape.

    ASR systems that return only text receive one coarse, whole-item segment.
    Its endpoints describe the audio span, not word-level alignment.
    """
    if not isinstance(entry, dict):
        raise RuntimeError("ASR returned an invalid item result.")
    if entry.get("ok") is False:
        raise RuntimeError(str(entry.get("error") or "ASR transcription failed."))

    language = str(entry.get("language") or default_language or "").strip()
    text = str(entry.get("text") or "").strip()
    raw_segments = entry.get("segments")
    segments: List[Dict[str, Any]] = []

    if isinstance(raw_segments, dict):
        raw_segments = [raw_segments]
    if isinstance(raw_segments, (list, tuple)):
        for raw in raw_segments:
            if not isinstance(raw, dict):
                continue
            segment_text = str(raw.get("text") or "").strip()
            words = _segment_words(raw)
            start = finite_float(raw.get("start"))
            end = finite_float(raw.get("end"))
            timed = [word for word in words if word.get("start") is not None and word.get("end") is not None]
            if start is None and timed:
                start = min(float(word["start"]) for word in timed)
            if end is None and timed:
                end = max(float(word["end"]) for word in timed)
            if start is None:
                start = 0.0
            if duration > 0:
                start = min(float(duration), max(0.0, float(start)))
                if end is not None:
                    end = min(float(duration), max(0.0, float(end)))
            if end is None or end <= start:
                if duration > start:
                    end = float(duration)
                else:
                    continue
            if not segment_text and words:
                segment_text = " ".join(word["word"] for word in words)
            if not segment_text:
                continue
            segment: Dict[str, Any] = {
                "text": segment_text,
                "start": max(0.0, float(start)),
                "end": min(float(duration), float(end)) if duration > 0 else float(end),
                "words": words,
            }
            if raw.get("speaker") not in (None, ""):
                segment["speaker"] = str(raw["speaker"])
            segments.append(segment)

    if not text and segments:
        text = " ".join(segment["text"] for segment in segments).strip()

    if not segments:
        top_words = normalise_words(entry.get("words") or entry.get("word_scores") or [])
        if not text and top_words:
            text = " ".join(word["word"] for word in top_words).strip()
        if top_words:
            timed = [word for word in top_words if word.get("start") is not None and word.get("end") is not None]
            start = min((float(word["start"]) for word in timed), default=0.0)
            end = max((float(word["end"]) for word in timed), default=float(duration))
            if end <= start:
                end = max(float(duration), start + 0.01)
            segments = [{"text": text, "start": start, "end": end, "words": top_words}]
        elif text:
            # Coarse fallback only. The selected alignment engine will produce
            # actual word times before subtitle segmentation.
            segments = [{"text": text, "start": 0.0, "end": max(0.01, float(duration)), "words": []}]

    if not text:
        raise RuntimeError("ASR returned neither transcript text nor usable segments.")
    return text, language, segments


def extract_alignment_words(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Accept words, word_scores, or nested segment.words alignment formats."""
    if not isinstance(entry, dict):
        return []
    for key in ("word_scores", "words"):
        words = normalise_words(entry.get(key))
        if words:
            return words
    raw_segments = entry.get("segments")
    if isinstance(raw_segments, dict):
        raw_segments = [raw_segments]
    if isinstance(raw_segments, (list, tuple)):
        words: List[Dict[str, Any]] = []
        for segment in raw_segments:
            if isinstance(segment, dict):
                words.extend(_segment_words(segment))
        if words:
            return words
    return []


def _timed_bounds(words: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    starts = [float(row["start"]) for row in words if row.get("start") is not None]
    ends = [float(row["end"]) for row in words if row.get("end") is not None]
    return (min(starts) if starts else None, max(ends) if ends else None)


def _terminal_punctuation(token: str) -> bool:
    return str(token or "").rstrip('"\'”’)]}»').endswith((".", "!", "?", "…", "。", "！", "？"))


def _speaker_for_interval(start: float, end: float, source_segments: Sequence[Dict[str, Any]]) -> Optional[str]:
    overlap_by_speaker: Dict[str, float] = {}
    for segment in source_segments:
        speaker = segment.get("speaker")
        seg_start = finite_float(segment.get("start"))
        seg_end = finite_float(segment.get("end"))
        if speaker in (None, "") or seg_start is None or seg_end is None:
            continue
        overlap = max(0.0, min(end, seg_end) - max(start, seg_start))
        if overlap:
            key = str(speaker)
            overlap_by_speaker[key] = overlap_by_speaker.get(key, 0.0) + overlap
    return max(overlap_by_speaker, key=overlap_by_speaker.get) if overlap_by_speaker else None


def build_timed_segments(
    words: Sequence[Dict[str, Any]],
    *,
    duration: float,
    word_pattern: Optional[Sequence[int]] = None,
    min_pause: float = 0.6,
    min_duration: float = 1.0,
    max_line_length: int = 42,
    segmentation_mode: str = "standard",
    source_segments: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Convert aligned word rows into subtitle/TTS segments.

    Unaligned transcript tokens are retained and attached to a neighbouring
    timed segment. No timestamps are fabricated for individual words.
    """
    rows = [row for row in words if isinstance(row, dict) and str(row.get("word") or "").strip()]
    if not rows:
        raise RuntimeError("The selected Alignment Engine returned no word-level data.")

    pattern = [int(value) for value in (word_pattern or [3, 4]) if int(value) > 0] or [3, 4]
    pause_limit = max(0.0, finite_float(min_pause) or 0.6)
    min_segment = max(0.0, finite_float(min_duration) or 0.0)
    line_limit = max(1, int(max_line_length or 42))
    mode = str(segmentation_mode or "standard").lower()
    source_segments = list(source_segments or [])

    groups: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    pattern_index = 0

    for row in rows:
        if current:
            current_start, current_end = _timed_bounds(current)
            row_start = finite_float(row.get("start"))
            previous_token = str(current[-1].get("word") or "")
            current_text = " ".join(str(item.get("word") or "") for item in current)
            next_text = (current_text + " " + str(row.get("word") or "")).strip()
            pause = (row_start - current_end) if row_start is not None and current_end is not None else 0.0

            should_break = pause >= pause_limit and pause_limit > 0
            if mode == "tts":
                should_break = should_break or _terminal_punctuation(previous_token)
            else:
                target = pattern[pattern_index % len(pattern)]
                should_break = should_break or _terminal_punctuation(previous_token)
                should_break = should_break or len(current) >= target
                should_break = should_break or len(next_text) > line_limit

            if should_break:
                groups.append(current)
                current = []
                if mode != "tts":
                    pattern_index += 1
        current.append(row)
    if current:
        groups.append(current)

    # Join any group with no timing to an adjacent timed group so no transcript
    # words disappear from the final subtitle text.
    index = 0
    while index < len(groups):
        start, end = _timed_bounds(groups[index])
        if start is None or end is None or end <= start:
            if len(groups) == 1:
                raise RuntimeError("Alignment returned no usable timestamps for any word.")
            if index + 1 < len(groups):
                groups[index + 1] = groups[index] + groups[index + 1]
                groups.pop(index)
            else:
                groups[index - 1].extend(groups[index])
                groups.pop(index)
                index = max(0, index - 1)
            continue
        index += 1

    # Merge very short subtitle fragments where doing so does not cross a
    # substantial silence. This also keeps the configured minimum duration useful.
    index = 0
    while index < len(groups) and len(groups) > 1 and min_segment > 0:
        start, end = _timed_bounds(groups[index])
        if start is None or end is None or end - start >= min_segment:
            index += 1
            continue
        if index + 1 < len(groups):
            next_start, _ = _timed_bounds(groups[index + 1])
            gap = next_start - end if next_start is not None else 0.0
            if gap <= pause_limit:
                groups[index].extend(groups.pop(index + 1))
                continue
        if index > 0:
            prev_start, prev_end = _timed_bounds(groups[index - 1])
            gap = start - prev_end if prev_end is not None else 0.0
            if gap <= pause_limit:
                groups[index - 1].extend(groups.pop(index))
                index -= 1
                continue
        index += 1

    output: List[Dict[str, Any]] = []
    for group in groups:
        start, end = _timed_bounds(group)
        if start is None or end is None or end <= start:
            continue
        start = max(0.0, start)
        end = min(float(duration), end) if duration > 0 else end
        if end <= start:
            continue
        text = " ".join(str(row.get("word") or "").strip() for row in group).strip()
        if not text:
            continue
        segment: Dict[str, Any] = {
            "start": round(start, 4),
            "end": round(end, 4),
            "text": text,
            "words": [dict(row) for row in group],
        }
        speaker = _speaker_for_interval(start, end, source_segments)
        if speaker:
            segment["speaker"] = speaker
        output.append(segment)

    if not output:
        raise RuntimeError("Alignment returned no usable timed subtitle segments.")
    return output


def fallback_segments(
    segments: Sequence[Dict[str, Any]],
    *,
    duration: float,
    offset: float = 0.0,
) -> List[Dict[str, Any]]:
    """Use native ASR segment timing when no separate alignment is selected."""
    output: List[Dict[str, Any]] = []
    for raw in segments:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text") or "").strip()
        if not text:
            continue
        start = finite_float(raw.get("start"))
        end = finite_float(raw.get("end"))
        if start is None:
            start = 0.0
        if end is None or end <= start:
            end = float(duration)
        start += offset
        end += offset
        row: Dict[str, Any] = {
            "start": max(0.0, start),
            "end": max(max(0.0, start) + 0.001, end),
            "text": text,
            "words": normalise_words(raw.get("words") or []),
        }
        if raw.get("speaker") not in (None, ""):
            row["speaker"] = str(raw["speaker"])
        output.append(row)
    if not output:
        raise RuntimeError("ASR returned no segments that can be used for output.")
    return output


def resolve_audio_ranges(
    duration: float,
    include_ranges: Optional[Sequence[Tuple[float, float]]] = None,
    exclude_ranges: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[Tuple[float, float]]:
    """Return clipped, merged time ranges. Included ranges take precedence."""
    duration = max(0.0, float(duration))
    if duration <= 0:
        raise RuntimeError("Could not determine a positive audio duration.")

    def clean(ranges: Optional[Sequence[Tuple[float, float]]]) -> List[Tuple[float, float]]:
        cleaned = []
        for pair in ranges or []:
            try:
                start, end = float(pair[0]), float(pair[1])
            except (TypeError, ValueError, IndexError):
                continue
            if not math.isfinite(start) or not math.isfinite(end):
                continue
            start = max(0.0, min(duration, start))
            end = max(0.0, min(duration, end))
            if end - start >= 0.02:
                cleaned.append((start, end))
        cleaned.sort()
        merged: List[Tuple[float, float]] = []
        for start, end in cleaned:
            if merged and start <= merged[-1][1] + 0.01:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    includes = clean(include_ranges)
    if includes:
        return includes

    excludes = clean(exclude_ranges)
    if not excludes:
        return [(0.0, duration)]

    included: List[Tuple[float, float]] = []
    cursor = 0.0
    for start, end in excludes:
        if start > cursor + 0.02:
            included.append((cursor, start))
        cursor = max(cursor, end)
    if duration > cursor + 0.02:
        included.append((cursor, duration))
    if not included:
        raise RuntimeError("The excluded regions cover the entire audio file.")
    return included


def prepare_audio_file(source_path: str, destination_path: str) -> Tuple[str, float]:
    """Convert audio/video input to mono 16-kHz PCM WAV for every backend."""
    source = str(Path(source_path).expanduser().resolve())
    destination = str(Path(destination_path).resolve())
    Path(destination).parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    ffmpeg_error: Optional[str] = None
    if ffmpeg:
        command = [
            ffmpeg, "-nostdin", "-y", "-v", "error", "-i", source,
            "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE),
            "-c:a", "pcm_s16le", destination,
        ]
        try:
            completed = subprocess.run(command, capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", timeout=1800)
            if completed.returncode == 0 and Path(destination).is_file() and Path(destination).stat().st_size > 44:
                import soundfile as sf
                duration = float(sf.info(destination).duration)
                if math.isfinite(duration) and duration > 0:
                    return destination, duration
            ffmpeg_error = (completed.stderr or "FFmpeg produced no audio output.").strip()
        except (OSError, subprocess.SubprocessError) as exc:
            ffmpeg_error = str(exc)

    try:
        import numpy as np
        import soundfile as sf
        from math import gcd
        from scipy.signal import resample_poly

        audio, sample_rate = sf.read(source, dtype="float32", always_2d=True)
        if audio.shape[0] == 0:
            raise RuntimeError("The selected file contains no audio samples.")
        audio = np.nan_to_num(audio.mean(axis=1), copy=False)
        if int(sample_rate) != TARGET_SAMPLE_RATE:
            divisor = gcd(int(sample_rate), TARGET_SAMPLE_RATE)
            audio = resample_poly(audio, TARGET_SAMPLE_RATE // divisor,
                                  int(sample_rate) // divisor).astype(np.float32)
        sf.write(destination, np.asarray(audio, dtype=np.float32), TARGET_SAMPLE_RATE, subtype="PCM_16")
        duration = len(audio) / float(TARGET_SAMPLE_RATE)
        if duration <= 0:
            raise RuntimeError("The selected file contains no audio samples.")
        return destination, duration
    except Exception as exc:
        details = f"\nFFmpeg: {ffmpeg_error}" if ffmpeg_error else ""
        raise RuntimeError(
            "Could not prepare the selected audio/video file. Make sure it contains an audio track "
            "and that FFmpeg or SoundFile can decode it. " + str(exc) + details
        ) from exc


def crop_audio_file(source_path: str, destination_path: str, start: float, end: float) -> str:
    import soundfile as sf

    audio, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
    first = max(0, min(len(audio), int(math.floor(float(start) * sample_rate))))
    last = max(first, min(len(audio), int(math.ceil(float(end) * sample_rate))))
    if last - first < 320:
        raise RuntimeError("A selected audio region is too short to transcribe (less than 20 ms).")
    sf.write(destination_path, audio[first:last], sample_rate, subtype="PCM_16")
    return destination_path


def seconds_to_srt_time(seconds: Any) -> str:
    value = finite_float(seconds)
    if value is None:
        value = 0.0
    milliseconds_total = max(0, int(round(value * 1000.0)))
    hours, remainder = divmod(milliseconds_total, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds_value, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds_value:02d},{milliseconds:03d}"
