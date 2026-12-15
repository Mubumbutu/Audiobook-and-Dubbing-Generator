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


def _normalised_speaker_turns(source_segments: Sequence[Dict[str, Any]]) -> List[Tuple[float, float, str]]:
    intervals: List[Tuple[float, float, str]] = []
    for raw in source_segments or []:
        if not isinstance(raw, dict):
            continue
        speaker = str(raw.get("speaker") or "").strip()
        start = finite_float(raw.get("start"))
        end = finite_float(raw.get("end"))
        if not speaker or start is None or end is None or end <= start:
            continue
        intervals.append((max(0.0, start), end, speaker))
    if not intervals:
        return []
    intervals.sort(key=lambda item: (item[0], item[1]))
    boundaries = sorted({value for start, end, _ in intervals for value in (start, end)})
    turns: List[Tuple[float, float, str]] = []
    pointer = 0
    active: List[Tuple[float, float, str]] = []
    for index in range(len(boundaries) - 1):
        left = boundaries[index]
        right = boundaries[index + 1]
        while pointer < len(intervals) and intervals[pointer][0] <= left:
            active.append(intervals[pointer])
            pointer += 1
        active = [item for item in active if item[1] > left]
        if right <= left or not active:
            continue
        winner = max(active, key=lambda item: (item[1] - item[0], item[0], item[2]))
        if turns and turns[-1][2] == winner[2] and abs(turns[-1][1] - left) < 1e-6:
            turns[-1] = (turns[-1][0], right, winner[2])
        else:
            turns.append((left, right, winner[2]))
    return turns


def smooth_speaker_segments(
    source_segments: Sequence[Dict[str, Any]],
    *,
    merge_gap: float = 0.25,
) -> List[Dict[str, Any]]:
    turns = _normalised_speaker_turns(source_segments)
    if not turns:
        return []
    merge_gap = max(0.0, finite_float(merge_gap) or 0.0)
    merged: List[Tuple[float, float, str]] = []
    for start, end, speaker in turns:
        if merged and merged[-1][2] == speaker and start - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end), speaker)
        else:
            merged.append((start, end, speaker))
    return [
        {"start": round(start, 4), "end": round(end, 4), "speaker": speaker}
        for start, end, speaker in merged
    ]


def _turn_index(turns: Sequence[Tuple[float, float, str]], moment: float) -> int:
    low, high, index = 0, len(turns) - 1, -1
    while low <= high:
        middle = (low + high) // 2
        if turns[middle][0] <= moment:
            index = middle
            low = middle + 1
        else:
            high = middle - 1
    return index


def _speaker_at_time(turns: Sequence[Tuple[float, float, str]], moment: float) -> Optional[str]:
    if not turns:
        return None
    index = _turn_index(turns, moment)
    if index >= 0 and moment <= turns[index][1]:
        return turns[index][2]
    return None


def _nearest_speaker(
    turns: Sequence[Tuple[float, float, str]],
    moment: float,
    max_distance: float = 0.75,
) -> Optional[str]:
    if not turns:
        return None
    inside = _speaker_at_time(turns, moment)
    if inside:
        return inside
    index = _turn_index(turns, moment)
    candidates: List[Tuple[float, float, str]] = []
    if index >= 0:
        candidates.append(turns[index])
    if index + 1 < len(turns):
        candidates.append(turns[index + 1])
    if not candidates:
        return None
    nearest = min(candidates, key=lambda turn: min(abs(moment - turn[0]), abs(moment - turn[1])))
    distance = min(abs(moment - nearest[0]), abs(moment - nearest[1]))
    return nearest[2] if distance <= max_distance else None


def _resolve_word_speakers(
    rows: Sequence[Dict[str, Any]],
    turns: Sequence[Tuple[float, float, str]],
) -> List[Dict[str, Any]]:
    resolved: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        speaker = str(item.get("speaker") or "").strip()
        if not speaker and turns:
            start = finite_float(item.get("start"))
            end = finite_float(item.get("end"))
            if start is not None and end is not None and end > start:
                speaker = _speaker_at_time(turns, (start + end) / 2.0) or ""
        if speaker:
            item["speaker"] = speaker
        else:
            item.pop("speaker", None)
        resolved.append(item)
    return resolved


def _speaker_set(rows: Sequence[Dict[str, Any]]) -> set:
    labels = set()
    for row in rows:
        speaker = str(row.get("speaker") or "").strip()
        if speaker:
            labels.add(speaker)
    return labels


def _speakers_compatible(first: Sequence[Dict[str, Any]], second: Sequence[Dict[str, Any]]) -> bool:
    left = _speaker_set(first)
    right = _speaker_set(second)
    return not left or not right or left == right


def split_segments_by_speaker(
    segments: Sequence[Dict[str, Any]],
    source_segments: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    turns = _normalised_speaker_turns(source_segments)
    output: List[Dict[str, Any]] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        words = [
            row for row in (segment.get("words") or [])
            if isinstance(row, dict) and str(row.get("word") or "").strip()
        ]
        resolved = _resolve_word_speakers(words, turns)
        pieces: List[Dict[str, Any]] = []
        leading: List[Dict[str, Any]] = []
        for row in resolved:
            start = finite_float(row.get("start"))
            end = finite_float(row.get("end"))
            if start is None or end is None or end <= start:
                if pieces:
                    pieces[-1]["words"].append(row)
                else:
                    leading.append(row)
                continue
            speaker = str(row.get("speaker") or "").strip()
            if not pieces:
                pieces.append({"speaker": speaker, "words": [row]})
                continue
            current_speaker = str(pieces[-1]["speaker"] or "")
            if speaker and current_speaker and speaker != current_speaker:
                pieces.append({"speaker": speaker, "words": [row]})
            else:
                pieces[-1]["words"].append(row)
                if speaker and not current_speaker:
                    pieces[-1]["speaker"] = speaker
        if not pieces:
            output.append(dict(segment))
            continue
        if leading:
            pieces[0]["words"] = leading + pieces[0]["words"]
        segment_start = finite_float(segment.get("start"))
        segment_end = finite_float(segment.get("end"))
        fallback_speaker = str(segment.get("speaker") or "").strip()
        if len(pieces) == 1:
            row = dict(segment)
            row["words"] = [dict(item) for item in pieces[0]["words"]]
            speaker = str(pieces[0]["speaker"] or "").strip() or fallback_speaker
            if not speaker and segment_start is not None and segment_end is not None:
                speaker = _nearest_speaker(
                    turns,
                    (segment_start + segment_end) / 2.0,
                    float("inf"),
                ) or ""
            if speaker:
                row["speaker"] = speaker
            output.append(row)
            continue
        for piece in pieces:
            group = piece["words"]
            starts = [finite_float(item.get("start")) for item in group]
            starts = [value for value in starts if value is not None]
            ends = [finite_float(item.get("end")) for item in group]
            ends = [value for value in ends if value is not None]
            if not starts or not ends:
                continue
            piece_start = min(starts)
            piece_end = max(ends)
            if segment_start is not None and segment_end is not None and segment_end > segment_start:
                clamped_start = max(segment_start, piece_start)
                clamped_end = min(segment_end, piece_end)
                if clamped_end > clamped_start:
                    piece_start, piece_end = clamped_start, clamped_end
            if piece_end <= piece_start:
                continue
            text = " ".join(str(item.get("word") or "").strip() for item in group).strip()
            if not text:
                continue
            speaker = str(piece["speaker"] or "").strip() or fallback_speaker
            if not speaker:
                speaker = _nearest_speaker(
                    turns,
                    (piece_start + piece_end) / 2.0,
                    float("inf"),
                ) or ""
            row = dict(segment)
            row["start"] = round(max(0.0, piece_start), 4)
            row["end"] = round(piece_end, 4)
            row["text"] = text
            row["words"] = [dict(item) for item in group]
            if speaker:
                row["speaker"] = speaker
            else:
                row.pop("speaker", None)
            output.append(row)
    return output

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
    split_by_speaker: bool = False,
) -> List[Dict[str, Any]]:
    """Convert aligned word rows into subtitle/TTS segments.

    Unaligned transcript tokens are retained and attached to a neighbouring
    timed segment. No timestamps are fabricated for individual words.
    With split_by_speaker enabled a confirmed speaker change ends a segment
    and short fragments are never merged across different speakers.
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
    if split_by_speaker:
        rows = _resolve_word_speakers(rows, _normalised_speaker_turns(source_segments))
    groups: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    current_speaker = ""
    pattern_index = 0
    for row in rows:
        row_speaker = str(row.get("speaker") or "").strip() if split_by_speaker else ""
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
            if row_speaker and current_speaker and row_speaker != current_speaker:
                should_break = True
            if should_break:
                groups.append(current)
                current = []
                current_speaker = ""
                if mode != "tts":
                    pattern_index += 1
        current.append(row)
        if row_speaker:
            current_speaker = row_speaker
    if current:
        groups.append(current)
    index = 0
    while index < len(groups):
        start, end = _timed_bounds(groups[index])
        if start is None or end is None or end <= start:
            if len(groups) == 1:
                raise RuntimeError("Alignment returned no usable timestamps for any word.")
            neighbours: List[int] = []
            if index + 1 < len(groups):
                neighbours.append(index + 1)
            if index > 0:
                neighbours.append(index - 1)
            target_index = neighbours[0]
            if split_by_speaker:
                for neighbour in neighbours:
                    if _speakers_compatible(groups[index], groups[neighbour]):
                        target_index = neighbour
                        break
            if target_index > index:
                groups[target_index] = groups[index] + groups[target_index]
                groups.pop(index)
            else:
                groups[target_index].extend(groups[index])
                groups.pop(index)
                index = max(0, target_index)
            continue
        index += 1
    index = 0
    while index < len(groups) and len(groups) > 1 and min_segment > 0:
        start, end = _timed_bounds(groups[index])
        if start is None or end is None or end - start >= min_segment:
            index += 1
            continue
        if index + 1 < len(groups):
            next_start, _ = _timed_bounds(groups[index + 1])
            gap = next_start - end if next_start is not None else 0.0
            if gap <= pause_limit and (not split_by_speaker or _speakers_compatible(groups[index], groups[index + 1])):
                groups[index].extend(groups.pop(index + 1))
                continue
        if index > 0:
            prev_start, prev_end = _timed_bounds(groups[index - 1])
            gap = start - prev_end if prev_end is not None else 0.0
            if gap <= pause_limit and (not split_by_speaker or _speakers_compatible(groups[index - 1], groups[index])):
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
        speaker = ""
        if split_by_speaker:
            speakers = _speaker_set(group)
            if len(speakers) == 1:
                speaker = next(iter(speakers))
        if not speaker:
            speaker = _speaker_for_interval(start, end, source_segments) or ""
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
