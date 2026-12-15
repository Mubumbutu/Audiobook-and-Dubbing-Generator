# transcribe_engines.py
"""ASR + selected Alignment Engine transcription pipeline.

The worker normalises every ASR backend result, aligns a complete transcript
against the matching audio item, and converts all supported aligner output
shapes to the same word/segment contract.
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import QThread, pyqtSignal

from asr_engines import get_engine as get_asr_engine, registered_engines as registered_asr_engines
from alignment_engines import get_engine as get_alignment_engine, registered_engines as registered_alignment_engines
from diarize_engines import get_engine as get_diarize_engine, registered_engines as registered_diarize_engines
from speech_extractor_engines import extract_with_engine
from transcription_pipeline import (
    _speaker_for_interval,
    build_timed_segments,
    crop_audio_file,
    extract_alignment_words,
    fallback_segments,
    finite_float,
    normalise_asr_entry,
    prepare_audio_file,
    resolve_audio_ranges,
    seconds_to_srt_time,
    smooth_speaker_segments,
    split_segments_by_speaker,
)

logger = logging.getLogger(__name__)


class TranscribeConfig:
    """Configuration for transcription."""

    def __init__(
        self,
        asr_engine_id: str,
        asr_model: str,
        alignment_engine_id: str,
        alignment_model: str,
        device: str = "cpu",
        language: str = "",
        word_pattern: List[int] = None,
        min_pause: float = 0.6,
        min_duration: float = 1.0,
        max_line_length: int = 42,
        segmentation_mode: str = "standard",
        speaker_labels: bool = False,
        extract_speech: bool = False,
        speech_engine_id: str = "",
        speech_model_id: str = "",
        diarize_engine_id: str = "",
        diarize_model: str = "",
        hf_token=None,
    ):
        self.asr_engine_id = asr_engine_id
        self.asr_model = asr_model
        self.alignment_engine_id = alignment_engine_id
        self.alignment_model = alignment_model
        self.device = device
        self.language = language
        self.word_pattern = word_pattern or [3, 4]
        self.min_pause = min_pause
        self.min_duration = min_duration
        self.max_line_length = max_line_length
        self.segmentation_mode = segmentation_mode
        self.speaker_labels = speaker_labels
        self.extract_speech = extract_speech
        self.speech_engine_id = speech_engine_id
        self.speech_model_id = speech_model_id
        self.diarize_engine_id = diarize_engine_id
        self.diarize_model = diarize_model
        self.hf_token = hf_token


class TranscribeResult:
    """Normalised transcription result consumed by the dialog and exporters."""

    def __init__(self):
        self.segments: List[Dict] = []
        self.text: str = ""
        self.srt_content: str = ""
        self.txt_content: str = ""


def _index_key(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _result_entries(result: Dict) -> List[Dict]:
    if not isinstance(result, dict):
        return []
    entries = result.get("results") or []
    if isinstance(entries, dict):
        # Some older plug-ins return a single result dictionary rather than a list.
        if "key" in entries or "ok" in entries or "text" in entries:
            return [entries]
        expanded = []
        for key, value in entries.items():
            if isinstance(value, dict):
                value = dict(value)
                value.setdefault("key", key)
                expanded.append(value)
        return expanded
    if isinstance(entries, (list, tuple)):
        return [entry for entry in entries if isinstance(entry, dict)]
    return []


def _entries_by_key(result: Dict, captured: Dict[int, Dict], expected_keys: List[int]) -> Dict[int, Dict]:
    found: Dict[int, Dict] = {}
    for entry in _result_entries(result):
        key = _index_key(entry.get("key"))
        if key is None and len(expected_keys) == 1:
            key = expected_keys[0]
        if key is not None:
            found[key] = entry
    for key, entry in captured.items():
        found.setdefault(key, entry)
    if len(expected_keys) == 1 and expected_keys[0] not in found:
        entries = _result_entries(result)
        if len(entries) == 1:
            found[expected_keys[0]] = entries[0]
    return found


def _cohere_rebuild_cjk_segment_text(segments: List[Dict], language: str, transcript: str) -> None:
    language_code = str(language or "").lower().replace("_", "-").split("-")[0]
    has_cjk = language_code in {"ja", "zh"} or any(
        0x3040 <= ord(char) <= 0x30FF
        or 0x3400 <= ord(char) <= 0x4DBF
        or 0x4E00 <= ord(char) <= 0x9FFF
        or 0xF900 <= ord(char) <= 0xFAFF
        for char in str(transcript or "")
    )
    if not has_cjk:
        return
    for segment in segments:
        words = segment.get("words") or []
        if words:
            segment["text"] = "".join(
                str(word.get("word") or "") for word in words
            ).strip()


def _with_offset(segment: Dict, offset: float) -> Dict:
    row = dict(segment)
    row["start"] = float(row.get("start", 0.0)) + offset
    row["end"] = float(row.get("end", 0.0)) + offset
    words = []
    for word in row.get("words") or []:
        word_row = dict(word)
        if word_row.get("start") is not None:
            word_row["start"] = float(word_row["start"]) + offset
        if word_row.get("end") is not None:
            word_row["end"] = float(word_row["end"]) + offset
        words.append(word_row)
    row["words"] = words
    return row


def _resolve_hf_token(config: "TranscribeConfig") -> Optional[str]:
    token = getattr(config, "hf_token", None)
    if callable(token):
        token = token()
    token = str(token or "").strip()
    if token:
        return token
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = str(os.environ.get(name) or "").strip()
        if value:
            return value
    try:
        from huggingface_hub import get_token

        return str(get_token() or "").strip() or None
    except Exception:
        return None


def _diarize_speaker_segments(config: "TranscribeConfig", audio_path: str, status_cb) -> List[Dict]:
    token = _resolve_hf_token(config)
    explicit_id = str(config.diarize_engine_id or "").strip()
    candidates = []
    if explicit_id:
        engine = get_diarize_engine(explicit_id)
        if engine is None:
            raise RuntimeError(f"Diarization engine not found: {explicit_id}")
        candidates.append(engine)
    else:
        preferred = get_diarize_engine(str(config.asr_engine_id or ""))
        if preferred is not None:
            candidates.append(preferred)
        for engine in registered_diarize_engines():
            if engine is not preferred:
                candidates.append(engine)

    language = str(config.language or "").strip()
    if language == "auto":
        language = ""

    last_reason = "No diarization engine is available."
    for engine in candidates:
        model = str((config.diarize_model if explicit_id else "") or engine.default_model() or "")
        ready, reason = engine.is_ready()
        if not ready:
            last_reason = reason
            continue
        if engine.requires_hf_token and not token:
            last_reason = f"{engine.display_name} requires a HuggingFace token."
            continue
        if engine.supports_download and not engine.is_model_downloaded(model):
            last_reason = f"{engine.display_name} model '{model}' is not downloaded."
            continue

        status_cb(f"Starting {engine.display_name} diarization…")
        result = engine.diarize(audio_path, model, status_cb, token, language)
        if not isinstance(result, dict):
            raise RuntimeError(f"{engine.display_name} returned an invalid diarization result.")

        segments: List[Dict] = []
        for raw in result.get("segments") or []:
            if not isinstance(raw, dict):
                continue
            speaker = str(raw.get("speaker") or "").strip()
            start = finite_float(raw.get("start"))
            end = finite_float(raw.get("end"))
            if speaker and start is not None and end is not None and end > start:
                segments.append({"start": start, "end": end, "speaker": speaker})
        if not segments:
            raise RuntimeError(f"{engine.display_name} returned no speaker segments.")
        return segments

    raise RuntimeError("Speaker labels could not be generated. " + last_reason)

class TranscribeWorker(QThread):
    """Full transcription worker with a stable ASR/alignment data contract."""

    progress = pyqtSignal(float, str)
    finished = pyqtSignal(TranscribeResult)
    error = pyqtSignal(str)

    def __init__(
        self,
        audio_path: str,
        config: TranscribeConfig,
        include_ranges: Optional[List[Tuple[float, float]]] = None,
        exclude_ranges: Optional[List[Tuple[float, float]]] = None,
    ):
        super().__init__()
        self.audio_path = audio_path
        self.config = config
        self.include_ranges = include_ranges
        self.exclude_ranges = exclude_ranges
        self._cancelled = False
        self._cancel_flag = ""

    def request_cancel(self) -> None:
        self._cancelled = True
        if self._cancel_flag:
            try:
                with open(self._cancel_flag, "w", encoding="utf-8"):
                    pass
            except OSError:
                logger.debug("Could not create transcription cancellation flag.", exc_info=True)

    def _cancel_requested(self) -> bool:
        return bool(self._cancelled or (self._cancel_flag and os.path.exists(self._cancel_flag)))

    def _emit_status(self, fraction: float, message: str) -> None:
        if not self._cancel_requested():
            self.progress.emit(float(fraction), str(message))

    def run(self) -> None:
        flag_path = ""
        try:
            flag_fd, flag_path = tempfile.mkstemp(suffix=".flag", prefix="transcribe_cancel_")
            os.close(flag_fd)
            os.unlink(flag_path)
            self._cancel_flag = flag_path
            if self._cancelled:
                Path(flag_path).write_text("cancel", encoding="utf-8")
            result = TranscribeResult()
            self._emit_status(0.02, "Preparing audio…")
            asr_engine = get_asr_engine(self.config.asr_engine_id)
            if asr_engine is None:
                raise RuntimeError(f"ASR engine not found: {self.config.asr_engine_id}")
            with tempfile.TemporaryDirectory(prefix="audio_tools_transcribe_") as work_dir:
                prepared_audio, total_duration = prepare_audio_file(
                    self.audio_path,
                    str(Path(work_dir) / "source_16k_mono.wav"),
                )
                if self.config.extract_speech:
                    self._emit_status(0.04, "Extracting speech…")
                    extraction_dir = Path(work_dir) / "speech_extraction"
                    extraction_dir.mkdir(parents=True, exist_ok=True)
                    extraction = extract_with_engine(
                        engine_id=self.config.speech_engine_id,
                        model_id=self.config.speech_model_id,
                        input_path=prepared_audio,
                        output_dir=str(extraction_dir),
                        device=str(self.config.device or "auto"),
                        status_cb=lambda message: self._emit_status(0.06, str(message)),
                        want_no_speech=False,
                    )
                    if self._cancel_requested():
                        raise RuntimeError("Transcription cancelled")
                    prepared_audio, total_duration = prepare_audio_file(
                        str(extraction["speech"]),
                        str(Path(work_dir) / "speech_16k_mono.wav"),
                    )
                ranges = resolve_audio_ranges(
                    total_duration,
                    self.include_ranges,
                    self.exclude_ranges,
                )
                audio_items: List[Dict] = []
                for index, (start, end) in enumerate(ranges):
                    if self._cancel_requested():
                        raise RuntimeError("Transcription cancelled")
                    if len(ranges) == 1 and start <= 0.001 and end >= total_duration - 0.001:
                        item_audio_path = prepared_audio
                    else:
                        item_audio_path = str(Path(work_dir) / f"region_{index:04d}.wav")
                        crop_audio_file(prepared_audio, item_audio_path, start, end)
                    audio_items.append({
                        "key": index,
                        "audio_path": item_audio_path,
                        "language": str(self.config.language or ""),
                        "offset": float(start),
                        "duration": float(end - start),
                    })
                self._emit_status(0.08, f"Starting {asr_engine.display_name} transcription…")
                asr_captured: Dict[int, Dict] = {}

                def asr_status_cb(message):
                    self._emit_status(0.25, str(message))

                def asr_item_cb(key, obj):
                    normalized_key = _index_key(key)
                    if normalized_key is not None and isinstance(obj, dict):
                        asr_captured[normalized_key] = obj

                asr_result = asr_engine.transcribe(
                    [
                        {"key": item["key"], "audio_path": item["audio_path"], "language": item["language"]}
                        for item in audio_items
                    ],
                    self.config.asr_model,
                    asr_status_cb,
                    asr_item_cb,
                    flag_path,
                )
                if self._cancel_requested() or (isinstance(asr_result, dict) and asr_result.get("cancelled")):
                    raise RuntimeError("Transcription cancelled")
                if not isinstance(asr_result, dict):
                    raise RuntimeError("ASR returned an invalid result object.")
                asr_by_key = _entries_by_key(
                    asr_result,
                    asr_captured,
                    [item["key"] for item in audio_items],
                )
                prepared_entries: Dict[int, Dict] = {}
                transcript_parts: List[str] = []
                source_speaker_segments: List[Dict] = []
                for item in audio_items:
                    key = item["key"]
                    asr_entry = asr_by_key.get(key)
                    if asr_entry is None:
                        raise RuntimeError(f"ASR returned no result for audio region {key + 1}.")
                    text, detected_language, native_segments = normalise_asr_entry(
                        asr_entry,
                        item["duration"],
                        str(self.config.language or ""),
                    )
                    if not text:
                        raise RuntimeError(f"ASR returned empty text for audio region {key + 1}.")
                    prepared_entries[key] = {
                        "text": text,
                        "language": detected_language,
                        "segments": native_segments,
                        "unaligned_words": list(asr_entry.get("unaligned_words") or []),
                    }
                    transcript_parts.append(text)
                    for segment in native_segments:
                        if segment.get("speaker"):
                            source_speaker_segments.append(_with_offset(segment, item["offset"]))
                transcript_text = " ".join(part for part in transcript_parts if part).strip()
                if not transcript_text:
                    raise RuntimeError("ASR returned an empty transcript.")
                if self.config.speaker_labels and not source_speaker_segments:
                    self._emit_status(0.40, "Detecting speakers…")
                    source_speaker_segments = _diarize_speaker_segments(
                        self.config,
                        prepared_audio,
                        lambda message: self._emit_status(0.42, str(message)),
                    )
                    if self._cancel_requested():
                        raise RuntimeError("Transcription cancelled")
                if self.config.speaker_labels and source_speaker_segments:
                    source_speaker_segments = smooth_speaker_segments(source_speaker_segments)
                alignment_engine_id = str(self.config.alignment_engine_id or "").strip()
                alignment_engine = get_alignment_engine(alignment_engine_id) if alignment_engine_id else None
                if alignment_engine_id and alignment_engine is None:
                    raise RuntimeError(f"Alignment Engine not found: {alignment_engine_id}")

                native_timestamp_words: Dict[int, List[Dict]] = {}
                use_native_alignment = (
                    str(self.config.asr_engine_id or "") == "cohere_transcribe_2"
                    and alignment_engine_id == "cohere_transcribe_2"
                )
                if use_native_alignment:
                    for item in audio_items:
                        prepared = prepared_entries[item["key"]]
                        words = [
                            dict(word)
                            for segment in prepared.get("segments") or []
                            for word in segment.get("words") or []
                            if isinstance(word, dict)
                        ]
                        if prepared.get("unaligned_words") or not words or any(
                            finite_float(word.get("start")) is None
                            or finite_float(word.get("end")) is None
                            or float(word.get("end")) <= float(word.get("start"))
                            for word in words
                        ):
                            use_native_alignment = False
                            native_timestamp_words.clear()
                            break
                        native_timestamp_words[item["key"]] = words
                    if use_native_alignment and len(native_timestamp_words) == len(audio_items):
                        self._emit_status(0.48, "Using Cohere Transcribe 2 native word timestamps…")
                    else:
                        use_native_alignment = False

                final_segments: List[Dict] = []
                if alignment_engine is not None and not use_native_alignment:
                    self._emit_status(0.48, f"Starting {alignment_engine.display_name}…")
                    alignment_items = []
                    for item in audio_items:
                        asr_entry = prepared_entries[item["key"]]
                        alignment_items.append({
                            "key": item["key"],
                            "audio_path": item["audio_path"],
                            "text": asr_entry["text"],
                            "language": asr_entry["language"] or str(self.config.language or ""),
                            "start": 0.0,
                            "end": item["duration"],
                        })
                    alignment_captured: Dict[int, Dict] = {}

                    def alignment_status_cb(message):
                        self._emit_status(0.72, str(message))

                    def alignment_item_cb(key, obj):
                        normalized_key = _index_key(key)
                        if normalized_key is not None and isinstance(obj, dict):
                            alignment_captured[normalized_key] = obj

                    selected_model = str(
                        self.config.alignment_model or alignment_engine.default_model() or ""
                    )
                    alignment_result = alignment_engine.align(
                        alignment_items,
                        selected_model,
                        str(self.config.language or ""),
                        str(self.config.device or "cpu"),
                        alignment_status_cb,
                        alignment_item_cb,
                        flag_path,
                        {"strict_edges": False},
                    )
                    if self._cancel_requested() or (
                        isinstance(alignment_result, dict) and alignment_result.get("cancelled")
                    ):
                        raise RuntimeError("Alignment cancelled")
                    if not isinstance(alignment_result, dict):
                        raise RuntimeError("Alignment Engine returned an invalid result object.")
                    alignment_by_key = _entries_by_key(
                        alignment_result,
                        alignment_captured,
                        [item["key"] for item in audio_items],
                    )
                    for item in audio_items:
                        key = item["key"]
                        alignment_entry = alignment_by_key.get(key)
                        if alignment_entry is None:
                            raise RuntimeError(
                                f"{alignment_engine.display_name} returned no result for audio region {key + 1}."
                            )
                        if alignment_entry.get("ok") is False:
                            raise RuntimeError(
                                str(alignment_entry.get("error") or "Word-level alignment failed.")
                            )
                        if alignment_engine_id == "cohere_transcribe_2" and alignment_entry.get("unaligned_words"):
                            self._emit_status(
                                0.76,
                                f"Cohere could not timestamp every word in region {key + 1}; keeping the full transcript with segment-level timing."
                            )
                            fallback = fallback_segments(
                                [{
                                    "text": prepared_entries[key]["text"],
                                    "start": 0.0,
                                    "end": item["duration"],
                                }],
                                duration=item["duration"],
                                offset=0.0,
                            )
                            final_segments.extend(
                                _with_offset(segment, item["offset"])
                                for segment in fallback
                            )
                            continue
                        aligned_words = extract_alignment_words(alignment_entry)
                        if not aligned_words:
                            raise RuntimeError(
                                f"{alignment_engine.display_name} returned no word-level timestamps "
                                f"for audio region {key + 1}. Check that the selected engine supports "
                                "the transcript language and this audio format."
                            )
                        offset = float(item["offset"])
                        for word in aligned_words:
                            if word.get("start") is not None:
                                word["start"] = float(word["start"]) + offset
                            if word.get("end") is not None:
                                word["end"] = float(word["end"]) + offset
                        region_segments = build_timed_segments(
                            aligned_words,
                            duration=total_duration,
                            word_pattern=self.config.word_pattern,
                            min_pause=self.config.min_pause,
                            min_duration=self.config.min_duration,
                            max_line_length=self.config.max_line_length,
                            segmentation_mode=self.config.segmentation_mode,
                            source_segments=source_speaker_segments,
                            split_by_speaker=self.config.speaker_labels,
                        )
                        if alignment_engine_id == "cohere_transcribe_2":
                            _cohere_rebuild_cjk_segment_text(
                                region_segments,
                                prepared_entries[key]["language"] or self.config.language,
                                prepared_entries[key]["text"],
                            )
                        final_segments.extend(region_segments)
                else:
                    for item in audio_items:
                        if use_native_alignment:
                            offset = float(item["offset"])
                            words = []
                            for raw_word in native_timestamp_words[item["key"]]:
                                word = dict(raw_word)
                                word["start"] = float(word["start"]) + offset
                                word["end"] = float(word["end"]) + offset
                                words.append(word)
                            region_segments = build_timed_segments(
                                words,
                                duration=total_duration,
                                word_pattern=self.config.word_pattern,
                                min_pause=self.config.min_pause,
                                min_duration=self.config.min_duration,
                                max_line_length=self.config.max_line_length,
                                segmentation_mode=self.config.segmentation_mode,
                                source_segments=source_speaker_segments,
                                split_by_speaker=self.config.speaker_labels,
                            )
                            _cohere_rebuild_cjk_segment_text(
                                region_segments,
                                prepared_entries[item["key"]]["language"] or self.config.language,
                                prepared_entries[item["key"]]["text"],
                            )
                            final_segments.extend(region_segments)
                        else:
                            native = prepared_entries[item["key"]]["segments"]
                            region_segments = fallback_segments(
                                native,
                                duration=item["duration"],
                                offset=0.0,
                            )
                            final_segments.extend(
                                _with_offset(segment, item["offset"])
                                for segment in region_segments
                            )
                if self._cancel_requested():
                    raise RuntimeError("Transcription cancelled")
                final_segments = [
                    segment for segment in final_segments
                    if isinstance(segment, dict)
                    and str(segment.get("text") or "").strip()
                    and float(segment.get("end", 0.0)) > float(segment.get("start", 0.0))
                ]
                if self.config.speaker_labels and source_speaker_segments:
                    final_segments = split_segments_by_speaker(final_segments, source_speaker_segments)
                    for segment in final_segments:
                        if str(segment.get("speaker") or "").strip():
                            continue
                        speaker = _speaker_for_interval(
                            float(segment.get("start", 0.0)),
                            float(segment.get("end", 0.0)),
                            source_speaker_segments,
                        )
                        if speaker:
                            segment["speaker"] = speaker
                final_segments.sort(key=lambda segment: (float(segment.get("start", 0.0)), float(segment.get("end", 0.0))))
                if not final_segments:
                    raise RuntimeError("The pipeline produced no timed output segments.")
                result.segments = final_segments
                result.text = " ".join(str(segment.get("text") or "").strip() for segment in final_segments).strip()
                self._emit_status(0.90, "Building SRT and TXT output…")
                srt_lines: List[str] = []
                txt_lines: List[str] = ["#TTS-TXT VIDEO v1"]
                for number, segment in enumerate(final_segments, 1):
                    start_s = max(0.0, float(segment.get("start", 0.0)))
                    end_s = max(start_s, float(segment.get("end", start_s)))
                    text = str(segment.get("text") or "").strip()
                    srt_lines.extend([
                        str(number),
                        f"{seconds_to_srt_time(start_s)} --> {seconds_to_srt_time(end_s)}",
                        text,
                        "",
                    ])
                    start_cs = int(round(start_s * 100))
                    end_cs = int(round(end_s * 100))
                    speaker = str(segment.get("speaker") or "").strip()
                    if self.config.speaker_labels and speaker:
                        txt_lines.append(f"[{start_cs}][{end_cs}][{speaker}]{text}")
                    else:
                        txt_lines.append(f"[{start_cs}][{end_cs}]{text}")
                result.srt_content = "\n".join(srt_lines)
                result.txt_content = "\n".join(txt_lines)
            self._emit_status(1.0, "Transcription complete")
            self.finished.emit(result)
        except Exception as exc:
            logger.exception("Transcription failed")
            self.error.emit(str(exc) or exc.__class__.__name__)
        finally:
            if flag_path:
                try:
                    if os.path.exists(flag_path):
                        os.remove(flag_path)
                except OSError:
                    logger.debug("Could not remove transcription cancel flag.", exc_info=True)
            self._cancel_flag = ""

    @staticmethod
    def _seconds_to_srt_time(seconds: float) -> str:
        return seconds_to_srt_time(seconds)


def get_compatible_engines() -> List[Tuple[str, str, List[str]]]:
    """Return registered ASR engines and currently registered aligner choices."""
    alignment_engines = registered_alignment_engines()
    compatible_ids = [engine.engine_id for engine in alignment_engines]
    return [
        (engine.engine_id, engine.display_name, list(compatible_ids))
        for engine in registered_asr_engines()
    ]
