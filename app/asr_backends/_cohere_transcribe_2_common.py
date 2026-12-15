import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from huggingface_hub import snapshot_download

from asr_backends.whisperx_backend import _run_asr_script
from config import (
    COHERE_TRANSCRIBE_2_DIR,
    COHERE_TRANSCRIBE_2_MODEL_ID,
    COHERE_TRANSCRIBE_2_PYTHON,
    COHERE_TRANSCRIBE_2_REPO,
    COHERE_TRANSCRIBE_2_SECONDS_PER_ITEM,
    COHERE_TRANSCRIBE_2_TIMEOUT_S,
    STATE_DIR,
)
from tts_backends import InferenceError

logger = logging.getLogger(__name__)

DISPLAY_NAME = "Cohere Transcribe 2"
INSTALL_HINT = "install\\cohere_transcribe_2.bat"
SUPPORTED_LANGUAGES = [
    ("Arabic", "ar"),
    ("Chinese (Mandarin)", "zh"),
    ("Dutch", "nl"),
    ("English", "en"),
    ("French", "fr"),
    ("German", "de"),
    ("Greek", "el"),
    ("Italian", "it"),
    ("Japanese", "ja"),
    ("Korean", "ko"),
    ("Polish", "pl"),
    ("Portuguese", "pt"),
    ("Spanish", "es"),
    ("Vietnamese", "vi"),
]


def models() -> List[Tuple[str, str]]:
    return [(COHERE_TRANSCRIBE_2_MODEL_ID, "Cohere Transcribe 2 (2B)")]


def is_ready() -> Tuple[bool, str]:
    python_path = Path(COHERE_TRANSCRIBE_2_PYTHON)
    marker = Path(STATE_DIR) / "cohere_transcribe_2.ok"
    if not python_path.is_file():
        return False, f"Cohere Transcribe 2 environment not found: {python_path}. Run {INSTALL_HINT}."
    if not marker.is_file():
        return False, f"Cohere Transcribe 2 installation is incomplete. Run {INSTALL_HINT}."
    return True, ""


def model_downloaded() -> bool:
    folder = Path(COHERE_TRANSCRIBE_2_DIR)
    return (folder / "config.json").is_file() and any(folder.glob("*.safetensors"))


def download_model(progress_cb: Optional[Callable] = None) -> None:
    folder = Path(COHERE_TRANSCRIBE_2_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(f"Downloading {DISPLAY_NAME}…", 0.0)
    snapshot_download(
        repo_id=COHERE_TRANSCRIBE_2_REPO,
        local_dir=str(folder),
    )
    if not model_downloaded():
        raise InferenceError("Cohere Transcribe 2 download is incomplete: model weights or config are missing.")
    if progress_cb:
        progress_cb(f"✓ {DISPLAY_NAME} downloaded!", 1.0)


_COHERE_SCRIPT = r"""
import json
import os
import sys
import traceback
from pathlib import Path


def status(message):
    print('[status] ' + str(message), file=sys.stderr, flush=True)


def log(message):
    print(str(message), file=sys.stderr, flush=True)


def emit_item(item):
    status('item:' + json.dumps(item, ensure_ascii=False))


def first_result(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def select_device(torch, requested):
    requested = str(requested or 'auto').lower()
    if requested == 'cpu':
        return 'cpu'
    if requested in {'cuda', 'auto'} and torch.cuda.is_available():
        return 'cuda'
    if requested == 'cuda':
        status('CUDA is unavailable; using CPU.')
    return 'cpu'


def load_runtime(model_dir, requested_device):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = select_device(torch, requested_device)
    status('Loading Cohere Transcribe 2 processor…')
    processor = AutoProcessor.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    status('Loading Cohere Transcribe 2 model…')
    if device == 'cuda':
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_dir,
            torch_dtype='auto',
            device_map='auto',
            local_files_only=True,
            use_kernels=False,
        )
    else:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_dir,
            torch_dtype='auto',
            local_files_only=True,
            use_kernels=False,
        )
        model.to(device)
    model.eval()
    return torch, processor, model, device


def extract_words(alignment):
    value = first_result(alignment)
    if not isinstance(value, dict):
        return [], []
    chunks = value.get('chunks') or []
    words = []
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue
        word = str(chunk.get('text') or chunk.get('word') or '').strip()
        timestamp = chunk.get('timestamp')
        if not word or not isinstance(timestamp, (list, tuple)) or len(timestamp) < 2:
            continue
        try:
            start = float(timestamp[0])
            end = float(timestamp[1])
        except (TypeError, ValueError, OverflowError):
            continue
        if end <= start or start < 0:
            continue
        words.append({
            'index': index,
            'word': word,
            'start': round(start, 4),
            'end': round(end, 4),
            'probability': None,
        })
    unaligned = value.get('unaligned_words') or []
    return words, unaligned


def run_asr_item(torch, processor, model, item, transcript_mode):
    language = str(item.get('language') or '').strip().lower() or None
    inputs = processor.apply_transcription_request(
        str(item['audio_path']),
        language=language,
        transcript_mode=transcript_mode,
    ).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        outputs = model.generate(**inputs, return_alignment_logits=True)
    decoded = processor.decode(
        outputs.sequences,
        skip_special_tokens=True,
        audio_chunk_index=inputs.get('audio_chunk_index'),
    )
    transcript = str(first_result(decoded) or '').strip()
    alignment = processor.align_word_timestamps(
        decoded,
        outputs.alignment_logits,
        inputs['attention_mask'],
        language=language,
        audio_chunk_index=inputs.get('audio_chunk_index'),
    )
    words, unaligned = extract_words(alignment)
    segments = []
    timed = [word for word in words if word.get('start') is not None and word.get('end') is not None]
    if transcript and timed:
        segments.append({
            'text': transcript,
            'start': min(word['start'] for word in timed),
            'end': max(word['end'] for word in timed),
            'words': words,
        })
    return {
        'text': transcript,
        'language': language or '',
        'segments': segments,
        'words': words,
        'unaligned_words': unaligned,
    }


def run_alignment_item(torch, processor, model, item):
    language = str(item.get('language') or '').strip().lower() or None
    transcript = str(item.get('text') or '').strip()
    if not transcript:
        raise RuntimeError('A transcript is required for forced alignment.')
    inputs = processor.apply_transcription_request(
        str(item['audio_path']),
        language=language,
    ).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        encoder_outputs = model.model.encoder(
            inputs['input_features'],
            attention_mask=inputs['attention_mask'],
            output_hidden_states=True,
        )
        alignment_logits = model.get_alignment_logits(
            encoder_outputs,
            inputs['input_features'],
            inputs['attention_mask'],
        )
    alignment = processor.align_word_timestamps(
        transcript,
        alignment_logits,
        inputs['attention_mask'],
        language=language,
        audio_chunk_index=inputs.get('audio_chunk_index'),
    )
    words, unaligned = extract_words(alignment)
    return {
        'words': words,
        'unaligned_words': unaligned,
        'alignment_error': first_result(alignment).get('alignment_error') if isinstance(first_result(alignment), dict) else None,
    }


def main():
    input_json, cancel_flag, output_json = sys.argv[1:4]
    job = json.loads(Path(input_json).read_text(encoding='utf-8'))
    mode = str(job.get('mode') or 'asr').lower()
    items = list(job.get('items') or [])
    results = []
    cancelled = False
    torch = processor = model = None
    device = 'cpu'
    try:
        torch, processor, model, device = load_runtime(
            job['model_dir'],
            job.get('device', 'auto'),
        )
        status('Cohere Transcribe 2 running on ' + device + '.')
        total = len(items)
        transcript_mode = str(job.get('transcript_mode') or 'verbatim')
        for number, item in enumerate(items, 1):
            if cancel_flag and os.path.exists(cancel_flag):
                cancelled = True
                break
            entry = {
                'key': item['key'],
                'ok': False,
                'text': '',
                'language': str(item.get('language') or ''),
                'device_used': device,
                'engine': 'cohere_transcribe_2',
            }
            try:
                status(('Transcribing ' if mode == 'asr' else 'Aligning ') + str(number) + '/' + str(total) + '…')
                if mode == 'asr':
                    result = run_asr_item(torch, processor, model, item, transcript_mode)
                    entry.update(result)
                    entry['ok'] = bool(entry.get('text'))
                    if not entry['ok']:
                        entry['error'] = 'Cohere Transcribe 2 returned an empty transcript.'
                elif mode == 'align':
                    result = run_alignment_item(torch, processor, model, item)
                    entry.update(result)
                    entry['ok'] = bool(entry.get('words'))
                    if not entry['ok']:
                        entry['error'] = 'Cohere Transcribe 2 returned no aligned words.'
                else:
                    raise RuntimeError('Unknown Cohere operation: ' + mode)
            except Exception as exc:
                log(traceback.format_exc())
                entry['error'] = str(exc)
                if torch is not None and device == 'cuda':
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
            results.append(entry)
            emit_item(entry)
    finally:
        if torch is not None and device == 'cuda':
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        try:
            del model
        except Exception:
            pass
    Path(output_json).write_text(
        json.dumps({'results': results, 'cancelled': cancelled, 'engine': 'cohere_transcribe_2'}, ensure_ascii=False),
        encoding='utf-8',
    )
    status('Cohere Transcribe 2 finished.')


try:
    main()
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)
"""


def _run(
    items: List[Dict],
    mode: str,
    status_cb,
    item_cb,
    cancel_flag: str,
    device: str = "auto",
    transcript_mode: str = "verbatim",
) -> Dict:
    ready, reason = is_ready()
    if not ready:
        raise InferenceError(reason)
    if not model_downloaded():
        raise InferenceError(
            "Cohere Transcribe 2 model is not downloaded. Run install\\cohere_transcribe_2.bat or download the model first."
        )
    if not items:
        return {"results": [], "cancelled": False, "engine": "cohere_transcribe_2"}

    fd, input_path = tempfile.mkstemp(suffix=".json", prefix="cohere_transcribe_2_in_")
    os.close(fd)
    try:
        payload = {
            "model_dir": str(COHERE_TRANSCRIBE_2_DIR),
            "mode": str(mode),
            "device": str(device or "auto").lower(),
            "transcript_mode": str(transcript_mode or "verbatim"),
            "items": [
                {
                    "key": item["key"],
                    "audio_path": str(item["audio_path"]),
                    "text": str(item.get("text") or ""),
                    "language": str(item.get("language") or ""),
                }
                for item in items
            ],
        }
        Path(input_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        def on_status(message: str) -> None:
            if message.startswith("item:"):
                try:
                    value = json.loads(message[len("item:"):])
                    if item_cb:
                        item_cb(int(value.get("key", -1)), value)
                    return
                except Exception:
                    logger.debug("Could not parse Cohere item event.", exc_info=True)
            if status_cb:
                status_cb(message)

        timeout = int(COHERE_TRANSCRIBE_2_TIMEOUT_S) + int(COHERE_TRANSCRIBE_2_SECONDS_PER_ITEM) * len(items)
        result = _run_asr_script(
            _COHERE_SCRIPT,
            [input_path, cancel_flag or ""],
            timeout,
            None,
            on_status,
            python_path=COHERE_TRANSCRIBE_2_PYTHON,
            label=DISPLAY_NAME,
            install_hint=INSTALL_HINT,
        )
        if not isinstance(result, dict):
            raise InferenceError("Cohere Transcribe 2 returned an invalid result.")
        result.setdefault("engine", "cohere_transcribe_2")
        return result
    finally:
        try:
            if os.path.exists(input_path):
                os.remove(input_path)
        except OSError:
            logger.debug("Could not remove Cohere input JSON.", exc_info=True)


def run_asr(items, model, status_cb, item_cb, cancel_flag):
    return _run(items, "asr", status_cb, item_cb, cancel_flag, device="auto")


def run_alignment(items, model, language, device, status_cb, item_cb, cancel_flag, options=None):
    return _run(items, "align", status_cb, item_cb, cancel_flag, device=device)
