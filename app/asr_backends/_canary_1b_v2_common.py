# _canary_1b_v2_common.py
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from huggingface_hub import snapshot_download

from asr_backends.whisperx_backend import _run_asr_script
from config import (
    CANARY_1B_V2_DIR, CANARY_1B_V2_MODEL_ID, CANARY_1B_V2_PYTHON,
    CANARY_1B_V2_REPO, CANARY_1B_V2_TIMEOUT_S, CANARY_1B_V2_SECONDS_PER_ITEM,
    STATE_DIR,
)
from tts_backends import InferenceError

logger = logging.getLogger(__name__)
DISPLAY_NAME = "NVIDIA Canary-1B-v2"
INSTALL_HINT = "install\\canary_1b_v2.bat"
LANGUAGES = {
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de",
    "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk",
    "sl", "es", "sv", "ru", "uk",
}


def models() -> List[Tuple[str, str]]:
    return [(CANARY_1B_V2_MODEL_ID, DISPLAY_NAME)]


def is_ready() -> Tuple[bool, str]:
    python_path = Path(CANARY_1B_V2_PYTHON)
    marker = Path(STATE_DIR) / "canary_1b_v2.ok"
    if not python_path.is_file():
        return False, f"Canary environment not found: {python_path}. Run {INSTALL_HINT}."
    if not marker.is_file():
        return False, f"Canary environment is incomplete. Run {INSTALL_HINT}."
    return True, ""


def model_downloaded() -> bool:
    folder = Path(CANARY_1B_V2_DIR)
    return (folder / "config.json").is_file() and any(folder.glob("*.safetensors"))


def is_alignment_ready() -> Tuple[bool, str]:
    ready, reason = is_ready()
    if not ready:
        return ready, reason
    marker = Path(STATE_DIR) / "canary_1b_v2_alignment.ok"
    if not marker.is_file():
        return False, "Canary ASR is installed, but NeMo timestamp support is not available in this environment. Run install\\canary_1b_v2.bat and verify that the optional NeMo ASR import succeeds."
    if not model_downloaded():
        return False, "Canary model is not downloaded. Use the ASR model download action first."
    return True, ""


def download_model(progress_cb: Optional[Callable] = None) -> None:
    folder = Path(CANARY_1B_V2_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(f"Downloading {DISPLAY_NAME}…", 0.0)
    snapshot_download(repo_id=CANARY_1B_V2_REPO, local_dir=str(folder), ignore_patterns=["*.msgpack", "*.h5", "*.nemo"])
    if not (folder / "config.json").is_file():
        raise InferenceError("Canary download is incomplete: config.json is missing.")
    if progress_cb:
        progress_cb(f"✓ {DISPLAY_NAME} downloaded!", 1.0)


_CANARY_ASR_SCRIPT = r"""
import json, os, sys, traceback
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd


def status(value): print('[status] ' + str(value), file=sys.stderr, flush=True)
def log(value): print(str(value), file=sys.stderr, flush=True)
def emit(obj): status('item:' + json.dumps(obj, ensure_ascii=False))

def normalize_lang(value):
    value = str(value or '').strip().lower()
    supported = {'bg','hr','cs','da','nl','en','et','fi','fr','de','el','hu','it','lv','lt','mt','pl','pt','ro','sk','sl','es','sv','ru','uk'}
    if not value:
        raise RuntimeError('Canary-1B-v2 requires an explicit language. Select the audio language instead of Auto-detect.')
    if value not in supported:
        raise RuntimeError('Canary-1B-v2 does not support language code: ' + value)
    return value

def read_audio(path, sr):
    audio, old_sr = sf.read(path, dtype='float32', always_2d=True)
    if audio.shape[0] == 0: raise RuntimeError('Audio file is empty.')
    audio = audio.mean(axis=1)
    if old_sr != sr:
        g = gcd(int(old_sr), int(sr))
        audio = resample_poly(audio, sr//g, int(old_sr)//g).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)

def main():
    input_json, cancel_flag, output_json = sys.argv[1:4]
    job = json.loads(Path(input_json).read_text(encoding='utf-8'))
    import torch
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
    model_dir = job['model_dir']
    device = 'cuda' if torch.cuda.is_available() and job.get('device','auto') != 'cpu' else 'cpu'
    status('Loading Canary processor and model…')
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, local_files_only=True, torch_dtype='auto')
    model.to(device).eval()
    sr = int(processor.feature_extractor.sampling_rate)
    results = []; cancelled = False
    for number, item in enumerate(job.get('items') or [], 1):
        if cancel_flag and os.path.exists(cancel_flag):
            cancelled = True; break
        entry = {'key': item['key'], 'ok': False, 'text': '', 'language': ''}
        try:
            lang = normalize_lang(item.get('language') or job.get('language') or 'en')
            audio = read_audio(item['audio_path'], sr)
            status(f'Transcribing {number}/{len(job["items"])} ({lang})…')
            inputs = processor.apply_transcription_request(audio=audio, source_language=lang, target_language=lang).to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=min(2048, max(256, int(len(audio)/sr*8))))
            decoded = processor.decode(generated, skip_special_tokens=True)
            text = str(decoded[0] if isinstance(decoded, (list, tuple)) else decoded).strip()
            entry.update({'ok': bool(text), 'text': text, 'language': lang})
            if not text: entry['error'] = 'Canary returned an empty transcript.'
        except Exception as exc:
            log(traceback.format_exc()); entry['error'] = str(exc)
            if device == 'cuda':
                try: torch.cuda.empty_cache()
                except Exception: pass
        results.append(entry); emit(entry)
    Path(output_json).write_text(json.dumps({'results':results,'cancelled':cancelled,'engine':'canary_1b_v2'}, ensure_ascii=False), encoding='utf-8')
    status('Canary ASR finished')

try: main()
except BaseException: traceback.print_exc(file=sys.stderr); sys.exit(1)
"""


def _run(items: List[Dict], task: str, model: str, language: str, status_cb, item_cb, cancel_flag: str, options=None) -> Dict:
    ready, reason = is_ready()
    if not ready:
        raise InferenceError(reason)
    if not model_downloaded():
        raise InferenceError("Canary model is not downloaded. Click 'Download model' first.")
    options = dict(options or {})
    input_fd, input_path = tempfile.mkstemp(suffix='.json', prefix='canary_in_')
    os.close(input_fd)
    try:
        payload = {
            'model_dir': str(CANARY_1B_V2_DIR),
            'items': [{'key': item['key'], 'audio_path': item['audio_path'], 'text': str(item.get('text') or ''), 'language': str(item.get('language') or language or '')} for item in items],
            'language': language or '', 'cancel_flag': str(cancel_flag or ''),
            'device': str(options.get('device') or 'auto'),
        }
        Path(input_path).write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        def on_status(message):
            if message.startswith('item:') and item_cb:
                try:
                    obj=json.loads(message[len('item:'):]); item_cb(int(obj.get('key',-1)),obj); return
                except Exception: logger.debug('Could not parse Canary item event.', exc_info=True)
            if status_cb: status_cb(message)
        timeout = int(CANARY_1B_V2_TIMEOUT_S) + int(CANARY_1B_V2_SECONDS_PER_ITEM) * len(items)
        result = _run_asr_script(
            _CANARY_ASR_SCRIPT, [input_path, cancel_flag or ''], timeout, None, on_status,
            python_path=CANARY_1B_V2_PYTHON, label='Canary-1B-v2', install_hint=INSTALL_HINT,
        )
        if not isinstance(result, dict): raise InferenceError('Canary returned an invalid result.')
        result.setdefault('engine', 'canary_1b_v2')
        return result
    finally:
        try: os.remove(input_path)
        except OSError: pass


def run_asr(items, model, status_cb, item_cb, cancel_flag):
    return _run(items, 'asr', model, '', status_cb, item_cb, cancel_flag)


_CANARY_ALIGN_SCRIPT = r"""
import json, os, sys, traceback, re, unicodedata
from pathlib import Path
from difflib import SequenceMatcher
import soundfile as sf

def status(value): print('[status] ' + str(value), file=sys.stderr, flush=True)
def norm(s): return ''.join(c for c in unicodedata.normalize('NFC', str(s or '')).casefold() if c.isalnum())
def main():
    input_json, cancel_flag, output_json = sys.argv[1:4]
    job=json.loads(Path(input_json).read_text(encoding='utf-8'))
    try:
        import torch
        from nemo.collections.asr.models import ASRModel
    except Exception as exc:
        raise RuntimeError('NeMo ASR is required for Canary timestamps. The Canary Transformers decoder does not emit word times; install the NeMo main branch using install\\canary_1b_v2.bat. Details: '+str(exc))
    model = ASRModel.from_pretrained(model_name='nvidia/canary-1b-v2')
    device='cuda' if torch.cuda.is_available() and job.get('device') != 'cpu' else 'cpu'
    if hasattr(model, 'to'): model=model.to(device)
    results=[]; cancelled=False
    for number,item in enumerate(job.get('items') or [],1):
        if cancel_flag and os.path.exists(cancel_flag): cancelled=True; break
        entry={'key':item['key'],'engine_id':'canary_1b_v2','ok':False,'device_used':device}
        try:
            lang=str(item.get('language') or job.get('language') or '').lower()
            if lang not in {'bg','hr','cs','da','nl','en','et','fi','fr','de','el','hu','it','lv','lt','mt','pl','pt','ro','sk','sl','es','sv','ru','uk'}:
                raise RuntimeError('Canary timestamp inference requires a supported explicit language code; received: ' + (lang or 'Auto-detect'))
            status(f'Canary timestamp inference {number}/{len(job["items"])} ({lang})…')
            try:
                pred=model.transcribe([item['audio_path']], source_lang=lang, target_lang=lang, timestamps=True, batch_size=1)
            except TypeError:
                pred=model.transcribe([item['audio_path']], source_lang=lang, target_lang=lang, timestamps=True)
            out=pred[0]
            hyp=str(getattr(out,'text', '') or '')
            timestamp=getattr(out,'timestamp',None) or {}
            word_rows=timestamp.get('word') or []
            asr_words=[]
            for row in word_rows:
                word=str(row.get('word') or row.get('text') or row.get('segment') or '').strip()
                start=row.get('start'); end=row.get('end')
                if word and isinstance(start,(int,float)) and isinstance(end,(int,float)) and float(end)>float(start):
                    asr_words.append({'word':word,'start':float(start),'end':float(end),'probability':None})
            reference=str(item.get('text') or '')
            ref_words=[m.group(0) for m in re.finditer(r'\S+',reference)]
            src_norm=[norm(w['word']) for w in asr_words]; ref_norm=[norm(w) for w in ref_words]
            matches={}
            for block in SequenceMatcher(None,ref_norm,src_norm,autojunk=False).get_matching_blocks():
                for delta in range(block.size): matches[block.a+delta]=block.b+delta
            word_scores=[]; timed=[]; unaligned=[]
            for i,word in enumerate(ref_words):
                src=asr_words[matches[i]] if i in matches else None
                start=src['start'] if src else None; end=src['end'] if src else None
                valid=start is not None and end is not None and end>start
                row={'index':i,'word':word,'score':None,'start':round(start,4) if valid else None,'end':round(end,4) if valid else None}
                word_scores.append(row)
                if valid: timed.append(row)
                else: unaligned.append(word)
            duration=float(sf.info(item['audio_path']).duration)
            if not timed: raise RuntimeError('No word timestamps could be mapped from the Canary hypothesis to the supplied text. Hypothesis: '+hyp[:400])
            first=next((r for r in word_scores if r['start'] is not None),timed[0]); last=next((r for r in reversed(word_scores) if r['end'] is not None),timed[-1])
            entry.update({'ok':True,'word_count':len(ref_words),'scored_count':0,'weak_words':[],'unaligned':unaligned,'word_scores':word_scores,'duration':round(duration,3),'leading_gap':round(max(0,float(first['start'])),3),'trailing_gap':round(max(0,duration-float(last['end'])),3),'first_word':ref_words[0] if ref_words else '','last_word':ref_words[-1] if ref_words else '','first_start':first['start'],'last_start':last['start'],'last_end':min(last['end'],duration),'mean':0.0,'median':0.0,'min_score':0.0,'alignment_method':'canary_asr_timestamp_projection','hypothesis':hyp,'note':'Canary timestamps come from NeMo ASR/auxiliary CTC timestamp inference and are mapped onto the supplied transcript. This is not an independent forced alignment of arbitrary text.'})
        except Exception as exc:
            entry['ok']=False; entry['error']=str(exc)
        results.append(entry); status('item:'+json.dumps(entry,ensure_ascii=False))
    Path(output_json).write_text(json.dumps({'results':results,'cancelled':cancelled,'engine':'canary_1b_v2'},ensure_ascii=False),encoding='utf-8')
    status('Canary timestamp alignment finished')
try: main()
except BaseException: traceback.print_exc(file=sys.stderr); sys.exit(1)
"""


def run_alignment(items, model, language, device, status_cb, item_cb, cancel_flag, options=None):
    ready, reason = is_alignment_ready()
    if not ready: raise InferenceError(reason)
    if not model_downloaded(): raise InferenceError('Canary model is not downloaded.')
    input_fd,input_path=tempfile.mkstemp(suffix='.json',prefix='canary_align_in_'); os.close(input_fd)
    try:
        payload={'items':[{'key':x['key'],'audio_path':x['audio_path'],'text':str(x.get('text') or ''),'language':str(x.get('language') or language or '')} for x in items], 'language':language or '','device':device or 'auto','cancel_flag':cancel_flag or ''}
        Path(input_path).write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
        def on_status(message):
            if message.startswith('item:') and item_cb:
                try: obj=json.loads(message[5:]); item_cb(int(obj.get('key',-1)),obj); return
                except Exception: logger.debug('Could not parse Canary alignment item event.',exc_info=True)
            if status_cb: status_cb(message)
        result=_run_asr_script(_CANARY_ALIGN_SCRIPT,[input_path,cancel_flag or ''],int(CANARY_1B_V2_TIMEOUT_S)+int(CANARY_1B_V2_SECONDS_PER_ITEM)*len(items),None,on_status,python_path=CANARY_1B_V2_PYTHON,label='Canary timestamps',install_hint=INSTALL_HINT)
        if not isinstance(result,dict): raise InferenceError('Canary timestamp alignment returned invalid data.')
        result.setdefault('engine','canary_1b_v2')
        for item in result.get('results') or []:
            item.setdefault('engine_id','canary_1b_v2')
            item.setdefault('engine_name','NVIDIA Canary-1B-v2 timestamp projection')
        return result
    finally:
        try: os.remove(input_path)
        except OSError: pass
