import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import traceback
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

try:
    from PyQt6.QtCore import QThread, pyqtSignal
except Exception:
    QThread = None
    pyqtSignal = None

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
NER_BACKENDS_DIR = APP_DIR / "ner_backends"


def _resolve_root_dir() -> Path:
    override = os.environ.get("NER_ROOT_DIR", "").strip()
    if override:
        return Path(override)
    return APP_DIR.parent


ROOT_DIR = _resolve_root_dir()
STATE_DIR = ROOT_DIR / "state"
NER_VENV_DIR = ROOT_DIR / "venvs" / "venv_gliner_multi_2_1"
NER_PYTHON = NER_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
NER_MODELS_DIR = ROOT_DIR / "models" / "ner"
NER_HF_CACHE_DIR = NER_MODELS_DIR / "hf_cache"
NER_SETTINGS_FILE = NER_MODELS_DIR / "ner_settings.json"
LEGACY_NER_SETTINGS_FILE = ROOT_DIR / "ner_settings.json"

NER_TIMEOUT_S = 900
NER_SECONDS_PER_ITEM = 2
NER_BATCH_SIZE = 16
NER_CANCEL_GRACE_S = 10
NER_INSTALL_HINT = "Run install\\install_ner.bat and select GLiNER multilingual v2.1."

DEFAULT_PROVIDER_ID = "gliner_multi_2_1"
PROVIDER_MODULES = ("ner_backends.gliner_multi_2_1_backend",)
DEVICE_CHOICES = ("cpu", "cuda")
DEFAULT_THRESHOLD = 0.5
ENTITY_FULL_COVERAGE = 0.8

CANONICAL_LABELS = ("PERSON", "ORG", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART")


class NerError(Exception):
    pass


@dataclass
class NerSettings:
    enabled: bool = False
    provider: str = DEFAULT_PROVIDER_ID
    model: str = ""
    device: str = "cpu"
    threshold: float = DEFAULT_THRESHOLD

    def normalized(self) -> "NerSettings":
        device = str(self.device or "cpu").strip().lower()
        if device not in DEVICE_CHOICES:
            device = "cpu"
        try:
            threshold = float(self.threshold)
        except (TypeError, ValueError):
            threshold = DEFAULT_THRESHOLD
        if not math.isfinite(threshold):
            threshold = DEFAULT_THRESHOLD
        threshold = min(0.95, max(0.05, threshold))
        return NerSettings(
            enabled=bool(self.enabled),
            provider=str(self.provider or DEFAULT_PROVIDER_ID).strip() or DEFAULT_PROVIDER_ID,
            model=str(self.model or "").strip(),
            device=device,
            threshold=round(threshold, 3),
        )


def load_settings() -> NerSettings:
    settings_file = NER_SETTINGS_FILE
    migrate_legacy = False
    if not settings_file.exists() and LEGACY_NER_SETTINGS_FILE.is_file():
        settings_file = LEGACY_NER_SETTINGS_FILE
        migrate_legacy = True
    try:
        with open(settings_file, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return NerSettings()
        known = {key: data[key] for key in asdict(NerSettings()) if key in data}
        settings = NerSettings(**known).normalized()
        if migrate_legacy and save_settings(settings):
            try:
                LEGACY_NER_SETTINGS_FILE.unlink()
            except OSError:
                logger.warning("Legacy NER settings file could not be removed: %s", LEGACY_NER_SETTINGS_FILE)
        return settings
    except FileNotFoundError:
        return NerSettings()
    except Exception as exc:
        logger.warning("NER settings could not be read: %s", exc)
        return NerSettings()


def save_settings(settings: NerSettings) -> bool:
    tmp_path = None
    try:
        payload = asdict(settings.normalized())
        NER_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            suffix=".tmp", prefix="ner_settings_", dir=str(NER_SETTINGS_FILE.parent)
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_path, NER_SETTINGS_FILE)
        tmp_path = None
        return True
    except Exception as exc:
        logger.warning("NER settings could not be saved: %s", exc)
        return False
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _confidence_value(raw: Dict) -> Optional[float]:
    for key in ("confidence", "score"):
        value = raw.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                return min(1.0, max(0.0, number))
    return None


def standardize_entities(
    text: str,
    raw_entities,
    label_map: Optional[Dict[str, str]] = None,
    min_confidence: float = 0.0,
) -> List[Dict]:
    text = text or ""
    label_map = {str(k).strip().lower(): str(v) for k, v in (label_map or {}).items()}
    candidates: List[Dict] = []

    for raw in raw_entities or []:
        if not isinstance(raw, dict):
            continue
        start, end = raw.get("start"), raw.get("end")
        if isinstance(start, bool) or isinstance(end, bool):
            continue
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if not 0 <= start < end <= len(text):
            continue

        claimed = raw.get("text")
        if isinstance(claimed, str) and claimed and text[start:end] != claimed:
            first = text.find(claimed)
            if first < 0 or text.find(claimed, first + 1) >= 0:
                continue
            start, end = first, first + len(claimed)

        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        span = text[start:end]
        if not span or not any(ch.isalnum() for ch in span):
            continue

        confidence = _confidence_value(raw)
        if confidence is None or confidence < min_confidence:
            continue

        label_raw = str(raw.get("label") or "").strip()
        if not label_raw:
            continue
        label = label_map.get(label_raw.lower(), label_raw.upper().replace(" ", "_"))

        candidates.append({
            "text": span,
            "label": label,
            "start": start,
            "end": end,
            "confidence": round(confidence, 4),
        })

    candidates.sort(key=lambda e: (-e["confidence"], -(e["end"] - e["start"]), e["start"]))
    kept: List[Dict] = []
    for entity in candidates:
        if any(entity["start"] < k["end"] and entity["end"] > k["start"] for k in kept):
            continue
        kept.append(entity)
    kept.sort(key=lambda e: (e["start"], e["end"]))
    return kept


@dataclass(frozen=True)
class Token:
    text: str
    norm: str
    start: int
    end: int


class Tokenizer:
    def tokenize(self, text: str) -> List[Token]:
        raise NotImplementedError


_WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def _normalization_segments(text: str) -> Optional[List[Tuple[int, int, str]]]:
    if not text:
        return []
    if unicodedata.is_normalized("NFC", text):
        return [(i, i + 1, text[i]) for i in range(len(text))]

    segments: List[Tuple[int, int, str]] = []
    seg_start = 0
    seg = text[0]
    for i in range(1, len(text)):
        ch = text[i]
        joined = unicodedata.normalize("NFC", seg + ch)
        separate = unicodedata.normalize("NFC", seg) + unicodedata.normalize("NFC", ch)
        if joined == separate and unicodedata.combining(ch) == 0:
            segments.append((seg_start, i, unicodedata.normalize("NFC", seg)))
            seg_start = i
            seg = ch
        else:
            seg += ch
    segments.append((seg_start, len(text), unicodedata.normalize("NFC", seg)))

    rebuilt = "".join(item[2] for item in segments)
    if rebuilt != unicodedata.normalize("NFC", text):
        return None
    return segments


class ComparisonTokenizer(Tokenizer):
    def tokenize(self, text: str) -> List[Token]:
        text = text or ""
        segments = _normalization_segments(text)

        if segments is None:
            tokens = []
            for match in _WORD_RE.finditer(text):
                piece = match.group(0)
                norm = unicodedata.normalize("NFC", piece).casefold()
                tokens.append(Token(piece, norm, match.start(), match.end()))
            return tokens

        norm_chars: List[str] = []
        origin: List[Tuple[int, int]] = []
        for seg_start, seg_end, composed in segments:
            folded = composed.casefold()
            for ch in folded:
                norm_chars.append(ch)
                origin.append((seg_start, seg_end))
        norm_text = "".join(norm_chars)

        tokens = []
        for match in _WORD_RE.finditer(norm_text):
            start = origin[match.start()][0]
            end = origin[match.end() - 1][1]
            tokens.append(Token(text[start:end], match.group(0), start, end))
        return tokens


_TOKENIZERS: Dict[str, Tokenizer] = {}
_DEFAULT_TOKENIZER = ComparisonTokenizer()


def _language_key(language: str) -> str:
    return (language or "").strip().replace("-", "_").split("_")[0].lower()


def language_key(language: str) -> str:
    return _language_key(language)


def register_tokenizer(language: str, tokenizer: Tokenizer) -> None:
    _TOKENIZERS[_language_key(language)] = tokenizer


def get_tokenizer(language: str = "") -> Tokenizer:
    return _TOKENIZERS.get(_language_key(language), _DEFAULT_TOKENIZER)


def map_entities_to_tokens(text: str, entities: List[Dict], language: str = "") -> List[Dict]:
    text = text or ""
    spans = [(int(e["start"]), int(e["end"])) for e in entities or []]
    mapped: List[Dict] = []
    for token in get_tokenizer(language).tokenize(text):
        alnum = [i for i in range(token.start, token.end) if text[i].isalnum()]
        covered = sum(1 for i in alnum if any(s <= i < e for s, e in spans))
        coverage = covered / len(alnum) if alnum else 0.0
        mapped.append({
            "text": token.text,
            "norm": token.norm,
            "start": token.start,
            "end": token.end,
            "coverage": round(coverage, 3),
            "entities": [
                index for index, (s, e) in enumerate(spans)
                if s < token.end and e > token.start
            ],
        })
    return mapped


def entity_token_sets(text: str, entities: List[Dict], language: str = "") -> Dict:
    mapped = map_entities_to_tokens(text, entities, language)
    full = {t["norm"] for t in mapped if t["coverage"] >= ENTITY_FULL_COVERAGE}
    partial = {
        t["norm"] for t in mapped
        if 0.0 < t["coverage"] < ENTITY_FULL_COVERAGE
    } - full
    return {"full": full, "partial": partial, "tokens": mapped}


class NerBackend:
    device_used = "cpu"
    note = ""

    def load(self) -> None:
        raise NotImplementedError

    def predict_batch(
        self,
        texts: List[str],
        labels: List[str],
        threshold: float,
        languages: List[str],
    ) -> List[List[Dict]]:
        raise NotImplementedError

    def release(self) -> None:
        pass


class NerProvider:
    provider_id = ""
    display_name = ""
    module_name = ""
    installer_script = ""
    venv_name = ""

    def models(self) -> List[Tuple[str, str]]:
        return []

    def default_model(self) -> str:
        items = self.models()
        return items[0][0] if items else ""

    def model_dir(self, model_id: str) -> Path:
        return NER_MODELS_DIR / (model_id or self.default_model())

    def default_labels(self) -> List[str]:
        return []

    def label_map(self) -> Dict[str, str]:
        return {}

    def supports_language(self, language: str) -> bool:
        return True

    def venv_dir(self) -> Path:
        return ROOT_DIR / "venvs" / (self.venv_name or "venv_gliner_multi_2_1")

    def python_path(self) -> Path:
        return self.venv_dir() / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def marker_path(self) -> Path:
        return STATE_DIR / f"ner_{self.provider_id}.ok"

    def module_file(self) -> Path:
        return NER_BACKENDS_DIR / f"{self.module_name}.py"

    def model_files_present(self, model_id: str) -> bool:
        return self.model_dir(model_id).is_dir()

    def is_ready(self, model_id: Optional[str] = None) -> Tuple[bool, str]:
        python_path = self.python_path()
        legacy_marker = self.venv_dir() / f".ner_{self.provider_id}_ok"
        if not python_path.is_file():
            return False, f"NER environment not found: {python_path}. {NER_INSTALL_HINT}"
        if not (self.marker_path().is_file() or legacy_marker.is_file()):
            return False, f"{self.display_name} environment is incomplete. {NER_INSTALL_HINT}"
        model = model_id or self.default_model()
        if not self.model_files_present(model):
            return False, f"Model files for {self.display_name} are missing in {self.model_dir(model)}. {NER_INSTALL_HINT}"
        if not self.module_file().exists():
            return False, f"Provider module not found: {self.module_file()}"
        return True, ""


_PROVIDERS: Dict[str, NerProvider] = {}
_BUILTIN_LOADED = False


def register_provider(provider: NerProvider) -> None:
    _PROVIDERS[provider.provider_id] = provider


def load_builtin_providers() -> None:
    global _BUILTIN_LOADED
    if _BUILTIN_LOADED:
        return
    _BUILTIN_LOADED = True
    app_dir = str(APP_DIR)
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    import importlib
    for module_name in PROVIDER_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            logger.warning(
                "NER provider module '%s' could not be loaded: %s",
                module_name,
                exc,
                exc_info=True,
            )


def get_provider(provider_id: str) -> Optional[NerProvider]:
    load_builtin_providers()
    return _PROVIDERS.get(provider_id)


def registered_providers() -> List[NerProvider]:
    load_builtin_providers()
    return list(_PROVIDERS.values())


_NER_RUNNER_SCRIPT = r"""
import sys
import os
import json
import traceback
import importlib.util


def status(msg):
    sys.stderr.write("[status] " + msg + "\n")
    sys.stderr.flush()


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def load_provider_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    in_json, cancel_flag, out_json = sys.argv[1:4]
    with open(in_json, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    app_dir = payload.get("app_dir")
    if app_dir and app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    import ner_engines as ner

    items = payload["items"]
    labels = payload["labels"]
    label_map = payload.get("label_map") or {}
    threshold = float(payload["threshold"])
    batch_size = max(1, int(payload.get("batch_size") or 16))
    total = len(items)

    status("Importing NER provider...")
    module = load_provider_module(payload["provider_file"], payload["provider_module"])
    backend = module.create_backend(payload["model_dir"], payload["device"], payload.get("options") or {})

    status("Loading NER model...")
    backend.load()
    if getattr(backend, "note", ""):
        status(backend.note)
    status("NER model loaded on " + str(getattr(backend, "device_used", "cpu")))

    results = []
    cancelled = False
    done = 0

    def finish_entry(entry):
        results.append(entry)
        status("item:" + json.dumps(entry, ensure_ascii=False))

    for offset in range(0, total, batch_size):
        if os.path.exists(cancel_flag):
            cancelled = True
            break
        chunk = items[offset:offset + batch_size]
        texts = [it["text"] for it in chunk]
        langs = [it.get("language") or "" for it in chunk]
        predictions = None
        try:
            predictions = backend.predict_batch(texts, labels, threshold, langs)
            if len(predictions) != len(chunk):
                raise RuntimeError("Backend returned a wrong number of results.")
        except Exception:
            log(traceback.format_exc())
            predictions = None

        for position, it in enumerate(chunk):
            entry = {"key": it["key"], "ok": False, "entities": []}
            try:
                if predictions is not None:
                    raw = predictions[position]
                else:
                    if os.path.exists(cancel_flag):
                        cancelled = True
                        break
                    raw = backend.predict_batch(
                        [it["text"]], labels, threshold, [it.get("language") or ""]
                    )[0]
                entry["entities"] = ner.standardize_entities(it["text"], raw, label_map, 0.0)
                entry["ok"] = True
            except Exception as exc:
                log(traceback.format_exc())
                entry["error"] = str(exc) or exc.__class__.__name__
            finish_entry(entry)
            done += 1
            status("progress:%d/%d" % (done, total))
        if cancelled:
            break

    try:
        backend.release()
    except Exception:
        pass

    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({
            "results": results,
            "cancelled": cancelled,
            "device": str(getattr(backend, "device_used", "cpu")),
        }, fh, ensure_ascii=False)
    status("NER finished")


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)
"""


def _isolated_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env.pop(key, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["HF_HOME"] = str(NER_HF_CACHE_DIR)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if extra:
        env.update(extra)
    return env


def _run_ner_script(
    script_source: str,
    args: List[str],
    timeout_s: int,
    status_cb: Optional[Callable[[str], None]],
    progress_cb: Optional[Callable[[int, int], None]],
    item_cb: Optional[Callable[[Dict], None]],
    cancel_event: Optional[threading.Event],
    cancel_flag: str,
    streamed: Dict,
    python_path: Optional[Path] = None,
) -> Dict:
    selected_python = Path(python_path or NER_PYTHON)
    if not selected_python.is_file():
        raise NerError(f"NER environment not found: {selected_python}. {NER_INSTALL_HINT}")

    script_fd, script_path = tempfile.mkstemp(suffix=".py", prefix="ner_worker_")
    json_fd, json_path = tempfile.mkstemp(suffix=".json", prefix="ner_result_")
    os.close(json_fd)

    proc = None
    timer = None
    watcher = None
    timed_out = threading.Event()
    finished = threading.Event()
    stderr_tail: List[str] = []

    def _kill() -> None:
        try:
            if proc is not None:
                proc.kill()
        except OSError:
            pass

    def _on_timeout() -> None:
        timed_out.set()
        _kill()

    deadline_holder: List[threading.Timer] = []

    def _watch_cancel() -> None:
        flagged = False
        while not finished.is_set():
            if not flagged and cancel_event is not None and cancel_event.is_set():
                flagged = True
                try:
                    open(cancel_flag, "w").close()
                except OSError:
                    pass
                grace = threading.Timer(NER_CANCEL_GRACE_S, _kill)
                grace.daemon = True
                deadline_holder.append(grace)
                grace.start()
            finished.wait(0.2)

    def _drain_stdout(stream) -> None:
        try:
            for out_line in stream:
                out_line = out_line.rstrip("\r\n")
                if out_line:
                    logger.info(out_line)
        except Exception:
            pass

    try:
        with os.fdopen(script_fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(script_source)

        cmd = [str(selected_python), script_path] + [str(a) for a in args] + [cancel_flag, json_path]
        popen_kwargs: Dict = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=_isolated_env(),
            **popen_kwargs,
        )

        timer = threading.Timer(timeout_s, _on_timeout)
        timer.daemon = True
        timer.start()

        watcher = threading.Thread(target=_watch_cancel, daemon=True)
        watcher.start()

        stdout_thread = threading.Thread(target=_drain_stdout, args=(proc.stdout,), daemon=True)
        stdout_thread.start()

        for raw_line in proc.stderr:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            logger.info(line)
            stderr_tail.append(line)
            if len(stderr_tail) > 20:
                stderr_tail.pop(0)
            if not line.startswith("[status] "):
                continue
            message = line[len("[status] "):]
            if message.startswith("item:"):
                try:
                    entry = json.loads(message[5:])
                    streamed[entry.get("key")] = entry
                    if item_cb:
                        item_cb(entry)
                except Exception:
                    pass
                continue
            if message.startswith("progress:"):
                try:
                    done_text, total_text = message[9:].split("/", 1)
                    if progress_cb:
                        progress_cb(int(done_text), int(total_text))
                except Exception:
                    pass
                continue
            if status_cb:
                status_cb(message)

        proc.wait()
        stdout_thread.join(timeout=5)

        if timed_out.is_set():
            raise NerError(f"NER subprocess exceeded the time limit of {timeout_s} s and was terminated.")

        cancelled = bool(cancel_event is not None and cancel_event.is_set())

        if proc.returncode != 0:
            if cancelled:
                return {"results": list(streamed.values()), "cancelled": True, "device": ""}
            last = "\n".join(stderr_tail) or "(no logs)"
            raise NerError(f"NER subprocess error (code {proc.returncode}).\n\n{last}")

        with open(json_path, "r", encoding="utf-8") as handle:
            raw = handle.read().strip()
        if not raw:
            raise NerError("NER subprocess returned no result.")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise NerError("NER subprocess returned an invalid result.")
        return parsed

    finally:
        finished.set()
        if timer is not None:
            timer.cancel()
        for holder in deadline_holder:
            holder.cancel()
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass
        for tmp in (script_path, json_path, cancel_flag):
            try:
                if tmp and os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass


def _validated_entry(entry: Dict, text: str, label_map: Dict[str, str], min_confidence: float) -> Dict:
    ok = bool(entry.get("ok"))
    result = {"key": entry.get("key"), "ok": ok, "entities": []}
    if ok:
        result["entities"] = standardize_entities(
            text, entry.get("entities") or [], label_map, min_confidence
        )
    else:
        result["error"] = str(entry.get("error") or "NER failed for this item.")
    return result


def run_ner(
    items: List[Dict],
    settings: NerSettings,
    status_cb: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict:
    settings = settings.normalized()
    outcome: Dict = {
        "ok": False,
        "error": "",
        "results": [],
        "cancelled": False,
        "provider": settings.provider,
        "model": settings.model,
        "device": "",
    }
    streamed: Dict = {}
    cancel_flag = ""
    try:
        provider = get_provider(settings.provider)
        if provider is None:
            raise NerError(f"Unknown NER provider: {settings.provider}")
        model = settings.model or provider.default_model()
        outcome["model"] = model
        ready, reason = provider.is_ready(model)
        if not ready:
            raise NerError(reason)

        texts = {it["key"]: str(it.get("text") or "") for it in items}
        sendable = [
            {"key": it["key"], "text": texts[it["key"]], "language": it.get("language") or ""}
            for it in items
            if texts[it["key"]].strip() and provider.supports_language(it.get("language") or "")
        ]
        sendable_keys = {it["key"] for it in sendable}

        results: Dict = {}
        for it in items:
            if it["key"] not in sendable_keys:
                results[it["key"]] = {"key": it["key"], "ok": True, "entities": []}

        if sendable:
            flag_fd, cancel_flag = tempfile.mkstemp(suffix=".flag", prefix="ner_cancel_")
            os.close(flag_fd)
            os.unlink(cancel_flag)

            in_fd, in_path = tempfile.mkstemp(suffix=".json", prefix="ner_in_")
            os.close(in_fd)
            try:
                payload = {
                    "app_dir": str(APP_DIR),
                    "provider_module": provider.module_name,
                    "provider_file": str(provider.module_file()),
                    "model_dir": str(provider.model_dir(model)),
                    "device": settings.device,
                    "threshold": settings.threshold,
                    "labels": provider.default_labels(),
                    "label_map": provider.label_map(),
                    "batch_size": NER_BATCH_SIZE,
                    "options": {},
                    "items": sendable,
                }
                with open(in_path, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False)

                timeout = NER_TIMEOUT_S + NER_SECONDS_PER_ITEM * len(sendable)
                try:
                    raw = _run_ner_script(
                        _NER_RUNNER_SCRIPT,
                        [in_path],
                        timeout,
                        status_cb,
                        progress_cb,
                        None,
                        cancel_event,
                        cancel_flag,
                        streamed,
                        provider.python_path(),
                    )
                except NerError as exc:
                    outcome["error"] = str(exc)
                    raw = {"results": list(streamed.values()), "cancelled": False, "device": ""}
            finally:
                try:
                    os.remove(in_path)
                except OSError:
                    pass

            outcome["device"] = str(raw.get("device") or "")
            outcome["cancelled"] = bool(raw.get("cancelled"))
            label_map = {str(k).lower(): v for k, v in provider.label_map().items()}
            for entry in raw.get("results") or []:
                if not isinstance(entry, dict) or entry.get("key") not in sendable_keys:
                    continue
                results[entry["key"]] = _validated_entry(
                    entry, texts[entry["key"]], label_map, 0.0
                )

        outcome["results"] = [results[it["key"]] for it in items if it["key"] in results]
        missing = [it["key"] for it in items if it["key"] not in results]
        if missing and not outcome["error"] and not outcome["cancelled"]:
            outcome["error"] = f"NER returned no result for {len(missing)} item(s)."
        outcome["ok"] = not outcome["error"] and not missing and not outcome["cancelled"]
    except Exception as exc:
        if not outcome["error"]:
            outcome["error"] = str(exc) or exc.__class__.__name__
        if not isinstance(exc, NerError):
            logger.error("NER run failed:\n%s", traceback.format_exc())
        outcome["ok"] = False
    return outcome


if QThread is not None:

    class NerWorker(QThread):
        status = pyqtSignal(str)
        progress = pyqtSignal(int, int)
        error = pyqtSignal(str)
        finished = pyqtSignal(dict)

        def __init__(self, items: List[Dict], settings: NerSettings):
            super().__init__()
            self.items = list(items)
            self.settings = settings
            self._cancel_event = threading.Event()

        def request_cancel(self) -> None:
            self._cancel_event.set()

        def run(self) -> None:
            try:
                result = run_ner(
                    self.items,
                    self.settings,
                    status_cb=lambda message: self.status.emit(message),
                    progress_cb=lambda done, total: self.progress.emit(done, total),
                    cancel_event=self._cancel_event,
                )
                self.finished.emit(result)
            except Exception:
                self.error.emit(traceback.format_exc())
