# audio_verification.py
import json
import logging
import os
import re
import tempfile
import traceback
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import sounddevice as sd
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMenu, QMessageBox,
    QPlainTextEdit, QPushButton, QRadioButton, QScrollArea, QSlider,
    QSplitter, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from config import (
    C, ROOT_DIR, WHISPER_DIR, WHISPERX_ALIGN_DIR, WHISPERX_TIMEOUT_S,
    WHISPER_SIZES, WHISPER_SIZE_MB, _btn,
)
from workers import BaseWorker
from asr_backends.whisperx_backend import (
    _run_asr_script, WhisperBackend, WhisperDownloadWorker,
)
import audio_cleanup
from utils import _fmt, _number_to_words
import asr_engines
import alignment_engines
import ner_engines as ner

logger = logging.getLogger(__name__)


WEAK_WORD_SCORE = 0.4
SUSPECT_RISK = 60
REVIEW_RISK = 35
ASR_CORROBORATION_RISK = 30
ASR_CROSS_SOFT_WER_MAX = 0.20
ASR_CROSS_CER_MAX = 0.25
NER_MIN_ENTITY_CONFIDENCE = 0.5
NER_MIN_ENTITY_ALIGN_SCORE = 0.65
NER_MIN_ALIGN_MEAN = 0.65
NER_UNSPACED_FULL_COVERAGE = 0.999
_UNSPACED_SCRIPT_RANGES = (
    (0x0E00, 0x0EFF),
    (0x1000, 0x109F),
    (0x1780, 0x17FF),
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFF66, 0xFF9F),
    (0x20000, 0x2FA1F),
)

_LAST_CHOICE: Dict = {
    "scope": "checked",
    "language": None,
    "size": None,
    "whisperx_asr": True,
    "primary_asr": "whisperx",
    "whisperx_align": True,
    "alignment_engine": "whisperx",
    "alignment_model": "auto",
    "alignment_device": "cpu",
    "extra": {},
}


def _edit_distance(a: List, b: List) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _norm_tokens(text: str, language: str = "") -> List[str]:
    if language:
        try:
            tokenizer = ner.get_tokenizer(language)
            if type(tokenizer) is not ner.ComparisonTokenizer:
                return [token.norm for token in tokenizer.tokenize(text or "")]
        except Exception:
            logger.debug("Language tokenizer failed; using the default tokenizer.", exc_info=True)

    text = unicodedata.normalize("NFC", text or "").casefold()
    return re.findall(r"[\w']+", text, flags=re.UNICODE)


def _words_similar(a: str, b: str) -> bool:
    if a == b:
        return True
    m = max(len(a), len(b))
    if m == 0:
        return True
    if abs(len(a) - len(b)) > 2:
        return False
    return _edit_distance(list(a), list(b)) / m <= 0.34


def _align_tokens(expected: List[str], actual: List[str], same=None) -> List[Dict]:
    same = same or (lambda a, b: a == b)
    n, m = len(expected), len(actual)
    d = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0 if same(expected[i - 1], actual[j - 1]) else 1
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + sub,
            )

    steps = []
    i, j = n, m

    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub = 0 if same(expected[i - 1], actual[j - 1]) else 1
            if d[i][j] == d[i - 1][j - 1] + sub:
                steps.append(("eq" if sub == 0 else "sub", i - 1, j - 1))
                i -= 1
                j -= 1
                continue

        if i > 0 and d[i][j] == d[i - 1][j] + 1:
            steps.append(("del", i - 1, None))
            i -= 1
        else:
            steps.append(("ins", None, j - 1))
            j -= 1

    steps.reverse()

    blocks: List[Dict] = []
    cur: Optional[Dict] = None
    exp_pos = 0

    def flush():
        nonlocal cur
        if cur is not None:
            cur["tag"] = (
                "replace" if cur["expected"] and cur["actual"]
                else "delete" if cur["expected"]
                else "insert"
            )
            cur["exp_end"] = exp_pos
            blocks.append(cur)
            cur = None

    for kind, ei, aj in steps:
        if kind == "eq":
            flush()
            exp_pos = ei + 1
            continue

        if cur is None:
            cur = {
                "expected": [],
                "actual": [],
                "exp_start": exp_pos,
            }

        if ei is not None:
            cur["expected"].append(expected[ei])
            exp_pos = ei + 1

        if aj is not None:
            cur["actual"].append(actual[aj])

    flush()
    return blocks


def _soft_wer(expected: List[str], actual: List[str]) -> float:
    n = len(expected)
    if n == 0:
        return 0.0 if not actual else 1.0

    blocks = _align_tokens(expected, actual, same=_words_similar)
    distance = sum(
        max(len(block["expected"]), len(block["actual"]))
        for block in blocks
    )
    return distance / n


def _proper_noun_tokens(raw_text: str) -> set:
    raw_text = raw_text or ""
    all_tokens = re.findall(r"[\w']+", raw_text, flags=re.UNICODE)
    lower_seen = {
        t.casefold() for t in all_tokens
        if t and t[0].islower()
    }
    result = set()

    for sentence in re.split(r"[.!?\u2026\n—]+", raw_text):
        tokens = sentence.split()

        for pos, tok in enumerate(tokens):
            core = tok.strip("\"'()[]{}:,;—–")
            letters = [c for c in core if c.isalpha()]

            if len(letters) < 2 or not core[0].isupper():
                continue

            cf = core.casefold()
            all_caps = all(c.isupper() for c in letters)

            if not all_caps:
                if pos == 0:
                    continue
                if cf in lower_seen:
                    continue

            result.add(cf)

    return result


def _has_unspaced_script(token: str) -> bool:
    for ch in token:
        code = ord(ch)
        for low, high in _UNSPACED_SCRIPT_RANGES:
            if low <= code <= high:
                return True
    return False


def _ner_summary(state: Dict) -> Dict:
    return {
        "status": state.get("status", "disabled"),
        "source": state.get("source", "capitalization"),
        "provider": state.get("provider", ""),
        "model": state.get("model", ""),
        "device": state.get("device", ""),
        "error": state.get("error", ""),
        "entity_count": len(state.get("entities") or []),
        "dropped_count": int(state.get("dropped") or 0),
        "full_tokens": sorted(state.get("full") or ()),
        "partial_tokens": sorted(state.get("partial") or ()),
        "confirmed_variations": [],
    }


def _resolve_proper_tokens(raw_text: str, language: str,
                           entity_info: Optional[Dict] = None,
                           min_confidence: float = NER_MIN_ENTITY_CONFIDENCE):
    if raw_text is None:
        text = ""
    elif isinstance(raw_text, str):
        text = raw_text
    else:
        text = str(raw_text)

    state: Dict = {
        "source": "capitalization",
        "status": "disabled",
        "provider": "",
        "model": "",
        "device": "",
        "error": "",
        "entities": [],
        "full": set(),
        "partial": set(),
        "dropped": 0,
    }

    if not isinstance(entity_info, dict):
        return _proper_noun_tokens(text), state

    status = str(entity_info.get("status") or "failed")
    state["status"] = status
    state["provider"] = str(entity_info.get("provider") or "")
    state["model"] = str(entity_info.get("model") or "")
    state["device"] = str(entity_info.get("device") or "")
    state["error"] = str(entity_info.get("error") or entity_info.get("note") or "")

    if status != "ok":
        return _proper_noun_tokens(text), state

    try:
        raw_entities = entity_info.get("entities") or []

        if not isinstance(raw_entities, (list, tuple)):
            raw_entities = []

        entities = [
            entity
            for entity in ner.standardize_entities(
                text, raw_entities, None, min_confidence
            )
            if entity.get("label") in ner.CANONICAL_LABELS
        ]

        mapped = ner.map_entities_to_tokens(text, entities, language)
    except Exception as exc:
        logger.warning("NER entities could not be mapped to tokens: %s", exc)
        state["status"] = "failed"
        state["error"] = str(exc) or exc.__class__.__name__
        return _proper_noun_tokens(text), state

    full = set()
    partial = set()

    for token in mapped:
        coverage = token["coverage"]

        if coverage <= 0.0:
            continue

        norm = token["norm"]
        letters = [ch for ch in norm if ch.isalpha()]

        required = (
            NER_UNSPACED_FULL_COVERAGE
            if _has_unspaced_script(norm)
            else ner.ENTITY_FULL_COVERAGE
        )

        if coverage >= required and len(letters) >= 2:
            full.add(norm)
        else:
            partial.add(norm)

    partial -= full

    state["source"] = "ner"
    state["entities"] = entities
    state["full"] = full
    state["partial"] = partial
    state["dropped"] = max(0, len(raw_entities) - len(entities))

    return set(full), state


def _text_metrics(expected: str, actual: str, raw_expected: str,
                  language: str = "", proper: Optional[set] = None) -> Dict:
    raw_et = _norm_tokens(expected, language)
    raw_at = _norm_tokens(actual, language)

    et, expected_numbers_changed, expected_numbers_available = (
        _normalize_numeric_tokens(raw_et, language)
    )

    at, actual_numbers_changed, actual_numbers_available = (
        _normalize_numeric_tokens(raw_at, language)
    )

    boundary_only = (
        raw_et != raw_at
        and "".join(raw_et) == "".join(raw_at)
    )

    equivalent = boundary_only or et == at

    raw_wer = (
        _edit_distance(raw_et, raw_at)
        / max(1, len(raw_et))
    )

    if equivalent:
        wer = 0.0
        soft = 0.0
        cer = 0.0
        mismatched: List[str] = []
    else:
        wer = (
            _edit_distance(et, at)
            / max(1, len(et))
        )

        soft = _soft_wer(et, at)

        ec = "".join(et)
        ac = "".join(at)

        cer = (
            _edit_distance(list(ec), list(ac))
            / max(1, len(ec))
        )

        mismatched = []

        for block in _align_tokens(et, at):
            if block["tag"] in ("replace", "delete"):
                mismatched.extend(block["expected"])

    if proper is None:
        proper = _proper_noun_tokens(raw_expected)
    else:
        proper = set(proper)

    proper_hits = sum(
        1 for token in mismatched
        if token in proper
    )

    proper_ratio = proper_hits / max(1, len(mismatched))

    return {
        "wer": round(wer, 3),
        "raw_wer": round(raw_wer, 3),
        "soft_wer": round(soft, 3),
        "cer": round(cer, 3),
        "expected_words": len(raw_et),
        "asr_words": len(raw_at),
        "mismatched_words": len(mismatched),
        "proper_noun_ratio": round(proper_ratio, 3),
        "boundary_only": boundary_only,
        "numbers_normalized": (
            expected_numbers_changed or actual_numbers_changed
        ),
        "number_normalization_available": (
            expected_numbers_available and actual_numbers_available
        ),
    }


def _skipped_result(item: Dict, language: str) -> Dict:
    return {
        "index": item["index"], "level": "skipped", "risk": 0,
        "reasons": ["Not analyzed — verification was cancelled before this fragment."],
        "notes": [], "expected_text": item.get("expected_text", ""),
        "asr_text": "", "language": language,
        "asr": {}, "alignment": {}, "metrics": {},
    }


LOCAL_REVIEW_RISK = REVIEW_RISK + 5
LOCAL_BLOCK_MIN = 3
LOCAL_TOTAL_MIN = 4
LOCAL_TOTAL_PERCENT = 15


def _fold_token(token: str) -> str:
    value = unicodedata.normalize("NFD", token)
    value = "".join(
        ch for ch in value
        if unicodedata.category(ch) != "Mn"
    )
    return value.replace("ł", "l")


def _normalize_numeric_tokens(tokens: List[str], language: str):
    source = list(tokens)

    if not any(token.isdecimal() for token in source):
        return source, False, True

    normalized = []
    changed = False
    available = True

    for token in source:
        if not token.isdecimal():
            normalized.append(token)
            continue

        try:
            value = int(token)
            first_digit = unicodedata.digit(token[0])
        except (ValueError, TypeError):
            normalized.append(token)
            available = False
            continue

        if len(token) > 15 or (len(token) > 1 and first_digit == 0):
            normalized.append(token)
            available = False
            continue

        converted = _number_to_words(value, language)
        parts = _norm_tokens(converted) if converted else []

        if not parts or not any(ch.isalpha() for ch in "".join(parts)):
            normalized.append(token)
            available = False
            continue

        normalized.extend(parts)
        changed = True

    return normalized, changed, available


def _local_word_equal(a: str, b: str, proper: set,
                      language: str) -> bool:
    if a == b:
        return True

    return _fold_token(a) == _fold_token(b)


def _alignment_weak_positions(align: Dict, expected_tokens: List[str],
                               proper: set,
                               language: str) -> Optional[set]:
    word_scores = align.get("word_scores")

    if not isinstance(word_scores, list):
        return None

    if len(word_scores) != len(expected_tokens):
        return None

    weak_positions = set()

    for position, entry in enumerate(word_scores):
        if not isinstance(entry, dict):
            return None

        if entry.get("index", position) != position:
            return None

        aligned_tokens = _norm_tokens(
            str(entry.get("word", ""))
        )

        if len(aligned_tokens) != 1:
            return None

        if not _local_word_equal(
            expected_tokens[position],
            aligned_tokens[0],
            proper,
            language,
        ):
            return None

        score = entry.get("score")

        valid_score = (
            isinstance(score, (int, float))
            and score == score
            and abs(score) != float("inf")
        )

        has_time = (
            entry.get("start") is not None
            and entry.get("end") is not None
        )

        if not valid_score or score < WEAK_WORD_SCORE or not has_time:
            weak_positions.add(position)

    return weak_positions


def _collapse_repeated_letters(token: str) -> str:
    token = unicodedata.normalize("NFC", token)
    result = []

    for ch in token:
        name = unicodedata.name(ch, "")

        if (
            result
            and ch == result[-1]
            and name.startswith("LATIN ")
        ):
            continue

        result.append(ch)

    return "".join(result).casefold()


def _near_spelling_token(a: str, b: str) -> bool:
    if a == b:
        return True

    ca = _collapse_repeated_letters(a)
    cb = _collapse_repeated_letters(b)

    if ca == cb:
        return True

    maximum = max(len(ca), len(cb))

    if maximum == 0 or abs(len(ca) - len(cb)) > 2:
        return False

    distance = _edit_distance(list(ca), list(cb))

    if distance / maximum <= 0.34:
        return True

    shorter, longer = sorted(
        (a.casefold(), b.casefold()),
        key=len,
    )

    if len(shorter) < 6 or len(longer) - len(shorter) > 2:
        return False

    common_prefix = 0

    for left, right in zip(shorter, longer):
        if left != right:
            break
        common_prefix += 1

    return (
        common_prefix >= 5
        and common_prefix >= len(shorter) - 1
    )


def _near_spelling_sequence(expected: List[str],
                            actual: List[str]) -> bool:
    if not expected or len(expected) != len(actual):
        return False

    if all(a == b for a, b in zip(expected, actual)):
        return False

    return all(
        _near_spelling_token(a, b)
        for a, b in zip(expected, actual)
    )


def _alignment_confident(align: Dict,
                         expected_tokens: List[str]) -> bool:
    if not align.get("ok") or not expected_tokens:
        return False

    if align.get("weak_words") or align.get("unaligned"):
        return False

    word_scores = align.get("word_scores")

    if not isinstance(word_scores, list):
        return False

    if len(word_scores) != len(expected_tokens):
        return False

    if int(align.get("word_count") or 0) != len(expected_tokens):
        return False

    try:
        mean = float(align.get("mean"))
    except (TypeError, ValueError):
        return False

    if not np.isfinite(mean) or mean < 0.80:
        return False

    for position, entry in enumerate(word_scores):
        if not isinstance(entry, dict):
            return False

        if entry.get("index", position) != position:
            return False

        aligned_tokens = _norm_tokens(
            str(entry.get("word", ""))
        )

        if aligned_tokens != [expected_tokens[position]]:
            return False

        score = entry.get("score")

        if (
            not isinstance(score, (int, float))
            or not np.isfinite(score)
            or score < 0.50
        ):
            return False

        if (
            entry.get("start") is None
            or entry.get("end") is None
        ):
            return False

    return True


def _entity_variations(expected_tokens: List[str],
                       actual_tokens: List[str],
                       entity_tokens: set,
                       align: Dict,
                       language: str,
                       acoustic_ok: bool = True) -> List[Dict]:
    if (
        not entity_tokens
        or not acoustic_ok
        or not expected_tokens
        or not actual_tokens
        or not isinstance(align, dict)
        or not align.get("ok")
    ):
        return []

    normalized_expected, _, _ = _normalize_numeric_tokens(
        expected_tokens, language
    )

    normalized_actual, _, _ = _normalize_numeric_tokens(
        actual_tokens, language
    )

    if len(normalized_expected) != len(expected_tokens):
        return []

    weak_positions = _alignment_weak_positions(
        align,
        expected_tokens,
        entity_tokens,
        language,
    )

    if weak_positions is None:
        return []

    try:
        mean = float(align.get("mean"))
    except (TypeError, ValueError):
        return []

    if not np.isfinite(mean) or mean < NER_MIN_ALIGN_MEAN:
        return []

    word_scores = align.get("word_scores") or []

    blocks = _align_tokens(
        normalized_expected,
        normalized_actual,
        same=lambda a, b: _local_word_equal(a, b, entity_tokens, language),
    )

    variations: List[Dict] = []

    for block in blocks:
        if (
            block["tag"] != "replace"
            or len(block["expected"]) != 1
            or len(block["actual"]) != 1
        ):
            continue

        position = block["exp_start"]
        token = block["expected"][0]
        variant = block["actual"][0]

        if (
            token not in entity_tokens
            or position in weak_positions
            or position >= len(word_scores)
        ):
            continue

        entry = word_scores[position]
        score = entry.get("score")

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not np.isfinite(score)
            or score < NER_MIN_ENTITY_ALIGN_SCORE
            or entry.get("start") is None
            or entry.get("end") is None
        ):
            continue

        if not (
            _words_similar(token, variant)
            or _near_spelling_token(token, variant)
        ):
            continue

        variations.append({
            "position": position,
            "expected": token,
            "actual": variant,
            "score": round(float(score), 3),
        })

    return variations


def _analyze_local_changes(expected_tokens: List[str],
                           actual_tokens: List[str],
                           proper: set,
                           align: Dict,
                           language: str,
                           ner_evidence: bool = False,
                           acoustic_ok: bool = True) -> Dict:
    normalized_expected, _, _ = _normalize_numeric_tokens(
        expected_tokens, language
    )

    normalized_actual, _, _ = _normalize_numeric_tokens(
        actual_tokens, language
    )

    threshold = max(
        LOCAL_TOTAL_MIN,
        (
            LOCAL_TOTAL_PERCENT
            * max(len(expected_tokens), len(actual_tokens))
            + 99
        ) // 100,
    )

    alignment_confident = _alignment_confident(
        align, expected_tokens
    )

    if (
        alignment_confident
        and _near_spelling_sequence(
            expected_tokens,
            actual_tokens,
        )
    ):
        return {
            "blocks": [{
                "tag": "near_spelling",
                "expected": " ".join(expected_tokens),
                "actual": " ".join(actual_tokens),
                "status": (
                    "ignored: near-spelling variation with "
                    "confident forced alignment"
                ),
            }],
            "counted_blocks": [],
            "changed": 0,
            "longest": 0,
            "threshold": threshold,
            "substantial": False,
            "corroborated_words": [],
            "ignored_proper": False,
            "ignored_merged_proper": False,
            "ignored_entity": False,
        }

    if (
        normalized_expected == normalized_actual
        or "".join(expected_tokens) == "".join(actual_tokens)
    ):
        return {
            "blocks": [],
            "counted_blocks": [],
            "changed": 0,
            "longest": 0,
            "threshold": threshold,
            "substantial": False,
            "corroborated_words": [],
            "ignored_proper": False,
            "ignored_merged_proper": False,
            "ignored_entity": False,
        }

    def same_token(a, b):
        if _local_word_equal(a, b, proper, language):
            return True

        return (
            alignment_confident
            and _near_spelling_token(a, b)
        )

    blocks = _align_tokens(
        normalized_expected,
        normalized_actual,
        same=same_token,
    )

    mapped_positions = _alignment_weak_positions(
        align,
        expected_tokens,
        proper,
        language,
    )

    alignment_positions_valid = mapped_positions is not None
    weak_positions = mapped_positions or set()

    entity_positions: set = set()

    if ner_evidence:
        entity_positions = {
            variation["position"]
            for variation in _entity_variations(
                expected_tokens,
                actual_tokens,
                proper,
                align,
                language,
                acoustic_ok,
            )
        }

    report: List[Dict] = []
    counted_blocks: List[Dict] = []
    corroborated: List[str] = []

    changed = 0
    longest = 0

    ignored_proper = False
    ignored_merged_proper = False
    ignored_entity = False

    word_scores = align.get("word_scores") or []

    for block in blocks:
        start = block["exp_start"]
        end = block["exp_end"]

        expected_indexed = list(
            enumerate(block["expected"], start=start)
        )

        actual_words = list(block["actual"])

        entry = {
            "tag": block["tag"],
            "expected": " ".join(block["expected"]),
            "actual": " ".join(block["actual"]),
            "status": "counted",
        }

        merged_proper = False

        if (
            alignment_positions_valid
            and block["tag"] == "replace"
            and len(expected_indexed) == 2
            and len(actual_words) == 1
        ):
            (prefix_position, prefix_token), (
                name_position, name_token
            ) = expected_indexed

            prefix_weak = prefix_position in weak_positions
            name_weak = name_position in weak_positions

            if (
                len(prefix_token) <= 2
                and name_token in proper
                and prefix_weak
                and not name_weak
                and name_position < len(word_scores)
            ):
                name_entry = word_scores[name_position]
                name_score = name_entry.get("score")

                valid_name_score = (
                    isinstance(name_score, (int, float))
                    and np.isfinite(name_score)
                    and name_score >= 0.65
                    and name_entry.get("start") is not None
                    and name_entry.get("end") is not None
                )

                joined_expected = _fold_token(
                    prefix_token + name_token
                )

                joined_actual = _fold_token(
                    "".join(actual_words)
                )

                merged_proper = (
                    valid_name_score
                    and acoustic_ok
                    and joined_actual.startswith(
                        _fold_token(prefix_token)
                    )
                    and _words_similar(
                        joined_expected,
                        joined_actual,
                    )
                )

        if merged_proper:
            entry["status"] = (
                "ignored: short token merged with confidently aligned proper noun"
            )

            ignored_merged_proper = True

        elif (
            ner_evidence
            and alignment_positions_valid
            and block["tag"] == "replace"
            and len(expected_indexed) == 1
            and len(actual_words) == 1
            and expected_indexed[0][0] in entity_positions
        ):
            entry["status"] = (
                "ignored: NER-confirmed entity variation with supporting "
                "ASR, alignment and acoustic evidence"
            )

            ignored_entity = True

        elif (
            not ner_evidence
            and alignment_positions_valid
            and block["tag"] == "replace"
            and len(expected_indexed) == 1
            and len(actual_words) == 1
            and expected_indexed[0][1] in proper
            and expected_indexed[0][0] not in weak_positions
        ):
            entry["status"] = (
                "ignored: unconfirmed proper noun variation"
            )

            ignored_proper = True

        report.append(entry)

        if entry["status"] != "counted":
            continue

        weight = max(
            len(expected_indexed),
            len(actual_words),
        )

        changed += weight
        longest = max(longest, weight)

        counted_blocks.append({
            "expected": block["expected"],
            "actual": block["actual"],
            "tag": block["tag"],
        })

        for position, token in expected_indexed:
            if position in weak_positions:
                corroborated.append(token)

    return {
        "blocks": report,
        "counted_blocks": counted_blocks,
        "changed": changed,
        "longest": longest,
        "threshold": threshold,
        "substantial": (
            longest >= LOCAL_BLOCK_MIN
            or changed >= threshold
        ),
        "corroborated_words": list(dict.fromkeys(corroborated)),
        "ignored_proper": ignored_proper,
        "ignored_merged_proper": ignored_merged_proper,
        "ignored_entity": ignored_entity,
    }


def _preview_tokens(tokens: List[str], limit: int = 6) -> str:
    text = " ".join(tokens[:limit])
    return text + "..." if len(tokens) > limit else text


def _is_short_asr_hallucination_candidate(
    metrics: Dict,
    alignment: Dict,
    expected_tokens: List[str],
) -> bool:
    if len(expected_tokens) != 1:
        return False

    if metrics.get("expected_words") != 1:
        return False

    if metrics.get("asr_words", 0) < 3:
        return False

    if not alignment.get("ok"):
        return False

    if alignment.get("weak_words") or alignment.get("unaligned"):
        return False

    word_scores = alignment.get("word_scores")

    if not isinstance(word_scores, list) or len(word_scores) != 1:
        return False

    entry = word_scores[0]

    if not isinstance(entry, dict) or entry.get("index", 0) != 0:
        return False

    aligned_tokens = _norm_tokens(
        str(entry.get("word", ""))
    )

    if aligned_tokens != expected_tokens:
        return False

    score = entry.get("score")

    if (
        not isinstance(score, (int, float))
        or score != score
        or abs(score) == float("inf")
        or score < 0.70
    ):
        return False

    if entry.get("start") is None or entry.get("end") is None:
        return False

    try:
        mean = float(alignment.get("mean"))
        duration = float(alignment.get("duration"))
        leading_gap = float(alignment.get("leading_gap"))
        trailing_gap = float(alignment.get("trailing_gap"))
        word_count = int(alignment.get("word_count"))
    except (TypeError, ValueError):
        return False

    return (
        word_count == 1
        and mean >= 0.70
        and 0.0 < duration <= 1.2
        and leading_gap <= 0.25
        and trailing_gap <= 0.50
    )


TAIL_MISSING_MAX_WORDS = 2
TAIL_MISSING_MAX_SPAN_S = 0.35
TAIL_MISSING_MAX_GAP_S = 0.15
TAIL_MISSING_RISK = SUSPECT_RISK


def _missing_tail_words(expected_tokens: List[str],
                        actual_tokens: List[str],
                        align: Dict,
                        proper: set,
                        language: str) -> List[str]:
    if not align.get("ok") or not expected_tokens or not actual_tokens:
        return []

    weak_positions = _alignment_weak_positions(
        align,
        expected_tokens,
        proper,
        language,
    )

    if not weak_positions:
        return []

    blocks = _align_tokens(
        expected_tokens,
        actual_tokens,
        same=_words_similar,
    )

    if not blocks:
        return []

    last = blocks[-1]

    if (
        last["tag"] != "delete"
        or last["exp_end"] != len(expected_tokens)
        or len(last["expected"]) > TAIL_MISSING_MAX_WORDS
    ):
        return []

    positions = list(range(last["exp_start"], last["exp_end"]))

    if any(position not in weak_positions for position in positions):
        return []

    word_scores = align.get("word_scores") or []

    try:
        start = float(word_scores[positions[0]]["start"])
        end = float(word_scores[positions[-1]]["end"])
        trailing_gap = float(align.get("trailing_gap") or 0.0)
    except (IndexError, KeyError, TypeError, ValueError):
        return []

    if (
        end - start > TAIL_MISSING_MAX_SPAN_S
        or trailing_gap > TAIL_MISSING_MAX_GAP_S
    ):
        return []

    return list(last["expected"])


def _tail_has_words(tokens: List[str], missing: List[str]) -> bool:
    window = tokens[-(len(missing) + 2):]

    return any(
        _words_similar(word, token)
        for word in missing
        for token in window
    )


def _contains_tokens(tokens: List[str], sequence: List[str]) -> bool:
    size = len(sequence)

    if size == 0 or len(tokens) < size:
        return False

    for start in range(len(tokens) - size + 1):
        if all(
            _local_word_equal(tokens[start + offset], sequence[offset], set(), "")
            for offset in range(size)
        ):
            return True

    return False


def _engine_confirms_block(tokens: List[str], block: Dict) -> bool:
    if block.get("tag") != "replace" or not block.get("actual"):
        return False

    return (
        _contains_tokens(tokens, list(block["actual"]))
        and not _contains_tokens(tokens, list(block["expected"]))
    )


def _evaluate_fragment_single_asr(item: Dict, res: Dict, language: str,
                      entity_info: Optional[Dict] = None) -> Dict:
    out: Dict = {
        "index": item["index"], "level": "error", "risk": 0,
        "reasons": [], "notes": [],
        "expected_text": item.get("expected_text", ""),
        "asr_text": "", "language": language,
        "asr": res.get("asr") or {},
        "alignment": res.get("alignment") or {},
        "metrics": {},
        "diff": [],
        "entities": [],
        "ner": {},
        "tail_missing": [],
        "isolated_mismatch": None,
    }

    raw_text = item.get("raw_text", out["expected_text"])
    proper, ner_state = _resolve_proper_tokens(raw_text, language, entity_info)
    ner_active = ner_state["source"] == "ner"
    out["entities"] = [dict(entity) for entity in ner_state["entities"]]
    out["ner"] = _ner_summary(ner_state)

    if not res.get("ok"):
        out["reasons"].append(
            str(res.get("error") or "Analysis failed.")
        )
        return out

    asr = out["asr"]
    align = out["alignment"]

    risk = 0
    strong = 0

    reasons: List[str] = []
    notes: List[str] = []

    if ner_state["status"] not in ("ok", "disabled"):
        notes.append(
            "NER unavailable for this fragment: "
            + str(ner_state["error"] or "no result")
            + ". Capitalization-based proper-noun detection was used instead."
        )

    asr_mid = False
    asr_bad = False

    short_asr_hallucination = False
    near_spelling_asr = False

    expected_tokens: List[str] = []
    actual_tokens: List[str] = []

    if asr.get("ok"):
        out["asr_text"] = str(asr.get("text", ""))

        m = _text_metrics(
            out["expected_text"],
            out["asr_text"],
            raw_text,
            language,
            proper,
        )

        out["metrics"] = m

        expected_tokens = _norm_tokens(out["expected_text"], language)
        actual_tokens = _norm_tokens(out["asr_text"], language)

        alignment_confident = _alignment_confident(
            align,
            expected_tokens,
        )

        near_spelling_asr = (
            alignment_confident
            and _near_spelling_sequence(
                expected_tokens,
                actual_tokens,
            )
        )

        short_asr_hallucination = (
            _is_short_asr_hallucination_candidate(
                m,
                align,
                expected_tokens,
            )
        )

        if m.get("boundary_only"):
            notes.append(
                "ASR changed word boundaries without changing "
                "the underlying character sequence. "
                "This difference was not counted as a lexical mismatch."
            )

        if m.get("numbers_normalized"):
            notes.append(
                "Numeric forms were normalized using the selected "
                "language's cardinal number spelling."
            )

        if not m.get("number_normalization_available"):
            has_numeric_tokens = any(
                token.isdecimal()
                for token in expected_tokens + actual_tokens
            )

            if has_numeric_tokens:
                notes.append(
                    "Localized numeric normalization was unavailable "
                    "for this language or number format. "
                    "Numeric differences remain unnormalized."
                )

        if short_asr_hallucination:
            notes.append(
                "ASR produced a multi-word transcript for a very short "
                "single-word fragment despite confident forced alignment. "
                "Possible short-audio ASR hallucination; listen if in doubt."
            )

        elif near_spelling_asr:
            notes.append(
                "ASR produced near-spelling variations, but all expected "
                "words have individually confident forced alignment. "
                "The spelling differences were not counted as confirmed "
                "audio mismatches."
            )

        else:
            asr_bad = (
                m["soft_wer"] >= 0.40
                or m["cer"] >= 0.45
            )

            asr_mid = (
                asr_bad
                or m["soft_wer"] >= 0.18
                or m["cer"] >= 0.25
            )

            if asr_bad:
                risk += 38
                strong += 1

                reasons.append(
                    f"ASR transcript differs strongly "
                    f"(soft WER {m['soft_wer']:.2f}, "
                    f"CER {m['cer']:.2f})"
                )

            elif asr_mid:
                risk += 16

                reasons.append(
                    f"ASR transcript differs "
                    f"(soft WER {m['soft_wer']:.2f}, "
                    f"CER {m['cer']:.2f})"
                )

        alang = asr.get("language")

        if alang and alang != language:
            notes.append(
                f"ASR detected language '{alang}', expected '{language}'."
            )

    else:
        if asr.get("status") == "disabled":
            notes.append("ASR transcription was disabled.")
        else:
            notes.append(
                "ASR unavailable: " + str(asr.get("error") or "no result")
            )

    align_mid = False
    align_bad = False

    if align.get("ok"):
        mean = float(align.get("mean") or 0.0)

        weak = align.get("weak_words") or []
        unaligned = align.get("unaligned") or []

        wc = max(1, int(align.get("word_count") or 1))
        weak_ratio = len(weak) / wc

        weak_bad = (
            len(weak) >= 2 if wc < 5
            else weak_ratio >= 0.25
        )

        align_bad = (
            mean < 0.45
            or weak_bad
            or len(unaligned) >= max(2, 0.2 * wc)
        )

        align_mid = (
            align_bad
            or mean < 0.65
            or len(weak) >= 1
            or len(unaligned) >= 1
        )

        if align_bad:
            risk += 40
            strong += 1

            reasons.append(
                f"Forced alignment is weak (mean {mean:.2f}, "
                f"{len(weak)} weak / {len(unaligned)} unaligned words)"
            )

        elif align_mid:
            risk += 18

            reasons.append(
                f"Forced alignment has low-confidence words "
                f"(mean {mean:.2f}, "
                f"{len(weak)} weak / {len(unaligned)} unaligned)"
            )

        gap = float(align.get("trailing_gap") or 0.0)

        if gap > 0.75:
            notes.append(
                f"{gap:.2f}s of audio after the last aligned word."
            )

            extra = (
                out["metrics"]
                and out["metrics"]["asr_words"]
                > 1.3 * max(
                    1,
                    out["metrics"]["expected_words"],
                )
            )

            if extra:
                risk += 10

                reasons.append(
                    "ASR heard extra words after the expected text ends"
                )

        if float(align.get("leading_gap") or 0.0) > 1.0:
            notes.append(
                f"{align['leading_gap']:.2f}s before the first aligned word."
            )

    else:
        if align.get("status") == "disabled":
            notes.append("Forced alignment was disabled.")
        else:
            notes.append(
                "Alignment unavailable: "
                + str(align.get("error") or "no result")
            )

    if strong <= 1:
        risk = min(risk, 50)

    if asr_mid and not align_mid:
        risk = min(risk, 40)

    if asr_bad and align.get("ok") and not align_mid:
        risk = min(risk, 50)

        notes.append(
            "ASR disagrees but alignment is confident — possible ASR error "
            "or proper-noun pronunciation; listen before judging."
        )

    entity_variations: List[Dict] = []

    if ner_active and asr.get("ok") and align.get("ok"):
        entity_variations = _entity_variations(
            expected_tokens,
            actual_tokens,
            proper,
            align,
            language,
        )

    if ner_active:
        mismatched_count = (
            int(out["metrics"].get("mismatched_words", 0))
            if out["metrics"] else 0
        )

        proper_dominant = (
            mismatched_count > 0
            and 2 * len(entity_variations) >= mismatched_count
        )
    else:
        proper_dominant = (
            bool(out["metrics"])
            and out["metrics"]["mismatched_words"] > 0
            and out["metrics"]["proper_noun_ratio"] >= 0.5
        )

    if proper_dominant and not align_bad:
        risk = min(risk, 40)

    if asr_mid and align_mid and not proper_dominant:
        risk = max(risk, REVIEW_RISK)

        reasons.append(
            "ASR and forced alignment both show moderate discrepancies"
        )

    if asr.get("ok"):
        expected_tokens = _norm_tokens(out["expected_text"], language)
        actual_tokens = _norm_tokens(out["asr_text"], language)

        local = _analyze_local_changes(
            expected_tokens,
            actual_tokens,
            proper,
            align if align.get("ok") else {},
            language,
            ner_evidence=ner_active,
        )

        out["diff"] = local["blocks"]

        tail_missing = _missing_tail_words(
            expected_tokens,
            actual_tokens,
            align if align.get("ok") else {},
            proper,
            language,
        )

        out["tail_missing"] = list(tail_missing)

        if (
            m["mismatched_words"]
            and m["proper_noun_ratio"] >= 0.5
            and not tail_missing
        ):
            notes.append(
                "Most mismatched words look like proper nouns "
                "(the ASR spelling may differ from the expected text)."
            )

        if ner_active:
            if entity_variations:
                shown = "; ".join(
                    f"'{variation['expected']}' -> '{variation['actual']}'"
                    for variation in entity_variations[:3]
                )

                notes.append(
                    "NER entity variation was not counted as a confirmed "
                    f"mismatch ({shown}): the entity is confidently aligned "
                    "and the ASR spelling is close."
                )

            partial_hits = [
                token
                for block in local["counted_blocks"]
                for token in block["expected"]
                if token in ner_state["partial"]
            ]

            if partial_hits:
                preview = partial_hits[0]

                if len(preview) > 30:
                    preview = preview[:30] + "..."

                notes.append(
                    "NER covers only part of a mismatched token "
                    f"('{preview}'); no entity exemption was applied."
                )

        if local["ignored_proper"]:
            notes.append(
                "An isolated proper-noun variation was not counted "
                "without weak forced alignment."
            )

        if local["ignored_merged_proper"]:
            notes.append(
                "A short word merged with a confidently aligned "
                "proper noun was not counted as a confirmed mismatch."
            )

        if not short_asr_hallucination:
            counted = local["counted_blocks"]

            expected_preview = " | ".join(
                _preview_tokens(block["expected"])
                or "(none)"
                for block in counted[:3]
            )

            actual_preview = " | ".join(
                _preview_tokens(block["actual"])
                or "(none)"
                for block in counted[:3]
            )

            if local["corroborated_words"]:
                reasons.append(
                    "ASR mismatch overlaps weak forced alignment: "
                    + ", ".join(local["corroborated_words"])
                )

                risk = max(risk, LOCAL_REVIEW_RISK)

            elif local["substantial"]:
                reasons.append(
                    "Substantial local ASR mismatch "
                    f"(expected: '{expected_preview}', "
                    f"recognized: '{actual_preview}')"
                )

                risk = max(risk, LOCAL_REVIEW_RISK)

            elif counted:
                if align.get("ok"):
                    isolated_note = (
                        "Isolated ASR mismatch not confirmed by weak forced "
                        "alignment "
                        f"(expected: '{expected_preview}', "
                        f"recognized: '{actual_preview}') "
                        "— possible ASR error; listen if in doubt."
                    )

                    notes.append(isolated_note)

                    out["isolated_mismatch"] = {
                        "blocks": [dict(block) for block in counted],
                        "note": isolated_note,
                    }
                else:
                    notes.append(
                        "Isolated ASR mismatch could not be checked against "
                        "forced alignment because alignment was not available "
                        "or was disabled "
                        f"(expected: '{expected_preview}', "
                        f"recognized: '{actual_preview}') "
                        "— listen if in doubt."
                    )

    out["ner"]["confirmed_variations"] = [
        {
            "expected": variation["expected"],
            "actual": variation["actual"],
            "score": variation["score"],
        }
        for variation in entity_variations
    ]

    out["risk"] = int(min(100, risk))
    out["reasons"] = reasons
    out["notes"] = notes

    if (
        not asr.get("ok")
        and not align.get("ok")
    ):
        out["level"] = "error"

        out["reasons"] = reasons or [
            "No analysis produced a usable result."
        ]

    elif out["risk"] >= SUSPECT_RISK:
        out["level"] = "suspect"

    elif out["risk"] >= REVIEW_RISK:
        out["level"] = "review"

    else:
        out["level"] = "ok"

    return out


def evaluate_fragment(item: Dict, res: Dict, language: str,
                      entity_info: Optional[Dict] = None) -> Dict:
    asr_results = res.get("asr_results") or {}
    primary_engine = str(res.get("primary_asr_engine") or "")
    out = _evaluate_fragment_single_asr(item, res, language, entity_info)
    out["primary_asr_engine"] = primary_engine
    out["asr_results"] = {
        str(engine_id): dict(result)
        for engine_id, result in asr_results.items()
        if isinstance(result, dict)
    }
    out["asr_metrics"] = {}
    out["asr_corroboration"] = {
        "applied": False,
        "primary_engine": primary_engine,
        "secondary_engine": "",
        "agreement_soft_wer": None,
        "agreement_cer": None,
        "risk_added": 0,
    }

    raw_text = item.get("raw_text", out.get("expected_text", ""))
    proper, _ner_state = _resolve_proper_tokens(raw_text, language, entity_info)
    valid_results = {}

    for engine_id, result in out["asr_results"].items():
        if not result.get("ok"):
            continue
        transcript = str(result.get("text") or "")
        metrics = _text_metrics(
            out.get("expected_text", ""),
            transcript,
            raw_text,
            language,
            proper,
        )
        out["asr_metrics"][engine_id] = metrics
        valid_results[engine_id] = {
            "result": result,
            "metrics": metrics,
            "text": transcript,
        }

    if res.get("primary_asr_fallback"):
        requested = str(res.get("requested_primary_asr_engine") or "")
        out["notes"].append(
            "The selected primary ASR engine was unavailable; "
            f"{primary_engine or 'another selected engine'} was used for scoring instead."
        )

    primary_data = valid_results.get(primary_engine)
    if primary_data is not None and len(valid_results) > 1:
        primary_metrics = primary_data["metrics"]
        primary_bad = (
            primary_metrics.get("soft_wer", 0.0) >= 0.40
            or primary_metrics.get("cer", 0.0) >= 0.45
        )
        primary_proper_dominant = (
            (
                primary_metrics.get("mismatched_words", 0) > 0
                and primary_metrics.get("proper_noun_ratio", 0.0) >= 0.5
            )
            or any(
                "NER entity variation was not counted" in note
                for note in out.get("notes", [])
            )
        )
        secondary_mismatches = []
        secondary_disagreements = []

        if primary_bad and not primary_proper_dominant:
            for engine_id, secondary_data in valid_results.items():
                if engine_id == primary_engine:
                    continue
                secondary_metrics = secondary_data["metrics"]
                secondary_bad = (
                    secondary_metrics.get("soft_wer", 0.0) >= 0.40
                    or secondary_metrics.get("cer", 0.0) >= 0.45
                )
                secondary_proper_dominant = (
                    secondary_metrics.get("mismatched_words", 0) > 0
                    and secondary_metrics.get("proper_noun_ratio", 0.0) >= 0.5
                )
                if not secondary_bad or secondary_proper_dominant:
                    continue

                agreement = _text_metrics(
                    primary_data["text"],
                    secondary_data["text"],
                    primary_data["text"],
                    language,
                    set(),
                )
                if (
                    agreement.get("soft_wer", 1.0) <= ASR_CROSS_SOFT_WER_MAX
                    and agreement.get("cer", 1.0) <= ASR_CROSS_CER_MAX
                ):
                    secondary_mismatches.append((engine_id, agreement))
                else:
                    secondary_disagreements.append(engine_id)

        if secondary_mismatches:
            secondary_engine, agreement = secondary_mismatches[0]
            alignment_counter = any(
                "ASR disagrees but alignment is confident" in note
                for note in out.get("notes", [])
            )
            out["asr_corroboration"].update({
                "applied": not alignment_counter,
                "secondary_engine": secondary_engine,
                "agreement_soft_wer": agreement.get("soft_wer"),
                "agreement_cer": agreement.get("cer"),
            })
            if alignment_counter:
                out["notes"].append(
                    "Independent ASR engines agree on a strong transcript mismatch, "
                    "but forced alignment also supports the expected text. "
                    "The conflicting evidence was not used to raise the risk score."
                )
            else:
                out["asr_corroboration"]["risk_added"] = ASR_CORROBORATION_RISK
                out["risk"] = min(100, int(out["risk"]) + ASR_CORROBORATION_RISK)
                out["reasons"].append(
                    "Independent ASR engines agree on a strong mismatch with the expected text."
                )
                if out["risk"] >= SUSPECT_RISK:
                    out["level"] = "suspect"
                elif out["risk"] >= REVIEW_RISK:
                    out["level"] = "review"
                else:
                    out["level"] = "ok"
        elif secondary_disagreements:
            out["notes"].append(
                "Multiple ASR engines strongly differ from the expected text, "
                "but their transcripts disagree with each other; no cross-ASR "
                "corroboration bonus was applied."
            )

    other_engines = {
        engine_id: data
        for engine_id, data in valid_results.items()
        if engine_id != primary_engine
    }

    isolated = out.get("isolated_mismatch")
    if isolated and other_engines and isolated.get("blocks"):
        confirmed = all(
            _engine_confirms_block(_norm_tokens(data["text"], language), block)
            for data in other_engines.values()
            for block in isolated["blocks"]
        )
        if confirmed:
            expected_preview = " | ".join(
                _preview_tokens(block["expected"]) or "(none)"
                for block in isolated["blocks"][:3]
            )
            actual_preview = " | ".join(
                _preview_tokens(block["actual"]) or "(none)"
                for block in isolated["blocks"][:3]
            )
            out["notes"] = [
                note for note in out["notes"] if note != isolated.get("note")
            ]
            out["risk"] = max(int(out["risk"]), LOCAL_REVIEW_RISK)
            out["reasons"].append(
                "Independent ASR engines agree on the same local mismatch "
                f"(expected: '{expected_preview}', "
                f"recognized: '{actual_preview}'); "
                "the audio probably differs from the text, listen to confirm."
            )

    tail_missing = list(out.get("tail_missing") or [])
    if tail_missing and valid_results:
        tail_preview = " ".join(tail_missing)
        engines_with_word = [
            engine_id
            for engine_id, data in other_engines.items()
            if _tail_has_words(_norm_tokens(data["text"], language), tail_missing)
        ]
        if engines_with_word:
            out["notes"].append(
                f"The expected ending '{tail_preview}' is missing from the "
                "primary ASR transcript and its forced alignment is squeezed "
                "into the end of the audio, but another ASR engine "
                "recognized it; listen to the end of the fragment."
            )
        else:
            out["risk"] = max(int(out["risk"]), TAIL_MISSING_RISK)
            out["reasons"].append(
                f"Expected ending '{tail_preview}' is missing from every ASR "
                "transcript and its forced alignment is squeezed into the "
                "last moments of the audio; the recording may be cut off"
            )

    if out["level"] in ("ok", "review", "suspect"):
        if out["risk"] >= SUSPECT_RISK:
            out["level"] = "suspect"
        elif out["risk"] >= REVIEW_RISK:
            out["level"] = "review"
        else:
            out["level"] = "ok"

    alignment_status = (out.get("alignment") or {}).get("status")
    if (
        not (out.get("asr") or {}).get("ok")
        and not (out.get("alignment") or {}).get("ok")
        and alignment_status == "disabled"
        and not out["asr_results"]
        and out.get("ner", {}).get("status") == "ok"
    ):
        out["risk"] = 0
        out["level"] = "ok"
        out["reasons"] = []
        out["notes"].append(
            "NER completed without ASR or forced alignment. "
            "NER identifies entities but does not assign a risk score."
        )

    return out


VERIFY_SCRIPT = r"""
import sys
import os
import json
import traceback
import numpy as np

WEAK_WORD_SCORE = 0.4


def status(msg):
    sys.stderr.write("[status] " + msg + "\n")
    sys.stderr.flush()


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def emit_item(obj):
    status("item:" + json.dumps(obj, ensure_ascii=False))


def report_environment():
    import importlib.metadata as md
    log("VERIFY env python=" + sys.executable)
    for pkg in ("torch", "transformers", "whisperx"):
        try:
            log("   " + pkg + "==" + md.version(pkg))
        except Exception:
            log("   " + pkg + "==NOT INSTALLED")


def load_audio_16k(path):
    import soundfile as sf
    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        except ImportError:
            from math import gcd
            from scipy.signal import resample_poly
            divisor = gcd(int(sample_rate), 16000)
            audio = resample_poly(audio, 16000 // divisor, int(sample_rate) // divisor)
    return np.ascontiguousarray(audio, dtype=np.float32)


def alignment_stats(aligned, duration):
    words = []
    for segment in aligned.get("segments") or []:
        words.extend(segment.get("words") or [])
    words = [
        word for word in words
        if any(char.isalnum() for char in str(word.get("word", "")))
    ]
    if not words:
        raise RuntimeError("Alignment returned no words.")
    scored = []
    weak = []
    unaligned = []
    word_scores = []
    for index, word in enumerate(words):
        token = str(word.get("word", "")).strip()
        score = word.get("score")
        has_time = word.get("start") is not None and word.get("end") is not None
        valid_score = isinstance(score, (int, float)) and score == score
        score_value = float(score) if valid_score else None
        word_scores.append({
            "index": index,
            "word": token,
            "score": round(score_value, 3) if score_value is not None else None,
            "start": word.get("start"),
            "end": word.get("end"),
        })
        if valid_score:
            scored.append(score_value)
            if score_value < WEAK_WORD_SCORE:
                weak.append({
                    "word": token,
                    "score": round(score_value, 3),
                    "start": word.get("start"),
                    "end": word.get("end"),
                })
        if not valid_score or not has_time:
            unaligned.append(token)
    timed = [
        word for word in words
        if word.get("start") is not None and word.get("end") is not None
    ]
    first_start = float(timed[0]["start"]) if timed else 0.0
    last_end = float(timed[-1]["end"]) if timed else 0.0
    stats = {
        "ok": True,
        "word_count": len(words),
        "scored_count": len(scored),
        "weak_words": weak,
        "unaligned": unaligned,
        "word_scores": word_scores,
        "duration": round(duration, 3),
        "leading_gap": round(max(0.0, first_start), 3),
        "trailing_gap": round(max(0.0, duration - last_end), 3),
        "first_word": str(words[0].get("word", "")),
        "last_word": str(words[-1].get("word", "")),
    }
    if scored:
        ordered = sorted(scored)
        middle = len(ordered) // 2
        median = (
            ordered[middle]
            if len(ordered) % 2
            else 0.5 * (ordered[middle - 1] + ordered[middle])
        )
        stats["mean"] = round(sum(scored) / len(scored), 3)
        stats["median"] = round(median, 3)
        stats["min_score"] = round(ordered[0], 3)
    else:
        stats["mean"] = 0.0
        stats["median"] = 0.0
        stats["min_score"] = 0.0
    return stats


def main():
    args = sys.argv[1:8]
    if len(args) != 7:
        raise RuntimeError("Invalid verification arguments.")
    (
        input_json,
        whisper_dir,
        align_dir,
        enable_asr,
        enable_align,
        cancel_flag,
        output_json,
    ) = args
    enable_asr = enable_asr == "1"
    enable_align = enable_align == "1"

    with open(input_json, "r", encoding="utf-8") as handle:
        items = json.load(handle)["items"]

    report_environment()
    needs_torch = enable_asr or enable_align
    torch = None
    device = "cpu"
    compute_type = "int8"
    if needs_torch:
        import torch as torch_module
        torch = torch_module
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
    log("device=" + device)

    whisperx = None
    whisperx_error = None
    if enable_asr or enable_align:
        status("Importing WhisperX…")
        try:
            import whisperx as whisperx_module
            whisperx = whisperx_module
        except Exception as exc:
            whisperx_error = str(exc)
            log(traceback.format_exc())

    asr_model = None
    asr_error = whisperx_error
    if enable_asr:
        if whisperx is None:
            asr_error = asr_error or "WhisperX could not be imported."
        else:
            status("Loading WhisperX ASR model…")
            asr_options = {"beam_size": 5}
            try:
                asr_model = whisperx.load_model(
                    whisper_dir,
                    device,
                    compute_type=compute_type,
                    asr_options=asr_options,
                    vad_method="silero",
                )
            except TypeError:
                try:
                    asr_model = whisperx.load_model(
                        whisper_dir,
                        device,
                        compute_type=compute_type,
                        asr_options=asr_options,
                    )
                except Exception as exc:
                    asr_error = str(exc)
                    log(traceback.format_exc())
            except Exception as exc:
                asr_error = str(exc)
                log(traceback.format_exc())

    align_models = {}
    align_errors = {}
    if enable_align:
        os.makedirs(align_dir, exist_ok=True)

    results = []
    cancelled = False
    total = len(items)
    try:
        for number, item in enumerate(items, 1):
            if os.path.exists(cancel_flag):
                cancelled = True
                break
            key = item["key"]
            language = item["language"]
            text = " ".join(str(item.get("text", "")).split())
            entry = {
                "key": key,
                "ok": False,
                "asr": (
                    {"ok": False, "status": "disabled", "note": "disabled in options"}
                    if not enable_asr else {}
                ),
                "alignment": (
                    {"ok": False, "status": "disabled", "note": "disabled in options"}
                    if not enable_align else {}
                ),
            }
            status("Analyzing " + str(number) + "/" + str(total) + "…")
            audio = None
            duration = None
            if enable_asr or enable_align:
                try:
                    audio = load_audio_16k(item["audio_path"])
                    if audio.size < 1600:
                        raise RuntimeError("Audio is too short for analysis.")
                    duration = audio.size / 16000.0
                    entry["ok"] = True
                except Exception as exc:
                    entry["error"] = str(exc)
                    results.append(entry)
                    emit_item(entry)
                    continue
            else:
                entry["ok"] = True

            if enable_asr:
                if asr_model is None:
                    entry["asr"] = {
                        "ok": False,
                        "error": asr_error or "WhisperX ASR model is unavailable.",
                    }
                else:
                    try:
                        asr_result = asr_model.transcribe(
                            audio,
                            language=language,
                            task="transcribe",
                        )
                        parts = [
                            str(segment.get("text", "")).strip()
                            for segment in asr_result.get("segments", [])
                        ]
                        entry["asr"] = {
                            "ok": True,
                            "text": " ".join(part for part in parts if part).strip(),
                            "language": asr_result.get("language") or language,
                        }
                    except Exception as exc:
                        log(traceback.format_exc())
                        entry["asr"] = {"ok": False, "error": str(exc)}

            if os.path.exists(cancel_flag):
                cancelled = True
                results.append(entry)
                emit_item(entry)
                break

            if enable_align:
                if whisperx is None:
                    entry["alignment"] = {
                        "ok": False,
                        "error": whisperx_error or "WhisperX could not be imported.",
                    }
                elif language in align_errors:
                    entry["alignment"] = {
                        "ok": False,
                        "error": align_errors[language],
                    }
                else:
                    try:
                        if language not in align_models:
                            status("Loading alignment model (" + language + ")…")
                            try:
                                align_models[language] = whisperx.load_align_model(
                                    language_code=language,
                                    device=device,
                                    model_dir=align_dir,
                                )
                            except Exception as exc:
                                align_errors[language] = str(exc)
                                raise
                        model, metadata = align_models[language]
                        segments = [{"text": text, "start": 0.0, "end": duration}]
                        aligned = None
                        last_error = None
                        for method in ("nearest", "linear"):
                            try:
                                aligned = whisperx.align(
                                    segments,
                                    model,
                                    metadata,
                                    audio,
                                    device,
                                    interpolate_method=method,
                                    return_char_alignments=False,
                                    print_progress=False,
                                )
                                break
                            except Exception as exc:
                                last_error = exc
                        if aligned is None:
                            raise RuntimeError(str(last_error or "Alignment failed."))
                        entry["alignment"] = alignment_stats(aligned, duration)
                    except Exception as exc:
                        log(traceback.format_exc())
                        entry["alignment"] = {"ok": False, "error": str(exc)}

            if os.path.exists(cancel_flag):
                cancelled = True
                results.append(entry)
                emit_item(entry)
                break

            results.append(entry)
            emit_item(entry)
    finally:
        try:
            if asr_model is not None:
                del asr_model
            align_models.clear()
            if torch is not None and device == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass

    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump({"results": results, "cancelled": cancelled}, handle, ensure_ascii=False)
    status("Verification finished")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        sys.exit(1)
"""

class VerificationWorker(BaseWorker):
    item_done = pyqtSignal(int, dict)
    finished = pyqtSignal(dict)

    def __init__(self, items: List[Dict], whisper_model_dir: str,
                 enable_asr: bool, enable_align: bool,
                 align_engine_id: str = "whisperx",
                 align_model_id: str = "auto",
                 align_device: str = "cpu"):
        super().__init__()
        self.items = list(items)
        self.whisper_model_dir = whisper_model_dir
        self.enable_asr = bool(enable_asr)
        self.enable_align = bool(enable_align)
        self.align_engine_id = str(align_engine_id or "whisperx")
        self.align_model_id = str(align_model_id or "auto")
        self.align_device = str(align_device or "cpu")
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

    def run(self) -> None:
        in_fd, in_path = tempfile.mkstemp(
            suffix=".json",
            prefix="verify_in_",
        )
        os.close(in_fd)
        flag_fd, flag_path = tempfile.mkstemp(
            suffix=".flag",
            prefix="verify_cancel_",
        )
        os.close(flag_fd)
        os.unlink(flag_path)
        self._cancel_flag = flag_path
        if self._cancelled:
            with open(flag_path, "w", encoding="utf-8"):
                pass
        try:
            payload = {
                "items": [
                    {
                        "key": item["index"],
                        "audio_path": item["path"],
                        "text": item["expected_text"],
                        "language": item["language"],
                    }
                    for item in self.items
                ]
            }
            with open(in_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)

            def on_status(message: str) -> None:
                if message.startswith("item:"):
                    try:
                        item_result = json.loads(message[5:])
                        self.item_done.emit(
                            int(item_result.get("key", -1)),
                            item_result,
                        )
                        return
                    except Exception:
                        pass
                self.status.emit(message)

            timeout = WHISPERX_TIMEOUT_S + 150 * len(self.items)
            result = _run_asr_script(
                VERIFY_SCRIPT,
                [
                    in_path,
                    self.whisper_model_dir,
                    str(WHISPERX_ALIGN_DIR),
                    "1" if self.enable_asr else "0",
                    "0",
                    flag_path,
                ],
                timeout,
                None,
                on_status,
            )
            result.setdefault("results", [])
            result_by_key = {
                entry.get("key"): entry
                for entry in result["results"]
                if isinstance(entry, dict) and entry.get("key") is not None
            }
            if self.enable_align and not result.get("cancelled") and not self._cancelled:
                alignment_items = []
                for item in self.items:
                    key = item["index"]
                    base_result = result_by_key.get(key)
                    if base_result is None or not base_result.get("ok"):
                        continue
                    alignment_items.append({
                        "key": key,
                        "audio_path": item["path"],
                        "text": item["expected_text"],
                        "language": item["language"],
                    })

                def apply_alignment(key: int, alignment_result: Dict) -> None:
                    base_result = result_by_key.get(int(key))
                    if base_result is None:
                        return
                    base_result["alignment"] = dict(alignment_result)
                    self.item_done.emit(int(key), dict(base_result))

                if alignment_items:
                    try:
                        engine = alignment_engines.get_engine(self.align_engine_id)
                        if engine is None:
                            raise RuntimeError(
                                f"Unknown alignment engine: {self.align_engine_id}"
                            )
                        alignment_result = engine.align(
                            alignment_items,
                            model=self.align_model_id,
                            language="",
                            device=self.align_device,
                            status_cb=lambda message: self.status.emit(message),
                            item_cb=None,
                            cancel_flag=flag_path,
                            options={},
                        )
                        for aligned_item in alignment_result.get("results", []):
                            if not isinstance(aligned_item, dict):
                                continue
                            key = aligned_item.get("key")
                            if key is not None:
                                apply_alignment(key, aligned_item)
                        if alignment_result.get("cancelled"):
                            result["cancelled"] = True
                    except Exception as exc:
                        error_result = {
                            "ok": False,
                            "error": str(exc) or exc.__class__.__name__,
                            "engine_id": self.align_engine_id,
                        }
                        engine = alignment_engines.get_engine(self.align_engine_id)
                        if engine is not None:
                            error_result["engine_name"] = engine.display_name
                        for alignment_item in alignment_items:
                            apply_alignment(
                                alignment_item["key"],
                                error_result,
                            )

            if self._cancelled or os.path.exists(flag_path):
                result["cancelled"] = True
            result["alignment_engine"] = self.align_engine_id if self.enable_align else ""
            self.finished.emit(result)
        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            for temporary_path in (in_path, flag_path):
                try:
                    if os.path.exists(temporary_path):
                        os.remove(temporary_path)
                except OSError:
                    pass
            self._cancel_flag = ""


class VerificationOptionsDialog(QDialog):
    def __init__(self, parent, checked_count: int, all_count: int,
                 whisper_backend: WhisperBackend):
        super().__init__(parent)
        self.setWindowTitle("Audio Verification")
        self.setModal(True)
        self.setMinimumSize(560, 360)
        self._fitted = False

        def make_hint(text: str) -> QLabel:
            label = QLabel(text)
            label.setWordWrap(True)
            label.setStyleSheet(
                f"color:{C['text3']};font-size:10px;font-style:italic;"
            )
            return label

        def make_grid() -> QGridLayout:
            grid = QGridLayout()
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            grid.setColumnStretch(1, 1)
            return grid

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        self._content = QWidget()
        columns = QHBoxLayout(self._content)
        columns.setContentsMargins(0, 0, 4, 0)
        columns.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(10)
        right = QVBoxLayout()
        right.setSpacing(10)
        columns.addLayout(left, 1)
        columns.addLayout(right, 1)

        scope_group = QGroupBox("Scope")
        scope_grid = make_grid()
        scope_group.setLayout(scope_grid)

        self._radio_checked = QRadioButton(f"Checked fragments ({checked_count})")
        self._radio_all = QRadioButton(f"All fragments ({all_count})")
        self._group = QButtonGroup(self)
        self._group.addButton(self._radio_checked)
        self._group.addButton(self._radio_all)

        want_all = _LAST_CHOICE.get("scope") == "all" or checked_count == 0
        self._radio_all.setChecked(want_all)
        self._radio_checked.setChecked(not want_all)
        self._radio_checked.setEnabled(checked_count > 0)
        self._radio_all.setEnabled(all_count > 0)

        radio_box = QVBoxLayout()
        radio_box.setSpacing(4)
        radio_box.addWidget(self._radio_checked)
        radio_box.addWidget(self._radio_all)

        scope_grid.addWidget(
            QLabel("Fragments:"), 0, 0, Qt.AlignmentFlag.AlignTop
        )
        scope_grid.addLayout(radio_box, 0, 1)

        self._lang = QComboBox()
        self._lang.addItem("Auto-detect", "")
        for code, name in sorted(
            audio_cleanup.LANGUAGE_NAMES.items(),
            key=lambda item: item[1],
        ):
            if code in audio_cleanup.ALIGN_LANGUAGE_CODES:
                self._lang.addItem(f"{name} ({code})", code)

        language_index = self._lang.findData(_LAST_CHOICE.get("language") or "")
        self._lang.setCurrentIndex(
            language_index if language_index >= 0 else 0
        )
        scope_grid.addWidget(QLabel("Audio language:"), 1, 0)
        scope_grid.addWidget(self._lang, 1, 1)
        left.addWidget(scope_group)

        asr_group = QGroupBox("ASR Transcription Engines")
        asr_layout = QVBoxLayout(asr_group)
        asr_layout.setSpacing(6)
        asr_grid = make_grid()
        asr_layout.addLayout(asr_grid)

        self._wx_asr = QCheckBox("WhisperX ASR")
        self._wx_asr.setChecked(
            bool(_LAST_CHOICE.get("whisperx_asr", True))
        )

        self._size = QComboBox()
        self._size.setToolTip("Whisper model size")
        default_index = 0
        preferred = _LAST_CHOICE.get("size")

        for model_size in WHISPER_SIZES:
            ready = whisper_backend.is_downloaded(model_size)
            state = "ready" if ready else "not downloaded"
            self._size.addItem(
                f"{model_size} ({WHISPER_SIZE_MB.get(model_size, '')}, {state})",
                model_size,
            )
            if preferred == model_size:
                default_index = self._size.count() - 1

        if preferred is None:
            for index in range(self._size.count() - 1, -1, -1):
                if whisper_backend.is_downloaded(
                    self._size.itemData(index)
                ):
                    default_index = index
                    break

        self._size.setCurrentIndex(default_index)
        self._size.setEnabled(self._wx_asr.isChecked())
        asr_grid.addWidget(self._wx_asr, 0, 0)
        asr_grid.addWidget(self._size, 0, 1)
        asr_row = 1

        self._extra_boxes = {}
        saved_extra = _LAST_CHOICE.get("extra") or {}

        for engine in asr_engines.registered_engines():
            if engine.engine_id == "whisperx":
                continue

            ready, reason = engine.is_ready()
            saved = saved_extra.get(engine.engine_id) or {}

            checkbox = QCheckBox(engine.display_name)
            combo = QComboBox()

            for model_id, model_label in engine.models():
                combo.addItem(model_label, model_id)

            model_index = combo.findData(
                saved.get("model") or engine.default_model()
            )
            combo.setCurrentIndex(
                model_index if model_index >= 0 else 0
            )

            checkbox.setEnabled(ready)
            combo.setEnabled(ready and bool(saved.get("on", False)))
            checkbox.setChecked(
                ready and bool(saved.get("on", False))
            )

            if not ready:
                checkbox.setToolTip(reason)
                combo.setToolTip(reason)

            checkbox.toggled.connect(combo.setEnabled)
            checkbox.toggled.connect(self._update_primary_asr_options)

            asr_grid.addWidget(checkbox, asr_row, 0)
            asr_grid.addWidget(combo, asr_row, 1)
            asr_row += 1

            self._extra_boxes[engine.engine_id] = (checkbox, combo)

        primary_label = QLabel("Primary transcript:")
        primary_label.setToolTip("Primary transcript for risk scoring")
        self._primary_asr_combo = QComboBox()
        self._primary_asr_combo.setToolTip("Primary transcript for risk scoring")
        self._primary_asr_preferred = str(
            _LAST_CHOICE.get("primary_asr") or "whisperx"
        )

        asr_grid.addWidget(primary_label, asr_row, 0)
        asr_grid.addWidget(self._primary_asr_combo, asr_row, 1)

        asr_layout.addWidget(make_hint(
            "When multiple ASR engines are selected, the primary transcript drives "
            "WER/CER and local-change analysis. Other engines provide independent comparison."
        ))
        left.addWidget(asr_group)

        left.addStretch(1)

        self._align_group = QGroupBox("WhisperX Forced Alignment")
        align_layout = QVBoxLayout(self._align_group)
        align_layout.setSpacing(6)

        self._wx_align = QCheckBox(
            "Align the expected text directly to the audio"
        )
        self._wx_align.setChecked(
            bool(_LAST_CHOICE.get("whisperx_align", True))
        )
        align_layout.addWidget(self._wx_align)

        self._align_grid = make_grid()
        align_layout.addLayout(self._align_grid)

        align_layout.addWidget(make_hint(
            "Uses the expected text and the audio. It does not require ASR transcription "
            "or a downloaded Whisper ASR model."
        ))
        right.addWidget(self._align_group)

        ner_group = QGroupBox("Named Entity Recognition (NER)")
        ner_layout = QVBoxLayout(ner_group)
        ner_layout.setSpacing(6)

        self._ner_ready = False
        self._ner_box = QCheckBox("Detect named entities")
        ner_layout.addWidget(self._ner_box)

        ner_grid = make_grid()
        ner_layout.addLayout(ner_grid)

        self._ner_provider_combo = QComboBox()
        for provider in ner.registered_providers():
            self._ner_provider_combo.addItem(
                provider.display_name,
                provider.provider_id,
            )
        ner_grid.addWidget(QLabel("Provider:"), 0, 0)
        ner_grid.addWidget(self._ner_provider_combo, 0, 1, 1, 2)

        self._ner_model_combo = QComboBox()
        ner_grid.addWidget(QLabel("Model:"), 1, 0)
        ner_grid.addWidget(self._ner_model_combo, 1, 1, 1, 2)

        self._ner_device = QComboBox()
        self._ner_device.addItem("CPU", "cpu")
        self._ner_device.addItem("CUDA (GPU)", "cuda")
        ner_grid.addWidget(QLabel("Device:"), 2, 0)
        ner_grid.addWidget(self._ner_device, 2, 1, 1, 2)

        self._ner_threshold = QSlider(Qt.Orientation.Horizontal)
        self._ner_threshold.setRange(5, 95)
        self._ner_threshold_label = QLabel("0.50")
        ner_grid.addWidget(QLabel("Confidence threshold:"), 3, 0)
        ner_grid.addWidget(self._ner_threshold, 3, 1)
        ner_grid.addWidget(self._ner_threshold_label, 3, 2)

        self._ner_hint = make_hint("")
        ner_layout.addWidget(self._ner_hint)
        ner_layout.addWidget(make_hint(
            "Runs independently of all other analyses. Entities reduce false alarms for "
            "proper nouns. NER never blocks the report; on failure, capitalization-based "
            "detection is used instead."
        ))
        right.addWidget(ner_group)
        right.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self._content)
        scroll.viewport().setAutoFillBackground(False)
        self._content.setAutoFillBackground(False)
        root.addWidget(scroll, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(
            QDialogButtonBox.StandardButton.Ok
        ).setText("Start")

        self._button_box = buttons
        self._ok_btn = buttons.button(
            QDialogButtonBox.StandardButton.Ok
        )

        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._wx_asr.toggled.connect(self._size.setEnabled)
        self._wx_asr.toggled.connect(self._update_primary_asr_options)
        self._wx_asr.toggled.connect(self._update_validation)
        self._primary_asr_combo.currentIndexChanged.connect(
            self._on_primary_asr_changed
        )

        self._update_primary_asr_options()

        self._wx_align.toggled.connect(self._update_validation)

        for checkbox, _ in self._extra_boxes.values():
            checkbox.toggled.connect(self._update_validation)

        self._ner_box.toggled.connect(self._update_validation)
        self._ner_provider_combo.currentIndexChanged.connect(
            self._on_ner_provider_changed
        )
        self._ner_model_combo.currentIndexChanged.connect(
            self._refresh_ner_state
        )
        self._ner_threshold.valueChanged.connect(
            self._on_ner_threshold_changed
        )

        saved_ner = ner.load_settings()

        provider_index = self._ner_provider_combo.findData(
            saved_ner.provider
        )
        if provider_index < 0 and self._ner_provider_combo.count():
            provider_index = 0

        if provider_index >= 0:
            self._ner_provider_combo.setCurrentIndex(provider_index)

        self._refresh_ner_models(saved_ner.model)

        device_index = self._ner_device.findData(saved_ner.device)
        self._ner_device.setCurrentIndex(
            device_index if device_index >= 0 else 0
        )

        self._ner_threshold.setValue(
            int(round(saved_ner.threshold * 100))
        )
        self._on_ner_threshold_changed(
            self._ner_threshold.value()
        )

        self._ner_box.setChecked(saved_ner.enabled)
        self._refresh_ner_state()
        self._update_validation()

    def showEvent(self, event) -> None:
        if not self._fitted:
            self._fitted = True
            self._fit_to_screen()
        super().showEvent(event)

    def _fit_to_screen(self) -> None:
        screen = self.screen()
        if screen is None:
            return
        available = screen.availableGeometry()
        max_width = int(available.width() * 0.94)
        max_height = int(available.height() * 0.92)

        margins = self.layout().contentsMargins()
        spacing = self.layout().spacing()
        width = min(940, max_width)

        inner_layout = self._content.layout()
        inner_width = max(width - margins.left() - margins.right() - 20, 100)
        inner_height = inner_layout.totalHeightForWidth(inner_width)
        if inner_height <= 0:
            inner_height = self._content.sizeHint().height()

        chrome_height = (
            self._button_box.sizeHint().height()
            + spacing
            + margins.top()
            + margins.bottom()
        )
        height = min(inner_height + chrome_height + 4, max_height)
        self.resize(width, height)

        parent = self.parentWidget()
        center = (
            parent.window().frameGeometry().center()
            if parent is not None else available.center()
        )
        x = center.x() - width // 2
        y = center.y() - height // 2
        x = max(available.left(), min(x, available.right() - width + 1))
        y = max(available.top() + 32, min(y, available.bottom() - height - 8))
        self.move(x, y)

    def _on_primary_asr_changed(self, *_args) -> None:
        selected = self._primary_asr_combo.currentData()
        if selected:
            self._primary_asr_preferred = str(selected)

    def _update_primary_asr_options(self, *_args) -> None:
        combo = getattr(self, "_primary_asr_combo", None)
        if combo is None:
            return
        preferred = str(
            combo.currentData() or getattr(self, "_primary_asr_preferred", "")
            or _LAST_CHOICE.get("primary_asr") or "whisperx"
        )
        selected = []
        if self._wx_asr.isChecked():
            selected.append(("whisperx", "WhisperX"))
        for engine_id, (checkbox, _model_combo) in self._extra_boxes.items():
            if checkbox.isChecked():
                engine = asr_engines.get_engine(engine_id)
                selected.append((engine_id, engine.display_name if engine else engine_id))
        combo.blockSignals(True)
        combo.clear()
        for engine_id, label in selected:
            combo.addItem(label, engine_id)
        index = combo.findData(preferred)
        if index < 0 and combo.count():
            index = combo.findData("whisperx")
        if index < 0 and combo.count():
            index = 0
        if index >= 0:
            combo.setCurrentIndex(index)
            self._primary_asr_preferred = str(combo.currentData())
        combo.setEnabled(combo.count() > 1)
        combo.blockSignals(False)

    def _update_validation(self):
        selected = (
            self._wx_asr.isChecked()
            or self._wx_align.isChecked()
            or any(checkbox.isChecked() for checkbox, _ in self._extra_boxes.values())
            or (self._ner_box.isChecked() and self.ner_available())
        )
        self._ok_btn.setEnabled(selected)

    @staticmethod
    def _set_combo_item_enabled(combo: QComboBox, index: int, enabled: bool) -> None:
        model = combo.model()
        item = model.item(index) if hasattr(model, "item") else None
        if item is not None:
            item.setEnabled(enabled)

    def _current_ner_provider(self):
        provider_id = str(self._ner_provider_combo.currentData() or "")
        return ner.get_provider(provider_id) if provider_id else None

    def _on_ner_provider_changed(self, *_args) -> None:
        preferred = str(self._ner_model_combo.currentData() or "")
        self._refresh_ner_models(preferred)

    def _on_ner_threshold_changed(self, value: int) -> None:
        self._ner_threshold_label.setText(f"{value / 100.0:.2f}")

    def _refresh_ner_models(self, preferred: str = "") -> None:
        provider = self._current_ner_provider()
        self._ner_model_combo.blockSignals(True)
        self._ner_model_combo.clear()
        if provider is not None:
            for model_id, model_label in provider.models():
                self._ner_model_combo.addItem(model_label, model_id)
                index = self._ner_model_combo.count() - 1
                try:
                    present = provider.model_files_present(model_id)
                except Exception:
                    present = False
                self._set_combo_item_enabled(self._ner_model_combo, index, present)
        target = preferred or (provider.default_model() if provider is not None else "")
        index = self._ner_model_combo.findData(target)
        if index < 0 and self._ner_model_combo.count():
            index = 0
        if index >= 0:
            self._ner_model_combo.setCurrentIndex(index)
        self._ner_model_combo.blockSignals(False)
        self._refresh_ner_state()

    def _refresh_ner_state(self, *_args) -> None:
        for index in range(self._ner_provider_combo.count()):
            provider_id = str(self._ner_provider_combo.itemData(index) or "")
            provider = ner.get_provider(provider_id) if provider_id else None
            item_ready = False
            if provider is not None:
                try:
                    item_ready, _reason = provider.is_ready()
                except Exception:
                    item_ready = False
            self._set_combo_item_enabled(self._ner_provider_combo, index, item_ready)
        provider = self._current_ner_provider()
        model = str(self._ner_model_combo.currentData() or "")
        ready, reason = False, "No NER provider is available."
        if provider is not None:
            try:
                ready, reason = provider.is_ready(model or None)
            except Exception as exc:
                ready, reason = False, str(exc) or exc.__class__.__name__
        self._ner_ready = bool(ready)
        self._ner_box.setEnabled(self._ner_ready)
        self._ner_device.setEnabled(self._ner_ready)
        self._ner_threshold.setEnabled(self._ner_ready)
        self._ner_threshold_label.setEnabled(self._ner_ready)
        self._ner_model_combo.setEnabled(self._ner_model_combo.count() > 0)
        if self._ner_ready:
            self._ner_hint.setText(f"{provider.display_name} is ready.")
        else:
            self._ner_hint.setText(reason or "NER is not available.")
        self._update_validation()

    def ner_available(self) -> bool:
        return bool(self._ner_ready)

    def ner_settings(self) -> ner.NerSettings:
        provider = self._current_ner_provider()
        return ner.NerSettings(
            enabled=bool(self._ner_box.isChecked() and self.ner_available()),
            provider=provider.provider_id if provider is not None else ner.DEFAULT_PROVIDER_ID,
            model=str(self._ner_model_combo.currentData() or ""),
            device=str(self._ner_device.currentData() or "cpu"),
            threshold=self._ner_threshold.value() / 100.0,
        ).normalized()

    def accept(self) -> None:
        ner.save_settings(self.ner_settings())
        super().accept()

    def scope(self) -> str:
        return "all" if self._radio_all.isChecked() else "checked"

    def language(self) -> Optional[str]:
        return str(self._lang.currentData() or "") or None

    def size(self) -> str:
        return str(self._size.currentData() or "")

    def whisperx_asr_enabled(self) -> bool:
        return self._wx_asr.isChecked()

    def whisperx_align_enabled(self) -> bool:
        return self._wx_align.isChecked()

    def primary_asr_engine(self) -> Optional[str]:
        value = self._primary_asr_combo.currentData()
        return str(value) if value else None

    def extra_engines(self) -> List[Dict]:
        selected = []
        for engine_id, (checkbox, combo) in self._extra_boxes.items():
            if checkbox.isChecked():
                selected.append({
                    "engine": engine_id,
                    "model": str(combo.currentData() or ""),
                })
        return selected

    def extra_state(self) -> Dict:
        return {
            engine_id: {
                "on": checkbox.isChecked(),
                "model": str(combo.currentData() or ""),
            }
            for engine_id, (checkbox, combo) in self._extra_boxes.items()
        }


class ModularVerificationOptionsDialog(VerificationOptionsDialog):
    def __init__(self, parent, checked_count: int, all_count: int,
                 whisper_backend: WhisperBackend):
        super().__init__(parent, checked_count, all_count, whisper_backend)
        self._align_group.setTitle("Forced Alignment Engine")
        grid = self._align_grid
        self._align_engine_combo = QComboBox(self._align_group)
        engines = alignment_engines.registered_engines()
        for engine in engines:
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
        grid.addWidget(QLabel("Engine:"), 0, 0)
        grid.addWidget(self._align_engine_combo, 0, 1)
        self._align_model_combo = QComboBox(self._align_group)
        grid.addWidget(QLabel("Model:"), 1, 0)
        grid.addWidget(self._align_model_combo, 1, 1)
        self._align_device_combo = QComboBox(self._align_group)
        self._align_device_combo.addItem("CPU", "cpu")
        self._align_device_combo.addItem("CUDA (GPU)", "cuda")
        device_index = self._align_device_combo.findData(
            _LAST_CHOICE.get("alignment_device") or "cpu"
        )
        self._align_device_combo.setCurrentIndex(
            device_index if device_index >= 0 else 0
        )
        grid.addWidget(QLabel("Device:"), 2, 0)
        grid.addWidget(self._align_device_combo, 2, 1)
        self._align_status = QLabel("")
        self._align_status.setWordWrap(True)
        self._align_status.setStyleSheet(
            f"color:{C['text3']};font-size:10px;font-style:italic;"
        )
        grid.addWidget(self._align_status, 3, 0, 1, 2)
        self._align_engine_combo.currentIndexChanged.connect(
            self._refresh_alignment_models
        )
        self._refresh_alignment_models()
        self._apply_tooltips()

    def _apply_tooltips(self) -> None:
        groups = {group.title(): group for group in self.findChildren(QGroupBox)}

        def tip(text, *widgets):
            for widget in widgets:
                if widget is not None:
                    widget.setToolTip(text)

        def label_in(group_title, text):
            group = groups.get(group_title)
            if group is None:
                return None
            for candidate in group.findChildren(QLabel):
                if candidate.text() == text:
                    return candidate
            return None

        tip(
            "Choose which pieces of generated speech should be checked, "
            "and in which language they were spoken.",
            groups.get("Scope"),
        )
        tip(
            "Only check the fragments you have ticked in the fragment list.",
            self._radio_checked,
        )
        tip(
            "Check every fragment in the list, whether it is ticked or not.",
            self._radio_all,
        )
        tip("Which fragments will be checked.", label_in("Scope", "Fragments:"))
        language_tip = (
            "The language spoken in the audio.\n"
            "Auto-detect lets the program guess, which works for most recordings. "
            "Pick the language yourself if the fragments are very short "
            "or the results look wrong."
        )
        tip(language_tip, self._lang, label_in("Scope", "Audio language:"))

        tip(
            "The program that listens to each fragment and writes down what it hears. "
            "That text is then compared with the text the fragment should say. "
            "If they differ, the fragment may contain a mistake.",
            groups.get("ASR Transcription Engines"),
        )
        tip(
            "Listen to every fragment with WhisperX and compare what it hears "
            "with the expected text.",
            self._wx_asr,
        )
        tip(
            "The size of the listening model. Bigger models are usually more accurate "
            "but slower and need more memory. Models marked \"not downloaded\" "
            "must be downloaded first.",
            self._size,
        )
        for engine_id, (checkbox, combo) in self._extra_boxes.items():
            name = checkbox.text()
            if not checkbox.toolTip():
                checkbox.setToolTip(
                    f"Also listen to every fragment with {name}. "
                    "A second listener gives a second opinion and can catch more problems, "
                    "but it makes the check take longer."
                )
            if not combo.toolTip():
                combo.setToolTip(
                    f"The version of {name} to use. "
                    "Bigger versions are usually more accurate but slower."
                )
        primary_tip = (
            "When you use more than one listener, choose the one you trust most. "
            "Its text is used for the main score. "
            "The other listeners are only used as a second opinion.\n"
            "This is only available when two or more listeners are selected."
        )
        tip(
            primary_tip,
            self._primary_asr_combo,
            label_in("ASR Transcription Engines", "Primary transcript:"),
        )

        tip(
            "Checks how well each word of the expected text fits the sound. "
            "A word that fits badly may have been skipped, mumbled or pronounced wrongly.",
            groups.get("Forced Alignment Engine"),
        )
        tip(
            "Match the expected text directly to the audio and see how well they fit. "
            "This does not need a listening model, so it is quick.",
            self._wx_align,
        )
        engine_tip = "The tool that matches the words of the text to the sound."
        tip(
            engine_tip,
            self._align_engine_combo,
            label_in("Forced Alignment Engine", "Engine:"),
        )
        model_tip = (
            "The version of the matching tool. "
            "The default choice is usually the best one."
        )
        tip(
            model_tip,
            self._align_model_combo,
            label_in("Forced Alignment Engine", "Model:"),
        )
        device_tip = (
            "CPU works on every computer but is slower.\n"
            "CUDA (GPU) uses an NVIDIA graphics card and is much faster, "
            "but only works if you have one."
        )
        tip(
            device_tip,
            self._align_device_combo,
            label_in("Forced Alignment Engine", "Device:"),
        )
        tip(
            "Shows whether the chosen matching tool is installed and ready to use.",
            self._align_status,
        )

        tip(
            "Finds names of people, places and companies in the text. "
            "Unusual names are often pronounced differently than expected, "
            "so knowing them helps avoid false alarms.",
            groups.get("Named Entity Recognition (NER)"),
        )
        tip(
            "Look for names in the text and treat them more gently when judging "
            "whether the pronunciation is wrong. "
            "If this tool is not installed, the option is greyed out.",
            self._ner_box,
        )
        tip(
            "The tool used to find names. Greyed-out choices are not installed.",
            self._ner_provider_combo,
            label_in("Named Entity Recognition (NER)", "Provider:"),
        )
        tip(
            "The version of the name-finding tool. "
            "Greyed-out choices have not been downloaded yet.",
            self._ner_model_combo,
            label_in("Named Entity Recognition (NER)", "Model:"),
        )
        tip(
            device_tip,
            self._ner_device,
            label_in("Named Entity Recognition (NER)", "Device:"),
        )
        threshold_tip = (
            "How sure the program must be before it treats a word as a name.\n"
            "A lower value finds more names, but some may be wrong.\n"
            "A higher value finds fewer names, but they are more reliable."
        )
        tip(
            threshold_tip,
            self._ner_threshold,
            self._ner_threshold_label,
            label_in("Named Entity Recognition (NER)", "Confidence threshold:"),
        )
        tip(
            "Shows whether the name-finding tool is installed and ready to use.",
            self._ner_hint,
        )

        tip(
            "Start the check with the options above.\n"
            "This button stays greyed out until at least one check is selected.",
            self._ok_btn,
        )
        tip(
            "Close this window without checking anything.",
            self._button_box.button(QDialogButtonBox.StandardButton.Cancel),
        )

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

class _MiniPlayer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = None
        self._sr = 44100
        self._cursor = 0
        self._playing = False
        self._stream = None
        self._path = None
        self._play_gen = 0
        self._natural_end = False
        self._stream_finished = False
        self._seek_was_playing = False
        self._volume = 1.0
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self._name = QLabel("No fragment selected")
        self._name.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        self._name.setToolTip("The fragment that is loaded in the player.")
        lay.addWidget(self._name)
        row = QHBoxLayout()
        row.setSpacing(6)
        self._play_btn = QPushButton("▶ Play")
        self._play_btn.setFixedHeight(28)
        self._play_btn.setEnabled(False)
        self._play_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._play_btn.setToolTip("Play or pause the selected fragment.")
        self._play_btn.clicked.connect(self._toggle)
        self._stop_btn = QPushButton("⏹ Stop")
        self._stop_btn.setFixedHeight(28)
        self._stop_btn.setEnabled(False)
        self._stop_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._stop_btn.setToolTip("Stop playing and go back to the start of the fragment.")
        self._stop_btn.clicked.connect(self.stop)
        self._seek = QSlider(Qt.Orientation.Horizontal)
        self._seek.setRange(0, 1000)
        self._seek.setEnabled(False)
        self._seek.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._seek.setToolTip("Drag to jump to another moment in the fragment.")
        self._seek.sliderMoved.connect(self._seek_moved)
        self._seek.sliderPressed.connect(self._seek_pressed)
        self._seek.sliderReleased.connect(self._seek_released)
        self._time = QLabel("00:00:00 / 00:00:00")
        self._time.setStyleSheet("color:" + C["text2"] + ";font-size:11px;font-family:'Consolas',monospace;")
        self._time.setToolTip("Current time and total length of the fragment.")
        self._vol_slider = QSlider(Qt.Orientation.Horizontal)
        self._vol_slider.setRange(0, 100)
        self._vol_slider.setValue(100)
        self._vol_slider.setFixedWidth(80)
        self._vol_slider.setToolTip("How loud the playback is. This does not change the audio itself.")
        self._vol_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._vol_slider.valueChanged.connect(self._on_volume_changed)
        row.addWidget(self._play_btn)
        row.addWidget(self._stop_btn)
        row.addWidget(self._seek, 1)
        row.addWidget(self._time)
        row.addWidget(self._vol_slider)
        lay.addLayout(row)

    def _on_volume_changed(self, value: int) -> None:
        self._volume = value / 100.0

    def load(self, path: str) -> None:
        self.stop()
        self._data = None
        self._path = path
        try:
            audio, sr = sf.read(path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            self._data = audio
            self._sr = sr
            self._cursor = 0
            self._name.setText(Path(path).name)
            self._play_btn.setEnabled(True)
            self._stop_btn.setEnabled(True)
            self._seek.setEnabled(True)
            self._update_time()
        except Exception as exc:
            self._name.setText(f"Cannot load audio: {exc}")
            self._play_btn.setEnabled(False)
            self._stop_btn.setEnabled(False)
            self._seek.setEnabled(False)

    def play_file(self, path: str) -> None:
        if path != self._path or self._data is None:
            self.load(path)
        else:
            self.stop()
        self._play()

    def _toggle(self):
        if self._playing:
            self._pause()
        else:
            self._play()

    def _close_stream(self):
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _play(self):
        if self._data is None:
            return
        if self._cursor >= len(self._data):
            self._cursor = 0
        self._close_stream()
        self._play_gen += 1
        gen = self._play_gen
        self._natural_end = False
        self._stream_finished = False
        self._playing = True
        self._play_btn.setText("■ Pause")
        audio = self._data
        end = len(audio)
        pos = self._cursor

        def cb(out, frames, ti, st):
            nonlocal pos
            if not self._playing or gen != self._play_gen:
                raise sd.CallbackStop()
            n = min(frames, end - pos)
            if n <= 0:
                out[:] = 0
                self._natural_end = True
                raise sd.CallbackStop()
            out[:n, 0] = audio[pos:pos + n] * self._volume
            if frames > n:
                out[n:] = 0
            pos += n
            self._cursor = pos
            if pos >= end:
                self._natural_end = True

        def finished():
            self._stream_finished = True

        try:
            self._stream = sd.OutputStream(
                samplerate=self._sr, channels=1, dtype="float32",
                callback=cb, finished_callback=finished)
            self._stream.start()
            self._timer.start()
        except Exception:
            self._playing = False
            self._play_btn.setText("▶ Play")
            self._close_stream()

    def _pause(self):
        self._play_gen += 1
        self._playing = False
        self._play_btn.setText("▶ Play")
        self._timer.stop()
        self._close_stream()
        self._update_time()

    def stop(self):
        self._play_gen += 1
        self._playing = False
        self._play_btn.setText("▶ Play")
        self._timer.stop()
        self._close_stream()
        self._cursor = 0
        self._natural_end = False
        self._stream_finished = False
        self._seek.setValue(0)
        self._update_time()

    def _finish_natural(self):
        self._playing = False
        self._play_btn.setText("▶ Play")
        self._timer.stop()
        self._close_stream()
        self._cursor = 0
        self._natural_end = False
        self._stream_finished = False
        self._seek.setValue(0)
        self._update_time()

    def _tick(self):
        if self._stream_finished:
            self._stream_finished = False
            if self._natural_end and self._playing:
                self._finish_natural()
                return
        self._update_time()

    def _update_time(self):
        if self._data is None:
            self._time.setText("00:00:00 / 00:00:00")
            return
        total = max(1, len(self._data))
        if not self._seek.isSliderDown():
            self._seek.setValue(int(self._cursor / total * 1000))
        self._time.setText(f"{_fmt(self._cursor / max(1, self._sr))} / "
                           f"{_fmt(len(self._data) / max(1, self._sr))}")

    def _seek_pressed(self):
        self._seek_was_playing = self._playing
        if self._playing:
            self._pause()

    def _seek_moved(self, value: int):
        if self._data is not None:
            self._cursor = int(value / 1000 * len(self._data))
            self._update_time()

    def _seek_released(self):
        if self._data is not None:
            self._cursor = int(self._seek.value() / 1000 * len(self._data))
        if self._seek_was_playing:
            self._seek_was_playing = False
            self._play()

    def shutdown(self):
        self._play_gen += 1
        self._playing = False
        self._timer.stop()
        self._close_stream()


def _compare_transcripts(text_a: str, text_b: str) -> Dict:
    import html as html_lib

    words_a = [w for w in (text_a or "").split() if _norm_tokens(w)]
    words_b = [w for w in (text_b or "").split() if _norm_tokens(w)]
    keys_a = ["".join(_norm_tokens(w)) for w in words_a]
    keys_b = ["".join(_norm_tokens(w)) for w in words_b]

    blocks = _align_tokens(keys_a, keys_b)

    marks_a: Dict[int, str] = {}
    marks_b: Dict[int, str] = {}
    differences: List[Dict] = []
    changed = 0
    delta = 0

    for block in blocks:
        len_a = len(block["expected"])
        len_b = len(block["actual"])
        start_a = block["exp_start"]
        start_b = start_a + delta
        color = C["warning"] if block["tag"] == "replace" else C["error"]

        for pos in range(start_a, start_a + len_a):
            marks_a[pos] = color
        for pos in range(start_b, start_b + len_b):
            marks_b[pos] = color

        differences.append({
            "tag": block["tag"],
            "a": " ".join(words_a[start_a:start_a + len_a]),
            "b": " ".join(words_b[start_b:start_b + len_b]),
        })
        changed += max(len_a, len_b)
        delta += len_b - len_a

    def render(words: List[str], marks: Dict[int, str]) -> str:
        parts = []
        for pos, word in enumerate(words):
            safe = html_lib.escape(word)
            color = marks.get(pos)
            if color:
                parts.append(
                    f'<span style="color:{color};font-weight:600">{safe}</span>'
                )
            else:
                parts.append(safe)
        return f'<div style="color:{C["text"]}">' + " ".join(parts) + "</div>"

    return {
        "equal": not blocks,
        "blocks": len(blocks),
        "changed": changed,
        "wer": round(_edit_distance(keys_a, keys_b) / max(1, len(keys_a)), 3),
        "words_a": len(words_a),
        "words_b": len(words_b),
        "differences": differences,
        "html_a": render(words_a, marks_a),
        "html_b": render(words_b, marks_b),
    }


def _language_base(code: str) -> str:
    value = str(code or "").strip().replace("-", "_")
    if not value:
        return ""
    head = value.split("_")[0].lower()
    if len(head) == 2:
        try:
            from asr_backends.omni_asr_backend import OMNILINGUAL_LANGUAGE_MAP
        except Exception:
            OMNILINGUAL_LANGUAGE_MAP = {}
        flores_code = OMNILINGUAL_LANGUAGE_MAP.get(head)
        if flores_code:
            return flores_code.split("_")[0].lower()
    return head


def _language_matches(detected: str, expected: str) -> bool:
    base = _language_base(detected)
    return bool(base) and base == _language_base(expected)

def _asr_engine_name(engine_id: str) -> str:
    if engine_id == "whisperx":
        return "WhisperX"
    engine = asr_engines.get_engine(engine_id)
    return engine.display_name if engine is not None else (engine_id or "ASR")

class _CollapsibleSection(QWidget):
    toggled = pyqtSignal(bool)

    def __init__(self, title: str, content: QWidget, parent=None):
        super().__init__(parent)
        self._content = content
        self._button = QToolButton()
        self._button.setText(title)
        self._button.setCheckable(True)
        self._button.setChecked(False)
        self._button.setArrowType(Qt.ArrowType.RightArrow)
        self._button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._button.setStyleSheet(
            f"QToolButton{{border:none;background:transparent;color:{C['text2']};"
            f"font-size:11px;font-weight:600;padding:2px 0;}}"
            f"QToolButton:hover{{color:{C['text']};}}"
        )
        self._button.toggled.connect(self._on_toggled)
        content.setVisible(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self._button, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(content)

    def _on_toggled(self, expanded: bool) -> None:
        self._button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self._content.setVisible(expanded)
        self.toggled.emit(expanded)


def _friendly_reasons(reasons: List[str]) -> Tuple[str, str]:
    if not reasons:
        return "—", ""
    phrases: List[str] = []
    for reason in reasons:
        text = str(reason or "").strip()
        low = text.casefold()
        if low.startswith("asr transcript differs strongly"):
            phrase = "Speech differs a lot from the text"
        elif low.startswith("asr transcript differs"):
            phrase = "Speech differs from the text"
        elif low.startswith("forced alignment is weak"):
            phrase = "Words do not match the audio well"
        elif low.startswith("forced alignment has low-confidence"):
            phrase = "Some words are unclear"
        elif "extra words after" in low:
            phrase = "Extra words at the end"
        elif low.startswith("asr and forced alignment both"):
            phrase = "Speech and text partly differ"
        elif low.startswith("asr mismatch overlaps"):
            words = text.split(":", 1)[1].strip() if ":" in text else ""
            if len(words) > 40:
                words = words[:37].rstrip() + "..."
            phrase = f"Unclear words: {words}" if words else "Some words are unclear"
        elif low.startswith("substantial local asr mismatch"):
            phrase = "Part of the text differs from the speech"
        elif low.startswith("independent asr engines agree on a strong"):
            phrase = "Several recognizers disagree with the text"
        elif low.startswith("independent asr engines agree on the same local"):
            phrase = "Several recognizers heard different words"
        elif "missing from every asr" in low:
            ending = re.search(r"'([^']*)'", text)
            if ending and ending.group(1):
                phrase = f"Ending may be cut off: {ending.group(1)}"
            else:
                phrase = "Ending may be cut off"
        elif low.startswith("not analyzed"):
            phrase = "Not analyzed (cancelled)"
        elif "failed" in low:
            phrase = "Analysis failed"
        else:
            phrase = text if len(text) <= 60 else text[:57].rstrip() + "..."
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    if len(phrases) > 1 and "Speech and text partly differ" in phrases:
        phrases.remove("Speech and text partly differ")
    if not phrases:
        return "—", ""
    shown = phrases[:2]
    short = "; ".join(shown)
    if len(phrases) > len(shown):
        short += f" (+{len(phrases) - len(shown)})"
    return short, "\n".join("• " + phrase for phrase in phrases)


class VerificationReportDialog(QDialog):
    def __init__(self, main, results: List[Dict], paths: Dict[int, str],
                 cancelled: bool, controller=None):
        super().__init__(main)
        self.setWindowTitle("Audio Verification Report")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setModal(False)
        self.resize(900, 720)
        self.setStyleSheet(main.styleSheet())
        self._results = results
        self._paths = paths
        self._controller = controller
        self._checked: set = set()
        self._current = None
        self._editor_base: Optional[str] = None
        self._cancelled = cancelled

        lay = QVBoxLayout(self)
        lay.setSpacing(8)
        self._head = QLabel(self._summary_text())
        self._head.setStyleSheet(f"color:{C['text']};font-size:13px;font-weight:600;")
        self._head.setToolTip(
            "A summary of the check.\n"
            "Suspect: probably has a problem.\n"
            "Review: might have a problem, worth a listen.\n"
            "Ok: nothing suspicious was found.\n"
            "Errors: the fragment could not be checked.\n"
            "Skipped: the fragment was not checked."
        )
        lay.addWidget(self._head)
        note = QLabel("Suspicion is a multi-signal estimate, not proof of an error. "
                      "Listen to the fragment before deciding. Double-click a fragment to play it. "
                      "Right-click a fragment to remove it.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{C['text3']};font-size:10px;font-style:italic;")
        lay.addWidget(note)

        filt_row = QHBoxLayout()
        filt_label = QLabel("Show:")
        filt_label.setToolTip("Choose which fragments are listed below.")
        filt_row.addWidget(filt_label)
        self._filter = QComboBox()
        self._filter.addItem("Suspects and reviews", "flagged")
        self._filter.addItem("Suspects only", "suspect")
        self._filter.addItem("All results", "all")
        self._filter.setToolTip(
            "Suspects and reviews: fragments that are worth listening to, "
            "plus any that could not be checked.\n"
            "Suspects only: only the fragments most likely to have a problem.\n"
            "All results: every fragment, including the ones that look fine."
        )
        self._filter.currentIndexChanged.connect(self._populate)
        filt_row.addWidget(self._filter)
        filt_row.addStretch()
        lay.addLayout(filt_row)

        sel_row = QHBoxLayout()
        sel_row.setSpacing(6)
        self._btn_check_suspect = QPushButton("Check SUSPECT")
        self._btn_check_suspect.setToolTip(
            "Tick all fragments rated SUSPECT, the ones most likely to have a problem."
        )
        self._btn_check_suspect.clicked.connect(
            lambda: self._check_levels(("suspect",)))
        self._btn_check_flagged = QPushButton("Check REVIEW and SUSPECT")
        self._btn_check_flagged.setToolTip(
            "Tick all fragments rated REVIEW or SUSPECT, "
            "so everything that might have a problem is selected."
        )
        self._btn_check_flagged.clicked.connect(
            lambda: self._check_levels(("suspect", "review")))
        self._btn_uncheck = QPushButton("Uncheck all")
        self._btn_uncheck.setToolTip("Remove the tick from every fragment.")
        self._btn_uncheck.clicked.connect(self._uncheck_all)
        for button in (self._btn_check_suspect, self._btn_check_flagged, self._btn_uncheck):
            button.setFixedHeight(26)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            sel_row.addWidget(button)
        sel_row.addStretch()
        self._count_label = QLabel("")
        self._count_label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
        self._count_label.setToolTip("How many fragments are ticked.")
        sel_row.addWidget(self._count_label)
        self._regen_btn = QPushButton("Regenerate checked")
        self._regen_btn.setFixedHeight(28)
        self._regen_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._regen_btn.setStyleSheet(_btn(C["accent"]))
        self._regen_btn.setToolTip(
            "Create the ticked fragments again with the voice model, "
            "then check them again.\n"
            "This button is greyed out until at least one fragment is ticked."
        )
        self._regen_btn.clicked.connect(self._on_regenerate)
        sel_row.addWidget(self._regen_btn)
        lay.addLayout(sel_row)

        self._tree = QTreeWidget()
        self._tree.setColumnCount(4)
        self._tree.setHeaderLabels(["Fragment", "Risk", "Level", "Why"])
        header_item = self._tree.headerItem()
        header_item.setToolTip(
            0,
            "The fragment number. Tick the box to select it. "
            "Double-click a row to play it. A ↻ sign means it was already created "
            "again and re-checked."
        )
        header_item.setToolTip(
            1,
            "A score for how likely it is that the fragment does not say what the text says. "
            "A low score is fine. The higher the score, the more it is worth listening."
        )
        header_item.setToolTip(
            2,
            "The rating based on the score.\n"
            "OK: nothing suspicious was found.\n"
            "REVIEW: might have a problem, worth a listen.\n"
            "SUSPECT: probably has a problem.\n"
            "ERROR: the fragment could not be checked."
        )
        header_item.setToolTip(
            3,
            "The main reasons for the rating. Hover over a row to see all of them."
        )
        self._tree.setRootIsDecorated(False)
        self._tree.setAlternatingRowColors(True)
        header = self._tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self._tree.currentItemChanged.connect(self._on_select)
        self._tree.itemChanged.connect(self._on_item_changed)
        self._tree.itemDoubleClicked.connect(self._on_double_click)
        self._tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._tree.customContextMenuRequested.connect(self._show_context_menu)
        lay.addWidget(self._tree, 1)

        self._original_caption = QLabel("Original text")
        self._original_caption.setWordWrap(True)
        self._original_caption.setStyleSheet(
            f"color:{C['text2']};font-size:11px;font-weight:600;")
        self._original_caption.setToolTip(
            "The text the selected fragment is supposed to say."
        )
        lay.addWidget(self._original_caption)
        self._original = QPlainTextEdit()
        self._original.setReadOnly(True)
        self._original.setMinimumHeight(48)
        self._original.setMaximumHeight(90)
        self._original.setToolTip(
            "The text the selected fragment is supposed to say.\n"
            "If the text can be edited, you can fix a mistake here. "
            "The change is saved after the fragment has been created again successfully."
        )
        self._original.textChanged.connect(self._on_text_edited)
        lay.addWidget(self._original)

        self._details = QPlainTextEdit()
        self._details.setReadOnly(True)
        self._details.setMinimumHeight(170)
        self._details.setMaximumHeight(260)
        self._details.setStyleSheet("font-family:'Consolas',monospace;font-size:11px;")
        self._details.setToolTip(
            "Detailed numbers and findings behind the rating. "
            "You do not need these for normal use."
        )
        self._details_section = _CollapsibleSection("Technical details", self._details)
        self._details_section._button.setToolTip(
            "Show or hide the detailed numbers behind the rating. "
            "You do not need these for normal use."
        )
        self._details_section.toggled.connect(self._on_details_toggled)
        lay.addWidget(self._details_section)

        self._player = _MiniPlayer()
        lay.addWidget(self._player)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close_button is not None:
            close_button.setToolTip("Close this report.")
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        lay.addWidget(buttons)
        self._populate()

    def _populate(self):
        mode = self._filter.currentData()
        colors = {"suspect": C["error"], "review": C["warning"],
                  "ok": C["success"], "error": C["text3"], "skipped": C["text3"]}
        self._tree.blockSignals(True)
        try:
            self._tree.clear()
            for r in self._results:
                if mode == "flagged" and r["level"] not in ("suspect", "review", "error"):
                    continue
                if mode == "suspect" and r["level"] != "suspect":
                    continue
                why, why_full = _friendly_reasons(r["reasons"])
                label = f"#{r['index'] + 1}"
                if r.get("rechecked"):
                    label += "  ↻"
                item = QTreeWidgetItem([label, str(r["risk"]), r["level"].upper(), why])
                item.setData(0, Qt.ItemDataRole.UserRole, r["index"])
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    0,
                    Qt.CheckState.Checked if r["index"] in self._checked
                    else Qt.CheckState.Unchecked,
                )
                item.setForeground(2, QColor(colors.get(r["level"], C["text"])))
                if why_full:
                    item.setToolTip(3, why_full)
                if r.get("rechecked"):
                    item.setToolTip(0, "Regenerated and verified again")
                self._tree.addTopLevelItem(item)
        finally:
            self._tree.blockSignals(False)
        if self._tree.topLevelItemCount():
            self._tree.setCurrentItem(self._tree.topLevelItem(0))
        else:
            self._current = None
            self._editor_base = None
            self._original.setReadOnly(True)
            self._original.clear()
            self._details.clear()
        self._update_selection_ui()

    def _on_select(self, current, _previous):
        if current is None:
            return
        idx = current.data(0, Qt.ItemDataRole.UserRole)
        r = next((x for x in self._results if x["index"] == idx), None)
        if r is None:
            return
        self._current = idx
        self._load_editor_text(r)
        self._details.setPlainText(self._format_details(r))
        self._refresh_asr_panel(r)
        path = self._paths.get(idx)
        if path:
            self._player.load(path)

    def _load_editor_text(self, r: Dict) -> None:
        idx = r["index"]
        fragment = (
            self._controller.fragment_for(idx)
            if self._controller is not None else None
        )
        caption = "Original text"
        if fragment is None:
            self._editor_base = None
            text = r.get("expected_text") or "(empty)"
        else:
            self._editor_base = str(fragment.get("text") or "")
            edited = self._controller.pending_text_edit(idx, self._editor_base)
            text = self._editor_base if edited is None else edited
            caption = "Fragment text (editable, saved after successful regeneration)"
            for key in ("prefix", "suffix"):
                value = str(fragment.get(key) or "").strip()
                if value:
                    caption += f'  •  {key}: "{value}"'
        self._original_caption.setText(caption)
        self._original.blockSignals(True)
        self._original.setPlainText(text)
        self._original.blockSignals(False)
        self._original.setReadOnly(fragment is None)

    def _on_text_edited(self) -> None:
        if (
            self._controller is None
            or self._current is None
            or self._editor_base is None
        ):
            return
        self._controller.set_text_edit(
            self._current, self._editor_base, self._original.toPlainText()
        )

    def reload_text(self, indices: List[int]) -> None:
        if self._current not in indices:
            return
        r = next((x for x in self._results if x["index"] == self._current), None)
        if r is not None:
            self._load_editor_text(r)

    def _on_double_click(self, item, _column):
        idx = item.data(0, Qt.ItemDataRole.UserRole)
        path = self._paths.get(idx)
        if path:
            self._player.play_file(path)

    def _on_item_changed(self, item, column):
        if column != 0:
            return
        idx = item.data(0, Qt.ItemDataRole.UserRole)
        if idx is None:
            return
        if item.checkState(0) == Qt.CheckState.Checked:
            self._checked.add(idx)
        else:
            self._checked.discard(idx)
        self._update_selection_ui()

    def _check_levels(self, levels: tuple) -> None:
        for r in self._results:
            if r["level"] in levels:
                self._checked.add(r["index"])
        self._sync_checks()

    def _uncheck_all(self) -> None:
        self._checked.clear()
        self._sync_checks()

    def _sync_checks(self) -> None:
        self._tree.blockSignals(True)
        try:
            for i in range(self._tree.topLevelItemCount()):
                item = self._tree.topLevelItem(i)
                idx = item.data(0, Qt.ItemDataRole.UserRole)
                item.setCheckState(
                    0,
                    Qt.CheckState.Checked if idx in self._checked
                    else Qt.CheckState.Unchecked,
                )
        finally:
            self._tree.blockSignals(False)
        self._update_selection_ui()

    def _update_selection_ui(self) -> None:
        count = len(self._checked)
        self._count_label.setText(f"{count} checked")
        self._regen_btn.setText(f"Regenerate checked ({count})" if count else "Regenerate checked")
        self._regen_btn.setEnabled(self._controller is not None and count > 0)

    def _on_regenerate(self) -> None:
        if self._controller is None or not self._checked:
            return
        self._controller.regenerate(sorted(self._checked))

    def _summary_text(self) -> str:
        counts = {"suspect": 0, "review": 0, "ok": 0, "error": 0, "skipped": 0}
        for r in self._results:
            counts[r["level"]] = counts.get(r["level"], 0) + 1
        summary = (f"Analyzed {len(self._results)} fragment(s): "
                   f"{counts['suspect']} suspect, {counts['review']} review, "
                   f"{counts['ok']} ok, {counts['error']} errors")
        if counts["skipped"]:
            summary += f", {counts['skipped']} skipped"
        summary += "."
        if self._cancelled:
            summary += " Cancelled before completion."
        return summary

    def _show_context_menu(self, pos) -> None:
        item = self._tree.itemAt(pos)
        if item is None:
            return
        idx = item.data(0, Qt.ItemDataRole.UserRole)
        if idx is None:
            return
        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{ background:{C['panel']}; border:1px solid {C['border2']}; color:{C['text']}; padding:4px 0; }}
            QMenu::item {{ padding:5px 20px; }}
            QMenu::item:selected {{ background:{C['accent2']}; }}
        """)
        act_del = menu.addAction("🗑  Remove fragment")
        act_del.setEnabled(
            self._controller is not None and self._controller.can_remove_fragments()
        )
        act_del.triggered.connect(lambda: self._on_remove(idx))
        menu.exec(self._tree.viewport().mapToGlobal(pos))

    def _on_remove(self, idx: int) -> None:
        controller = self._controller
        if controller is None or not controller.can_remove_fragments():
            return
        shown_checked = []
        row = 0
        for i in range(self._tree.topLevelItemCount()):
            row_item = self._tree.topLevelItem(i)
            row_idx = row_item.data(0, Qt.ItemDataRole.UserRole)
            if row_idx == idx:
                row = i
            if row_idx is not None and row_item.checkState(0) == Qt.CheckState.Checked:
                shown_checked.append(row_idx)
        checked_count = len(shown_checked)
        is_checked = idx in shown_checked

        fragment = controller.fragment_for(idx)
        result_row = next((x for x in self._results if x["index"] == idx), None)
        text = str(
            (fragment or {}).get("text")
            or (result_row or {}).get("expected_text")
            or ""
        )

        dlg = QDialog(self)
        dlg.setWindowTitle("Remove fragment")
        dlg.setStyleSheet(self.styleSheet())
        dlg.resize(420, 160)
        dlg_lay = QVBoxLayout(dlg)
        dlg_lay.setSpacing(10)

        msg_lbl = QLabel(
            f"Remove fragment #{idx + 1}?\n\"{text[:70]}\"\n\n"
            "It is also removed from the main fragment list."
        )
        msg_lbl.setWordWrap(True)
        msg_lbl.setStyleSheet(f"color:{C['text']};font-size:12px;")
        dlg_lay.addWidget(msg_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_this = QPushButton("Remove this one")
        btn_all = QPushButton(f"Remove all checked  ({checked_count})")
        btn_all.setEnabled(checked_count > 0 and is_checked)
        btn_all.setToolTip("Removes all listed fragments that have a checked checkbox")
        btn_cancel = QPushButton("Cancel")
        btn_this.setStyleSheet(_btn(C["error"]))
        btn_all.setStyleSheet(_btn(C["error"]))
        btn_row.addWidget(btn_this)
        btn_row.addWidget(btn_all)
        btn_row.addStretch()
        btn_row.addWidget(btn_cancel)
        dlg_lay.addLayout(btn_row)

        choice = {"action": None}
        btn_this.clicked.connect(lambda: (choice.update({"action": "one"}), dlg.accept()))
        btn_all.clicked.connect(lambda: (choice.update({"action": "all"}), dlg.accept()))
        btn_cancel.clicked.connect(dlg.reject)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        to_remove = shown_checked if choice["action"] == "all" else [idx]
        self._player.stop()
        mapping = controller.remove_fragments(to_remove)
        if mapping is None:
            return
        self._apply_removal(mapping, row)

    def _apply_removal(self, mapping: Dict[int, int], row: int) -> None:
        self._current = None
        self._editor_base = None
        self._results = [
            dict(r, index=mapping[r["index"]])
            for r in self._results if r["index"] in mapping
        ]
        if self._controller is not None:
            self._paths = self._controller.remap_paths(self._paths, mapping)
        else:
            self._paths = {mapping[k]: v for k, v in self._paths.items() if k in mapping}
        self._checked = {mapping[i] for i in self._checked if i in mapping}
        self._head.setText(self._summary_text())
        self._populate()
        count = self._tree.topLevelItemCount()
        if count:
            self._tree.setCurrentItem(self._tree.topLevelItem(min(row, count - 1)))

    def _on_details_toggled(self, expanded: bool) -> None:
        if expanded:
            QTimer.singleShot(0, self._ensure_tree_room)

    def _ensure_tree_room(self) -> None:
        missing = 150 - self._tree.height()
        if missing > 0:
            self.resize(self.width(), self.height() + missing)

    def _format_details(self, r: Dict) -> str:
        lines = [f"Fragment #{r['index'] + 1}    level={r['level'].upper()}    risk={r['risk']}",
                 f"Language: {r.get('language', '?')}", ""]
        if r["level"] == "skipped":
            lines.extend(r.get("reasons") or [])
            return "\n".join(lines)

        asr = r.get("asr") or {}
        primary_id = str(r.get("primary_asr_engine") or "")
        primary_name = _asr_engine_name(primary_id) if primary_id else "Not selected"
        lines.append(f"PRIMARY ASR ({primary_name}):")
        if asr.get("ok"):
            lines.append(asr.get("text") or "(empty)")
            if asr.get("model"):
                lines.append(f"Model: {asr['model']}")
            metrics = r.get("metrics") or {}
            lines.append(
                f"soft WER={metrics.get('soft_wer')}  WER={metrics.get('wer')}  CER={metrics.get('cer')}  "
                f"words expected/asr={metrics.get('expected_words')}/{metrics.get('asr_words')}  "
                f"proper-noun share of mismatches={metrics.get('proper_noun_ratio')}"
            )
            if asr.get("language"):
                lines.append(f"ASR language: {asr['language']}")
        else:
            if asr.get("status") == "disabled":
                lines.append("disabled")
            else:
                lines.append("unavailable: " + str(asr.get("error") or "no result"))

        asr_results = r.get("asr_results") or {}
        if not asr_results:
            asr_results = r.get("extra_asr") or {}
        for engine_id, engine_result in asr_results.items():
            if engine_id == primary_id:
                continue
            lines.extend(self._format_extra_asr(r, engine_id, engine_result))

        alignment = r.get("alignment") or {}
        engine_name = str(
            alignment.get("engine_name") or alignment.get("engine_id") or "Forced Alignment"
        )
        lines.append(f"{engine_name.upper()} (expected text vs audio):")
        if alignment.get("ok"):
            lines.append(f"mean={alignment.get('mean')}  median={alignment.get('median')}  "
                         f"min={alignment.get('min_score')}  words={alignment.get('word_count')}  "
                         f"scored={alignment.get('scored_count')}")
            lines.append(f"leading gap={alignment.get('leading_gap')}s  "
                         f"trailing gap={alignment.get('trailing_gap')}s  "
                         f"duration={alignment.get('duration')}s")
            weak = alignment.get("weak_words") or []
            if weak:
                lines.append(f"Weak words (score < {WEAK_WORD_SCORE}):")
                for word in weak[:30]:
                    lines.append(f"  {word['word']}  score={word['score']}  "
                                 f"[{word.get('start')}–{word.get('end')}s]")
            unaligned = alignment.get("unaligned") or []
            if unaligned:
                lines.append("Unaligned words: " + ", ".join(unaligned[:30]))
        else:
            if alignment.get("status") == "disabled":
                lines.append("disabled")
            else:
                lines.append("unavailable: " + str(alignment.get("error") or "no result"))
        lines.append("")

        ner_info = r.get("ner") or {}
        ner_status = str(ner_info.get("status") or "disabled")
        if ner_status != "disabled":
            lines.append("")
            lines.append("NAMED ENTITIES (NER):")
            lines.append(f"provider={ner_info.get('provider') or '?'}  "
                         f"model={ner_info.get('model') or '?'}  "
                         f"device={ner_info.get('device') or '?'}  status={ner_status}")
            if ner_status == "ok":
                entities = r.get("entities") or []
                if entities:
                    for entity in entities[:50]:
                        lines.append(f"  {entity.get('text', '')}  [{entity.get('label', '?')}]  "
                                     f"confidence={entity.get('confidence')}")
                else:
                    lines.append("  (no entities detected)")
                for variation in ner_info.get("confirmed_variations") or []:
                    lines.append(f"  ignored entity variation: '{variation.get('expected')}' -> "
                                 f"'{variation.get('actual')}' (alignment score {variation.get('score')})")
            else:
                lines.append("  unavailable: " + str(ner_info.get("error") or "no result")
                             + " (capitalization fallback used)")
        if r.get("reasons"):
            lines.append("")
            lines.append("WARNING REASONS:")
            lines.extend("  • " + reason for reason in r["reasons"])
        if r.get("notes"):
            lines.append("")
            lines.append("NOTES / UNCERTAINTY:")
            lines.extend("  • " + note for note in r["notes"])
        return "\n".join(lines)

    def _format_extra_asr(self, r: Dict, engine_id: str, res: Dict) -> List[str]:
        name = _asr_engine_name(engine_id)
        lines = [f"{name.upper()} (independent, model: {res.get('model') or '?'}):"]
        if not res.get("ok"):
            lines.append("unavailable: " + str(res.get("error") or "no result"))
            lines.append("")
            return lines

        text_b = str(res.get("text", ""))
        lines.append(text_b or "(empty)")
        primary = r.get("asr") or {}
        primary_id = str(r.get("primary_asr_engine") or "")
        primary_name = _asr_engine_name(primary_id) if primary_id else "the primary ASR engine"
        if primary.get("ok"):
            comparison = _compare_transcripts(str(primary.get("text", "")), text_b)
            if comparison["equal"]:
                lines.append(f"Comparison with {primary_name}: identical words.")
            else:
                lines.append(
                    f"Comparison with {primary_name}: {comparison['blocks']} difference(s), "
                    f"word difference rate {comparison['wer']:.3f}"
                )
                for difference in comparison["differences"][:30]:
                    lines.append(
                        f'  [{difference["tag"]}] {primary_name}: "{difference["a"] or "-"}"  |  '
                        f'{name}: "{difference["b"] or "-"}"'
                    )
        else:
            lines.append(f"Comparison unavailable: {primary_name} transcript is missing.")
        lines.append("")
        return lines

    def _refresh_asr_panel(self, r: Dict) -> None:
        from PyQt6.QtWidgets import QTextEdit
        panel = getattr(self, "_asr_panel", None)
        if panel is None:
            panel = QWidget()
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(0, 0, 0, 0)
            panel_layout.setSpacing(6)
            main_layout = self.layout()
            main_layout.insertWidget(main_layout.indexOf(self._player), panel)
            self._asr_panel = panel
        panel_layout = panel.layout()
        while panel_layout.count():
            child = panel_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        asr_results = r.get("asr_results") or {}
        if not asr_results:
            asr_results = r.get("extra_asr") or {}
        primary_id = str(r.get("primary_asr_engine") or "")
        primary = r.get("asr") or {}
        primary_text = str(primary.get("text", "")) if primary.get("ok") else ""
        primary_name = _asr_engine_name(primary_id) if primary_id else "PRIMARY ASR"
        primary_model = str(primary.get("model") or "")
        secondary = [
            (engine_id, result)
            for engine_id, result in asr_results.items()
            if engine_id != primary_id
        ]
        has_any_asr = bool(primary.get("ok")) or bool(secondary)
        panel.setVisible(has_any_asr)
        if not has_any_asr:
            return
        if primary.get("ok"):
            primary_block = QWidget()
            primary_block_layout = QVBoxLayout(primary_block)
            primary_block_layout.setContentsMargins(0, 0, 0, 0)
            primary_block_layout.setSpacing(3)
            head = QLabel(
                f"{primary_name.upper()} — transcript"
                + (f" (model: {primary_model})" if primary_model else "")
            )
            head.setStyleSheet(f"color:{C['text']};font-size:11px;font-weight:600;")
            head.setToolTip(
                "What the main listening program heard in this fragment. "
                "It is compared with the expected text to calculate the score."
            )
            primary_block_layout.addWidget(head)
            edit = QTextEdit()
            edit.setReadOnly(True)
            edit.setMaximumHeight(90)
            edit.setPlainText(primary_text or "(empty)")
            edit.setStyleSheet(f"color:{C['text']};")
            edit.setToolTip(
                "What the main listening program heard in this fragment. "
                "If it differs from the expected text, the fragment may contain a mistake."
            )
            primary_block_layout.addWidget(edit)
            panel_layout.addWidget(primary_block)
        elif primary_id:
            unavailable_block = QWidget()
            unavailable_layout = QVBoxLayout(unavailable_block)
            unavailable_layout.setContentsMargins(0, 0, 0, 0)
            unavailable_layout.setSpacing(3)
            label = QLabel(
                f"{primary_name.upper()}: unavailable — {primary.get('error') or 'no result'}"
            )
            label.setWordWrap(True)
            label.setStyleSheet(f"color:{C['warning']};font-size:11px;")
            label.setToolTip(
                "The main listening program could not write down this fragment, "
                "so the comparison with the text is not available."
            )
            unavailable_layout.addWidget(label)
            panel_layout.addWidget(unavailable_block)
        for engine_id, result in secondary:
            name = _asr_engine_name(engine_id)
            block = QWidget()
            block_layout = QVBoxLayout(block)
            block_layout.setContentsMargins(0, 0, 0, 0)
            block_layout.setSpacing(3)
            if not result.get("ok"):
                label = QLabel(f"{name}: unavailable — {result.get('error') or 'no result'}")
                label.setWordWrap(True)
                label.setStyleSheet(f"color:{C['warning']};font-size:11px;")
                label.setToolTip(
                    "This listening program could not write down this fragment."
                )
                block_layout.addWidget(label)
            elif not primary.get("ok"):
                label = QLabel(f"{name}: transcript available; primary ASR transcript is unavailable.")
                label.setWordWrap(True)
                label.setStyleSheet(f"color:{C['text2']};font-size:11px;")
                label.setToolTip(
                    "Only this listening program produced a transcript. "
                    "The main one failed, so there is nothing to compare it with."
                )
                block_layout.addWidget(label)
                edit = QTextEdit()
                edit.setReadOnly(True)
                edit.setMaximumHeight(90)
                edit.setPlainText(str(result.get("text", "")) or "(empty)")
                edit.setStyleSheet(f"color:{C['text']};")
                edit.setToolTip("What this listening program heard in the fragment.")
                block_layout.addWidget(edit)
            else:
                text_b = str(result.get("text", ""))
                comparison = _compare_transcripts(primary_text, text_b)
                state = ("identical words" if comparison["equal"]
                         else f"{comparison['blocks']} difference(s)")
                head = QLabel(
                    f"{primary_name} vs {name} ({result.get('model') or '?'}) — {state}, "
                    f"word difference rate {comparison['wer']:.2f}"
                )
                head.setStyleSheet(f"color:{C['text']};font-size:11px;font-weight:600;")
                head.setToolTip(
                    "A comparison of what two listening programs heard.\n"
                    "The word difference rate is 0.00 when they heard exactly the same words. "
                    "The higher it is, the more their transcripts differ."
                )
                block_layout.addWidget(head)
                columns = QHBoxLayout()
                columns.setSpacing(8)
                for title, html_text in ((primary_name.upper(), comparison["html_a"]),
                                         (name.upper(), comparison["html_b"])):
                    column = QVBoxLayout()
                    column.setSpacing(2)
                    caption = QLabel(title)
                    caption.setStyleSheet(f"color:{C['text2']};font-size:10px;")
                    caption.setToolTip(f"What {title.title()} heard in this fragment.")
                    edit = QTextEdit()
                    edit.setReadOnly(True)
                    edit.setMaximumHeight(90)
                    edit.setHtml(html_text)
                    edit.setToolTip(
                        f"What {title.title()} heard. "
                        "Words that differ from the other program are highlighted."
                    )
                    column.addWidget(caption)
                    column.addWidget(edit)
                    columns.addLayout(column)
                block_layout.addLayout(columns)
            panel_layout.addWidget(block)

    def closeEvent(self, e):
        self._player.shutdown()
        super().closeEvent(e)

    def shutdown(self):
        self._player.shutdown()
        self.close()

class VerificationController:
    def __init__(self, tab):
        self.tab = tab
        self.worker: Optional[VerificationWorker] = None
        self.active = False
        self._dialog: Optional[VerificationReportDialog] = None
        self._pending: Optional[Dict] = None
        self._dl_worker = None
        self._items: List[Dict] = []
        self._language = ""
        self._session = 0
        self._extra_worker = None
        self._extra_requests: List[Dict] = []
        self._extra_queue: List[Dict] = []
        self._selected_asr_engines: List[str] = []
        self._primary_asr_engine: Optional[str] = None
        self._core_results: Dict[int, Dict] = {}
        self._report_presented = False
        self._results: List[Dict] = []
        self._paths: Dict[int, str] = {}
        self._cancelled = False
        self._ner_worker = None
        self._ner_info: Optional[Dict] = None
        self._ner_results: Dict = {}
        self._ner_cancel_requested = False
        self._retired_workers: List = []
        self._run_config: Optional[Dict] = None
        self._rerun_mode = False
        self._regen_busy = False
        self._regen_indices: List[int] = []
        self._text_edits: Dict[int, Tuple[str, str]] = {}
        self._regen_edits: Dict[int, Tuple[str, str]] = {}
        self._report_results: List[Dict] = []
        self._report_paths: Dict[int, str] = {}

    @property
    def main(self):
        return self.tab.main

    def _context(self) -> Optional[Dict]:
        tab = self.tab
        if tab.ctx_index == 0:
            return {
                "fragments": tab._fragments,
                "get_checked": tab._get_checked_fragments,
                "player": self.main.srt_player,
                "convert_numbers": True,
            }
        if tab.ctx_index == 1:
            return {
                "fragments": tab._ebook_fragments,
                "get_checked": tab._get_checked_ebook_fragments,
                "player": self.main.ebook_player,
                "convert_numbers": True,
            }
        return None

    def _set_busy(self, busy: bool) -> None:
        self.active = busy
        try:
            ctx = self._context()
        except Exception:
            return
        if ctx is None:
            return
        btn = getattr(ctx["player"], "_verify_btn", None)
        if btn is not None:
            btn.setText("Cancel verification" if busy else "Audio Verification")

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
            raw = " ".join(str(frag.get(k) or "").strip()
                           for k in ("prefix", "text", "suffix")).strip()
            if not raw:
                continue
            items.append({"index": frag.get("index"), "path": path,
                          "prefix": frag.get("prefix"), "text": frag.get("text"),
                          "suffix": frag.get("suffix"), "raw_text": raw})
        return items

    def _confirm_unload_then(self, proceed) -> None:
        if not getattr(self.main, "_model_is_loaded", False):
            proceed()
            return
        reply = QMessageBox.question(
            self.main,
            "Audio Verification",
            "Unload the TTS model to free VRAM/RAM before the verification starts?\n\n"
            "Yes: unload it (reload it before generating again)\n"
            "No: keep it loaded\n"
            "Cancel: do not start the verification",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            self._pending = None
            self.main._set_status("Audio Verification: cancelled.", C["warning"])
            return
        if reply == QMessageBox.StandardButton.Yes:
            self._regen_busy = True
            self.main._set_status("Unloading the TTS model…")

            def done(error: Optional[str]) -> None:
                self._regen_busy = False
                if error:
                    self.main._set_status(
                        f"The TTS model could not be unloaded: {error}", C["warning"])
                proceed()

            self.main._unload_model_async(done)
            return
        proceed()

    def start(self) -> None:
        ctx = self._context()
        if ctx is None:
            return
        if self.active:
            self.cancel()
            return
        if self._regen_busy:
            self.main._set_status(
                "Wait for the running regeneration or model unloading to finish.", C["warning"])
            return
        if getattr(self.tab, "_is_running", False):
            self.main._set_status(
                "Wait for the running synthesis to finish before verification.", C["warning"])
            return
        checked = self._collect_items(ctx, "checked")
        all_items = self._collect_items(ctx, "all")
        if not all_items:
            QMessageBox.information(
                self.main,
                "Audio Verification",
                "No fragment has finished audio and text.",
            )
            return
        whisper_backend = (
            getattr(self.main, "_whisper_backend", None)
            or WhisperBackend(WHISPER_DIR)
        )
        dialog = ModularVerificationOptionsDialog(
            self.main, len(checked), len(all_items), whisper_backend
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        scope = dialog.scope()
        language = dialog.language()
        size = dialog.size()
        enable_asr = dialog.whisperx_asr_enabled()
        enable_align = dialog.whisperx_align_enabled()
        extra_selected = dialog.extra_engines()
        primary_asr = dialog.primary_asr_engine()
        selected_asr_engines = (["whisperx"] if enable_asr else []) + [
            request["engine"] for request in extra_selected
        ]
        ner_request = self._requested_ner_settings(dialog)
        _LAST_CHOICE.update({
            "scope": scope,
            "language": language,
            "size": size,
            "whisperx_asr": enable_asr,
            "primary_asr": primary_asr or "whisperx",
            "whisperx_align": enable_align,
            "extra": dialog.extra_state(),
        })
        items = all_items if scope == "all" else checked
        if not items:
            QMessageBox.information(
                self.main,
                "Audio Verification",
                "Check at least one fragment that has finished audio and text.",
            )
            return
        if language is None:
            language = audio_cleanup.detect_language(
                " ".join(item["raw_text"] for item in items)
            )
        if not language:
            QMessageBox.warning(
                self.main,
                "Audio Verification",
                "Could not detect the language. Choose it manually.",
            )
            return
        for item in items:
            item["language"] = language
            item["expected_text"] = audio_cleanup.build_text(
                item, ctx["convert_numbers"], language
            )
        items = [item for item in items if item["expected_text"]]
        if not items:
            QMessageBox.information(
                self.main,
                "Audio Verification",
                "No non-empty text to analyze.",
            )
            return
        self._items = items
        self._language = language
        self._extra_requests = list(extra_selected)
        self._extra_queue = []
        self._selected_asr_engines = list(selected_asr_engines)
        self._primary_asr_engine = primary_asr
        self._whisper_size = size if enable_asr else ""
        self._core_results = {}
        self._results = []
        self._report_presented = False
        self._pending = {
            "wb": whisper_backend,
            "size": size,
            "enable_asr": enable_asr,
            "enable_align": enable_align,
            "convert_numbers": ctx["convert_numbers"],
            "ner": ner_request,
            "ner_done": False,
        }
        self._run_config = dict(self._pending)
        self._rerun_mode = False
        self._session += 1
        self._reset_ner_state()
        _register_shutdown()
        self._confirm_unload_then(self._ensure_dependencies)

    def _ensure_dependencies(self) -> None:
        pending = self._pending
        if not pending:
            return

        if pending["enable_asr"] and not pending["wb"].is_downloaded(pending["size"]):
            self._prompt_whisper_download()
            return

        self._launch()

    def _prompt_whisper_download(self) -> None:
        pending = self._pending
        if not pending:
            return
        size = pending["size"]
        reply = QMessageBox.question(
            self.main,
            f"Download Whisper {size}",
            f"Whisper {size} ({WHISPER_SIZE_MB.get(size, '')}) is required for ASR "
            f"transcription and is not downloaded.\nDownload now to {WHISPER_DIR / size}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            self._pending = None
            return

        self._set_busy(True)
        self.main._progress.setVisible(True)
        self.main._progress.setRange(0, 100)
        worker = WhisperDownloadWorker(pending["wb"], size)
        session = self._session
        worker.status.connect(lambda message: self.main._set_status(message))
        worker.finished.connect(lambda session=session: self._on_whisper_ready(session))
        worker.error.connect(
            lambda error, session=session: self._on_error(
                "Whisper download error", error, session
            )
        )
        self._dl_worker = worker
        worker.start()

    def _on_whisper_ready(self, session: int) -> None:
        if session != self._session:
            return
        self._dl_worker = None
        self._ensure_dependencies()

    @staticmethod
    def _requested_ner_settings(dialog):
        getter = getattr(dialog, "ner_settings", None)
        if not callable(getter):
            return None
        try:
            settings = getter()
        except Exception:
            logger.error("NER settings could not be read from the dialog:\n%s", traceback.format_exc())
            return None
        if settings is None or not getattr(settings, "enabled", False):
            return None
        return settings

    def _reset_ner_state(self) -> None:
        self._ner_info = None
        self._ner_results = {}
        self._ner_cancel_requested = False

    def _entity_info_for(self, item) -> Optional[Dict]:
        info = self._ner_info
        if info is None:
            return None
        key = item.get("index") if isinstance(item, dict) else item
        stored = self._ner_results.get(key)
        if stored is not None:
            return dict(stored)
        return {
            "status": "unavailable" if info.get("status") == "unavailable" else "failed",
            "provider": info.get("provider", ""),
            "model": info.get("model", ""),
            "device": info.get("device", ""),
            "error": str(info.get("error") or "NER returned no result for this fragment."),
            "entities": [],
        }

    def _ner_unavailable_reason(self, settings) -> str:
        if getattr(ner, "NerWorker", None) is None:
            return "The NER worker could not be created because PyQt6 is not available to the NER module."
        try:
            provider = ner.get_provider(settings.provider)
            if provider is None:
                return f"Unknown NER provider: {settings.provider}"
            model = settings.model or provider.default_model()
            ready, reason = provider.is_ready(model)
        except Exception as exc:
            return f"NER availability check failed: {exc}"
        return "" if ready else (reason or "NER is not ready.")

    def _launch(self) -> None:
        pending = self._pending
        if not pending:
            return
        if not self._rerun_mode:
            self._text_edits = {}
        if pending.get("ner_done"):
            self._launch_core()
            return
        self._reset_ner_state()
        request = pending.get("ner")
        if request is None or not getattr(request, "enabled", False):
            self._launch_core()
            return
        self._start_ner(request)

    def _start_ner(self, request) -> None:
        pending = self._pending
        if not pending:
            return
        settings = request.normalized()
        reason = self._ner_unavailable_reason(settings)
        if reason:
            self._ner_info = {
                "status": "unavailable",
                "provider": settings.provider,
                "model": settings.model,
                "device": "",
                "error": reason,
                "requested": len(self._items),
                "ok_count": 0,
                "failed_count": 0,
            }
            pending["ner_done"] = True
            self.main._set_status(
                "Named entity recognition unavailable; continuing without it. " + reason,
                C["warning"],
            )
            self._launch_core()
            return

        session = self._session
        items = [
            {
                "key": item["index"],
                "text": str(item.get("raw_text") or ""),
                "language": self._language,
            }
            for item in self._items
        ]
        worker = ner.NerWorker(items, settings)
        worker.status.connect(
            lambda message, session=session: self._on_ner_status(message, session)
        )
        worker.progress.connect(
            lambda done, total, session=session: self._on_ner_progress(done, total, session)
        )
        worker.finished.connect(
            lambda result, session=session: self._on_ner_finished(result, session)
        )
        worker.error.connect(
            lambda error, session=session: self._on_ner_error(error, session)
        )
        self._ner_worker = worker
        self._ner_cancel_requested = False
        self._set_busy(True)
        self.main._progress.setVisible(True)
        self.main._progress.setRange(0, 0)
        self.main._set_status(
            f"Named entity recognition: analyzing {len(items)} fragment(s)\u2026"
        )
        worker.start()

    def _on_ner_status(self, message: str, session: int) -> None:
        if session != self._session or self._ner_worker is None:
            return
        self.main._set_status("Named entity recognition: " + message)

    def _on_ner_progress(self, done: int, total: int, session: int) -> None:
        if session != self._session or self._ner_worker is None:
            return
        self.main._set_status(f"Named entity recognition: {done}/{total} fragment(s)\u2026")

    def _on_ner_finished(self, result: Dict, session: int) -> None:
        if session != self._session:
            return
        cancelled = self._ner_cancel_requested or bool(result.get("cancelled"))
        self._retire_ner_worker()
        if cancelled:
            self._finish_ner_cancelled()
            return
        self._store_ner_result(result)
        info = self._ner_info or {}
        failed = int(info.get("failed_count", 0))
        if info.get("status") == "ok" and not failed:
            self.main._set_status(
                f"Named entity recognition finished: {info.get('ok_count', 0)} fragment(s) analyzed."
            )
        else:
            self.main._set_status(
                f"Named entity recognition finished with problems ({failed} fragment(s) "
                "without entities); continuing without them.",
                C["warning"],
            )
        self._continue_after_ner()

    def _on_ner_error(self, tb: str, session: int) -> None:
        if session != self._session:
            return
        cancelled = self._ner_cancel_requested
        self._retire_ner_worker()
        if cancelled:
            self._finish_ner_cancelled()
            return
        logger.error("NER worker failed:\n%s", tb)
        lines = [line for line in tb.strip().splitlines() if line.strip()]
        message = lines[-1] if lines else "Unknown NER error."
        self._store_ner_result({"ok": False, "error": message, "results": []})
        self.main._set_status(
            "Named entity recognition failed; continuing without it. " + message,
            C["warning"],
        )
        self._continue_after_ner()

    def _store_ner_result(self, result: Dict) -> None:
        provider = str(result.get("provider") or "")
        model = str(result.get("model") or "")
        device = str(result.get("device") or "")
        global_error = str(result.get("error") or "")
        by_key: Dict = {}
        for entry in result.get("results") or []:
            if isinstance(entry, dict):
                by_key[entry.get("key")] = entry

        per_item: Dict = {}
        ok_count = 0
        failed_count = 0
        for item in self._items:
            key = item["index"]
            entry = by_key.get(key)
            base = {"provider": provider, "model": model, "device": device}
            if entry is not None and entry.get("ok"):
                per_item[key] = dict(
                    base, status="ok", entities=list(entry.get("entities") or [])
                )
                ok_count += 1
            else:
                error = (
                    str(entry.get("error") or "") if entry is not None else ""
                ) or global_error or "NER returned no result for this fragment."
                per_item[key] = dict(base, status="failed", error=error, entities=[])
                failed_count += 1

        if result.get("ok"):
            status = "ok"
        elif ok_count:
            status = "partial"
        else:
            status = "failed"

        self._ner_results = per_item
        self._ner_info = {
            "status": status,
            "provider": provider,
            "model": model,
            "device": device,
            "error": global_error,
            "requested": len(self._items),
            "ok_count": ok_count,
            "failed_count": failed_count,
        }

    def _continue_after_ner(self) -> None:
        pending = self._pending
        if not pending:
            self.main._progress.setVisible(False)
            self._set_busy(False)
            return
        pending["ner_done"] = True
        self._launch_core()

    def _finish_ner_cancelled(self) -> None:
        self._pending = None
        self._reset_ner_state()
        self.main._progress.setVisible(False)
        self._set_busy(False)
        self.main._set_status("Audio Verification: cancelled.", C["warning"])

    def _retire_ner_worker(self) -> None:
        alive = []
        for old in self._retired_workers:
            try:
                if old.isRunning():
                    alive.append(old)
            except RuntimeError:
                pass
        self._retired_workers = alive
        worker = self._ner_worker
        self._ner_worker = None
        if worker is None:
            return
        try:
            if worker.isRunning() and not worker.wait(3000):
                self._retired_workers.append(worker)
        except RuntimeError:
            pass

    def _launch_core(self) -> None:
        pending = self._pending
        if not pending:
            return
        self._pending = None
        whisper_backend = pending["wb"]
        size = pending["size"]
        align_engine_id = str(_LAST_CHOICE.get("alignment_engine") or "whisperx")
        align_model_id = str(_LAST_CHOICE.get("alignment_model") or "auto")
        align_device = str(_LAST_CHOICE.get("alignment_device") or "cpu")
        try:
            self.tab._release_audio_file_locks()
        except Exception:
            pass
        worker = VerificationWorker(
            self._items,
            str(whisper_backend.model_path(size)),
            pending["enable_asr"],
            pending["enable_align"],
            align_engine_id=align_engine_id,
            align_model_id=align_model_id,
            align_device=align_device,
        )
        session = self._session
        worker.status.connect(lambda message: self.main._set_status(message))
        worker.item_done.connect(self._on_item_done)
        worker.finished.connect(
            lambda result, session=session: self._on_finished(result, session)
        )
        worker.error.connect(
            lambda error, session=session: self._on_error(
                "Audio Verification error", error, session
            )
        )
        self.worker = worker
        self._set_busy(True)
        self.main._progress.setVisible(True)
        self.main._progress.setRange(0, 0)
        modules = []
        if pending["enable_asr"]:
            modules.append("WhisperX ASR")
        if pending["enable_align"]:
            alignment_engine = alignment_engines.get_engine(align_engine_id)
            modules.append(
                alignment_engine.display_name
                if alignment_engine is not None
                else align_engine_id
            )
        for request in self._extra_requests:
            engine = asr_engines.get_engine(request.get("engine", ""))
            modules.append(
                engine.display_name
                if engine else request.get("engine", "ASR")
            )
        module_text = ", ".join(modules) if modules else "no modules"
        self.main._set_status(
            f"Audio Verification: analyzing {len(self._items)} fragment(s) "
            f"({module_text})…"
        )
        worker.start()

    def cancel(self) -> None:
        if not self.active:
            return
        nw = self._ner_worker
        if nw is not None:
            self._ner_cancel_requested = True
            try:
                if nw.isRunning():
                    nw.request_cancel()
            except RuntimeError:
                pass
            self.main._set_status(
                "Audio Verification: cancelling named entity recognition\u2026", C["warning"]
            )
            return
        dl = self._dl_worker
        if dl is not None:
            self._session += 1
            self._pending = None
            try:
                if dl.isRunning():
                    if hasattr(dl, "request_cancel"):
                        dl.request_cancel()
                    dl.wait(3000)
                    if dl.isRunning():
                        dl.terminate()
                        dl.wait(2000)
            except RuntimeError:
                pass
            self._dl_worker = None
            self.main._progress.setVisible(False)
            self._set_busy(False)
            self.main._set_status("Audio Verification: download cancelled.", C["warning"])
            return
        xw = self._extra_worker
        if xw is not None:
            try:
                if xw.isRunning():
                    self._extra_queue = []
                    xw.request_cancel()
                    self.main._set_status(
                        "Audio Verification: cancelling after the current fragment…", C["warning"])
                    return
            except RuntimeError:
                pass
        w = self.worker
        if w is not None:
            try:
                if w.isRunning():
                    w.request_cancel()
                    self.main._set_status(
                        "Audio Verification: cancelling after the current fragment…", C["warning"])
            except RuntimeError:
                pass

    def _on_item_done(self, idx: int, obj: Dict) -> None:
        self.main._set_status(f"Fragment {idx + 1} analyzed.")

    def _on_finished(self, result: Dict, session: int) -> None:
        if session != self._session:
            return
        self._core_results = {
            entry.get("key"): dict(entry)
            for entry in result.get("results", [])
            if isinstance(entry, dict) and entry.get("key") is not None
        }
        self._results = [
            {"index": item["index"], "level": "pending", "extra_asr": {}}
            for item in self._items
        ]
        self._paths = {item["index"]: item["path"] for item in self._items}
        self._cancelled = bool(result.get("cancelled"))
        self._extra_queue = [] if self._cancelled else list(self._extra_requests)
        self._start_next_extra()

    def _start_next_extra(self) -> None:
        if self._cancelled or not self._extra_queue:
            self._present_report()
            return

        request = self._extra_queue.pop(0)
        engine_id = str(request.get("engine") or "")
        engine = asr_engines.get_engine(engine_id)
        if engine is None:
            error = f"Unknown ASR engine: {engine_id or '(empty)'}"
            for target in self._results:
                target.setdefault("extra_asr", {})[engine_id] = {
                    "ok": False, "text": "", "language": "",
                    "model": request.get("model", ""), "error": error,
                }
            self._start_next_extra()
            return

        ready, reason = engine.is_ready()
        if not ready:
            for target in self._results:
                target.setdefault("extra_asr", {})[engine_id] = {
                    "ok": False, "text": "", "language": "",
                    "model": request.get("model", ""),
                    "error": reason or "ASR engine is not ready.",
                }
            self.main._set_status(f"{engine.display_name}: {reason}", C["warning"])
            self._start_next_extra()
            return

        items = [
            {"key": item["index"], "audio_path": item["path"], "language": self._language}
            for item in self._items
        ]
        worker = asr_engines.ExtraASRWorker(
            engine.engine_id, items, request.get("model", "")
        )
        session = self._session
        model = request.get("model", "")
        name = engine.display_name
        worker.status.connect(lambda message, display_name=name: self.main._set_status(
            f"{display_name}: {message}"
        ))
        worker.item_done.connect(
            lambda index, entry, current_session=session, current_engine=engine_id:
            self._on_extra_item_done(index, entry, current_engine, current_session)
        )
        worker.finished.connect(
            lambda value, current_session=session, current_engine=engine_id, current_model=model:
            self._on_extra_finished(value, current_engine, current_model, current_session)
        )
        worker.error.connect(
            lambda error, current_session=session, current_engine=engine_id, current_model=model:
            self._on_extra_error(error, current_engine, current_model, current_session)
        )
        self._extra_worker = worker
        self.main._progress.setVisible(True)
        self.main._progress.setRange(0, 0)
        self.main._set_status(f"{name}: recognizing {len(items)} fragment(s)…")
        worker.start()

    def _on_extra_item_done(self, index: int, entry: Dict, engine_id: str,
                            session: int) -> None:
        if session != self._session or not isinstance(entry, dict):
            return
        target = next(
            (result for result in self._results if result.get("index") == index),
            None,
        )
        if target is None:
            return
        target.setdefault("extra_asr", {})[engine_id] = {
            "ok": bool(entry.get("ok")),
            "text": str(entry.get("text", "")),
            "language": entry.get("language", ""),
            "model": entry.get("model", ""),
            "error": entry.get("error", ""),
        }
        self.main._set_status(f"{_asr_engine_name(engine_id)}: fragment {index + 1} recognized.")

    def _on_extra_finished(self, result: Dict, engine_id: str, model: str,
                           session: int) -> None:
        if session != self._session:
            return
        self._extra_worker = None
        by_index = {entry.get("index"): entry for entry in self._results}
        for entry in result.get("results", []):
            if not isinstance(entry, dict):
                continue
            target = by_index.get(entry.get("key"))
            if target is None:
                continue
            target.setdefault("extra_asr", {})[engine_id] = {
                "ok": bool(entry.get("ok")),
                "text": str(entry.get("text", "")),
                "language": entry.get("language", ""),
                "model": entry.get("model", model),
                "error": entry.get("error", ""),
            }
        if result.get("cancelled"):
            self._cancelled = True
        self._start_next_extra()

    def _on_extra_error(self, tb: str, engine_id: str, model: str,
                        session: int) -> None:
        if session != self._session:
            return
        self._extra_worker = None
        logger.error(f"ASR engine '{engine_id}' failed:\n{tb}")
        lines = [line for line in tb.strip().splitlines() if line.strip()]
        message = lines[-1] if lines else "Unknown error."
        for result in self._results:
            stored = result.setdefault("extra_asr", {}).get(engine_id)
            if stored and stored.get("ok"):
                continue
            result.setdefault("extra_asr", {})[engine_id] = {
                "ok": False, "text": "", "language": "", "model": model,
                "error": message,
            }
        self.main._set_status(
            f"{_asr_engine_name(engine_id)} failed — its transcript is unavailable.",
            C["warning"],
        )
        self._start_next_extra()

    def fragment_for(self, index: int) -> Optional[Dict]:
        ctx = self._context()
        if ctx is None:
            return None
        return next(
            (f for f in ctx["fragments"] if f.get("index") == index),
            None,
        )

    def can_remove_fragments(self) -> bool:
        if self.active or self._regen_busy:
            return False
        return not getattr(self.tab, "_is_running", False)

    def remap_paths(self, paths: Dict[int, str], mapping: Dict[int, int]) -> Dict[int, str]:
        remapped: Dict[int, str] = {}
        for old_index, path in paths.items():
            new_index = mapping.get(old_index)
            if new_index is None:
                continue
            fragment = self.fragment_for(new_index)
            current = (fragment or {}).get("output_path")
            remapped[new_index] = current if current and os.path.isfile(current) else path
        return remapped

    def remove_fragments(self, indices: List[int]) -> Optional[Dict[int, int]]:
        if not indices:
            return None
        if not self.can_remove_fragments():
            self.main._set_status(
                "Wait for the running verification, regeneration or synthesis "
                "to finish before removing fragments.",
                C["warning"],
            )
            return None
        if getattr(self.tab, "ctx_index", 0) == 1:
            remover = self.tab._remove_ebook_fragments_by_index
        else:
            remover = self.tab._remove_fragments_by_index
        try:
            mapping = remover(set(indices))
        except Exception:
            logger.error(f"Fragment removal failed:\n{traceback.format_exc()}")
            self.main._set_status(
                "Fragment removal failed. See the log for details.", C["error"])
            return None
        if mapping is None:
            return None
        self._remap_state(mapping)
        return mapping

    def _remap_state(self, mapping: Dict[int, int]) -> None:
        self._results = [
            dict(r, index=mapping[r["index"]])
            for r in self._results if r.get("index") in mapping
        ]
        self._report_results = [
            dict(r, index=mapping[r["index"]])
            for r in self._report_results if r.get("index") in mapping
        ]
        self._report_paths = self.remap_paths(self._report_paths, mapping)
        self._paths = self.remap_paths(self._paths, mapping)
        items: List[Dict] = []
        for item in self._items:
            new_index = mapping.get(item.get("index"))
            if new_index is None:
                continue
            fragment = self.fragment_for(new_index)
            path = (fragment or {}).get("output_path")
            items.append(dict(
                item,
                index=new_index,
                path=path if path and os.path.isfile(path) else item.get("path"),
            ))
        self._items = items
        self._core_results = {
            mapping[k]: v for k, v in self._core_results.items() if k in mapping}
        self._ner_results = {
            mapping[k]: v for k, v in self._ner_results.items() if k in mapping}
        self._text_edits = {
            mapping[k]: v for k, v in self._text_edits.items() if k in mapping}
        self._regen_edits = {
            mapping[k]: v for k, v in self._regen_edits.items() if k in mapping}
        self._regen_indices = [
            mapping[i] for i in self._regen_indices if i in mapping]

    def pending_text_edit(self, index: int, base: str) -> Optional[str]:
        edit = self._text_edits.get(index)
        if edit is None:
            return None
        if edit[0] != base:
            self._text_edits.pop(index, None)
            return None
        return edit[1]

    def set_text_edit(self, index: int, base: str, text: str) -> None:
        if text.strip() == base.strip():
            self._text_edits.pop(index, None)
        else:
            self._text_edits[index] = (base, text)

    def _refresh_edited_fragments(self, indices: List[int]) -> None:
        ebook = getattr(self.tab, "ctx_index", 0) == 1
        if ebook:
            self.tab._ebook_speech_rate(rebuild=True)
        for index in indices:
            if ebook:
                self.tab._update_ebook_tree_item(index)
            else:
                self.tab._update_tree_item(index)
        tree = self.tab._ebook_tree if ebook else self.tab._tree
        preview = self.tab._ebook_preview_text if ebook else self.tab._preview_text
        selected = tree.selectedItems()
        if not selected:
            return
        selected_index = selected[0].data(0, Qt.ItemDataRole.UserRole)
        if selected_index not in indices:
            return
        fragment = self.fragment_for(selected_index)
        if fragment is not None:
            preview.setPlainText(fragment.get("text", ""))

    def _mark_edited_pending(self, fragments: List[Dict]) -> None:
        indices = []
        for fragment in fragments:
            if fragment.get("index") in self._regen_edits:
                fragment["status"] = "waiting"
                fragment["error_msg"] = None
                indices.append(fragment.get("index"))
        if indices:
            self._refresh_edited_fragments(indices)

    def _apply_regenerated_texts(self) -> None:
        edits = self._regen_edits
        self._regen_edits = {}
        if not edits:
            return
        applied = []
        for index, (base, new_text) in edits.items():
            fragment = self.fragment_for(index)
            if fragment is None or fragment.get("status") != "done":
                continue
            if str(fragment.get("text") or "") != base:
                continue
            path = fragment.get("output_path")
            if not path or not os.path.isfile(path):
                continue
            fragment["text"] = new_text
            current = self._text_edits.get(index)
            if current is not None:
                if current[1].strip() == new_text:
                    self._text_edits.pop(index, None)
                else:
                    self._text_edits[index] = (new_text, current[1])
            applied.append(index)
        if not applied:
            return
        self._refresh_edited_fragments(applied)
        if getattr(self.tab, "ctx_index", 0) == 1:
            auto = self.tab._auto_ebook_session_path()
            if auto:
                self.tab._write_ebook_session_to(str(auto))
        else:
            auto = self.tab._auto_session_path()
            if auto:
                self.tab._write_session_to(str(auto))
        if self._dialog is not None:
            try:
                self._dialog.reload_text(applied)
            except RuntimeError:
                pass

    def regenerate(self, indices: List[int]) -> None:
        if self.active or self._regen_busy:
            self.main._set_status(
                "Wait for the running verification or regeneration to finish.", C["warning"])
            return
        if getattr(self.tab, "_is_running", False):
            self.main._set_status(
                "Wait for the running synthesis to finish before regenerating.", C["warning"])
            return
        if not getattr(self.main, "_model_is_loaded", False):
            QMessageBox.warning(
                self.main, "Regenerate fragments",
                "The TTS model is not loaded. Load it first, then try again.")
            return
        if not self._run_config:
            return
        ctx = self._context()
        if ctx is None:
            return
        by_index = {f.get("index"): f for f in ctx["fragments"]}
        fragments = [by_index[i] for i in indices if i in by_index]
        if not fragments:
            QMessageBox.information(
                self.main, "Regenerate fragments",
                "The checked fragments no longer exist in the project.")
            return
        edits: Dict[int, Tuple[str, str]] = {}
        outdated: List[int] = []
        empty: List[int] = []
        for fragment in fragments:
            index = fragment.get("index")
            edit = self._text_edits.get(index)
            if edit is None:
                continue
            base, new_text = edit
            if str(fragment.get("text") or "") != base:
                outdated.append(index)
            elif not new_text.strip():
                empty.append(index)
            else:
                edits[index] = (base, new_text.strip())
        if outdated:
            for index in outdated:
                self._text_edits.pop(index, None)
            if self._dialog is not None:
                self._dialog.reload_text(outdated)
            numbers = ", ".join(f"#{index + 1}" for index in outdated)
            QMessageBox.warning(
                self.main, "Regenerate fragments",
                f"The text in the main list has changed since it was edited here: {numbers}.\n\n"
                "These edits were discarded. Check the text and try again.")
            return
        if empty:
            numbers = ", ".join(f"#{index + 1}" for index in empty)
            QMessageBox.warning(
                self.main, "Regenerate fragments",
                f"The edited text is empty: {numbers}.")
            return
        message = (
            f"Generate {len(fragments)} fragment(s) again with the TTS model "
            "and verify them again with the same settings?\n\n"
            "The existing audio of these fragments will be overwritten."
        )
        if edits:
            message += f"\n\n{len(edits)} fragment(s) will be generated with the edited text."
        reply = QMessageBox.question(
            self.main,
            "Regenerate fragments",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._regen_indices = [f.get("index") for f in fragments]
        self._regen_edits = edits
        self._regen_busy = True
        to_generate = [
            dict(f, text=edits[f.get("index")][1]) if f.get("index") in edits else f
            for f in fragments
        ]
        try:
            if getattr(self.tab, "ctx_index", 0) == 1:
                started = self.tab._start_ebook_synthesis(
                    fragments=to_generate, on_finished=self._on_regen_finished)
            else:
                started = self.tab._start_synthesis(
                    fragments=to_generate, on_finished=self._on_regen_finished)
        except Exception:
            logger.error(f"Regeneration could not start:\n{traceback.format_exc()}")
            started = False
        if not started:
            self._regen_busy = False
            self._regen_edits = {}
            return
        self._mark_edited_pending(fragments)

    def _on_regen_finished(self) -> None:
        try:
            self._apply_regenerated_texts()
        except Exception:
            logger.error(f"Edited text could not be saved:\n{traceback.format_exc()}")
        QTimer.singleShot(0, self._after_regeneration)

    def _after_regeneration(self) -> None:
        ctx = self._context()
        if ctx is None:
            self._regen_busy = False
            return
        by_index = {f.get("index"): f for f in ctx["fragments"]}
        done = [
            index for index in self._regen_indices
            if (by_index.get(index) or {}).get("status") == "done"
        ]
        failed = len(self._regen_indices) - len(done)
        if not done:
            self._regen_busy = False
            self.main._set_status(
                "Regeneration finished without any new audio. Verification skipped.",
                C["warning"])
            return
        text = (
            "Regeneration finished. Unload the TTS model to free VRAM/RAM "
            "before the verification starts?\n\n"
            "Yes: unload it (reload it before generating again)\n"
            "No: keep it loaded\n"
            "Cancel: skip the verification"
        )
        if failed:
            text = f"{failed} fragment(s) failed to generate and will be skipped.\n\n" + text
        reply = QMessageBox.question(
            self.main,
            "Audio Verification",
            text,
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            self._regen_busy = False
            self.main._set_status(
                "Regeneration finished. Verification skipped.", C["warning"])
            return
        if reply == QMessageBox.StandardButton.Yes:
            self.main._set_status("Unloading the TTS model…")
            self.main._unload_model_async(
                lambda error, indices=list(done): self._begin_reverification(indices, error)
            )
            return
        self._begin_reverification(list(done), None)

    def _begin_reverification(self, indices: List[int], unload_error: Optional[str]) -> None:
        if unload_error:
            self.main._set_status(
                f"The TTS model could not be unloaded: {unload_error}", C["warning"])
        ctx = self._context()
        run = self._run_config
        if ctx is None or not run:
            self._regen_busy = False
            return
        wanted = set(indices)
        items = [
            item for item in self._collect_items(ctx, "all")
            if item["index"] in wanted
        ]
        language = self._language
        for item in items:
            item["language"] = language
            item["expected_text"] = audio_cleanup.build_text(
                item, ctx["convert_numbers"], language
            )
        items = [item for item in items if item["expected_text"]]
        if not items:
            self._regen_busy = False
            self.main._set_status(
                "No regenerated fragment could be verified.", C["warning"])
            return
        self._items = items
        self._core_results = {}
        self._results = []
        self._paths = {}
        self._report_presented = False
        self._cancelled = False
        self._extra_queue = []
        self._rerun_mode = True
        self._pending = dict(run, ner_done=False)
        self._session += 1
        self._reset_ner_state()
        self._regen_busy = False
        _register_shutdown()
        self._launch()

    def _present_report(self) -> None:
        if self._report_presented:
            return
        self._report_presented = True

        slots = {result.get("index"): result for result in self._results}
        evaluated = []
        for item in self._items:
            index = item["index"]
            core_result = self._core_results.get(index)
            slot = slots.get(index, {"extra_asr": {}})
            if core_result is None and self._cancelled:
                evaluated.append(_skipped_result(item, self._language))
                continue
            if core_result is None:
                core_result = {
                    "ok": False,
                    "error": "No core analysis result was returned.",
                    "asr": {"ok": False, "status": "disabled"},
                    "alignment": {"ok": False, "status": "disabled"},
                }
            else:
                core_result = dict(core_result)

            extra_results = slot.get("extra_asr") or {}
            asr_results = {}
            if "whisperx" in self._selected_asr_engines:
                whisperx_result = dict(
                    core_result.get("asr") or {
                        "ok": False,
                        "error": "WhisperX ASR returned no result.",
                    }
                )
                if not whisperx_result.get("model"):
                    whisperx_result["model"] = getattr(self, "_whisper_size", "")
                asr_results["whisperx"] = whisperx_result
            for request in self._extra_requests:
                engine_id = str(request.get("engine") or "")
                result = extra_results.get(engine_id)
                if result is None:
                    error = (
                        "ASR was not run because verification was cancelled."
                        if self._cancelled else "ASR engine returned no result."
                    )
                    result = {
                        "ok": False,
                        "text": "",
                        "language": "",
                        "model": request.get("model", ""),
                        "error": error,
                    }
                asr_results[engine_id] = dict(result)

            cancellation_missing = self._cancelled and any(
                not result.get("ok")
                and "cancelled" in str(result.get("error") or "").casefold()
                for result in asr_results.values()
            )
            completed_signal = (
                any(result.get("ok") for result in asr_results.values())
                or (core_result.get("alignment") or {}).get("ok")
            )
            if cancellation_missing and not completed_signal:
                skipped = _skipped_result(item, self._language)
                skipped["notes"].append(
                    "No selected risk-scoring analysis completed before cancellation."
                )
                evaluated.append(skipped)
                continue

            requested_primary = self._primary_asr_engine
            effective_primary = requested_primary
            primary_result = asr_results.get(requested_primary) if requested_primary else None
            primary_fallback = False
            if not (primary_result and primary_result.get("ok")):
                for engine_id in self._selected_asr_engines:
                    candidate = asr_results.get(engine_id)
                    if candidate and candidate.get("ok"):
                        effective_primary = engine_id
                        primary_result = candidate
                        primary_fallback = engine_id != requested_primary
                        break

            if primary_result is None:
                primary_result = core_result.get("asr") or {
                    "ok": False,
                    "status": "disabled",
                    "note": "No ASR engine was selected.",
                }

            core_result["asr"] = dict(primary_result)
            primary_language = str(core_result["asr"].get("language") or "")
            if (
                primary_language
                and primary_language != self._language
                and _language_matches(primary_language, self._language)
            ):
                core_result["asr"]["language_raw"] = primary_language
                core_result["asr"]["language"] = self._language
            core_result["asr_results"] = asr_results
            core_result["primary_asr_engine"] = effective_primary or ""
            core_result["requested_primary_asr_engine"] = requested_primary or ""
            core_result["primary_asr_fallback"] = primary_fallback
            core_result["ok"] = bool(
                core_result.get("ok")
                or (primary_result and primary_result.get("ok"))
                or (core_result.get("alignment") or {}).get("ok")
            )

            result = evaluate_fragment(
                item,
                core_result,
                self._language,
                self._entity_info_for(item),
            )
            result["extra_asr"] = {
                engine_id: dict(value)
                for engine_id, value in extra_results.items()
            }
            evaluated.append(result)

        rerun = self._rerun_mode
        paths = dict(self._paths)
        fresh = list(evaluated)
        if rerun:
            merged = {result["index"]: result for result in self._report_results}
            paths = dict(self._report_paths)
            paths.update(self._paths)
            for result in evaluated:
                if result["level"] == "skipped" and result["index"] in merged:
                    continue
                result["rechecked"] = True
                merged[result["index"]] = result
            evaluated = list(merged.values())
        evaluated.sort(key=lambda result: (-result["risk"], result["index"]))
        self._results = evaluated
        self._report_results = list(evaluated)
        self._report_paths = dict(paths)
        self._rerun_mode = False
        self.main._progress.setVisible(False)
        self._set_busy(False)
        results = self._results
        cancelled = self._cancelled
        if rerun:
            flagged = sum(1 for result in fresh if result["level"] in ("suspect", "review"))
            color = C["warning"] if flagged or cancelled else C["success"]
            message = (f"Re-verification finished: {len(fresh)} fragment(s) checked, "
                       f"{flagged} still flagged.")
        else:
            flagged = sum(1 for result in results if result["level"] in ("suspect", "review"))
            skipped = sum(1 for result in results if result["level"] == "skipped")
            color = C["warning"] if flagged or cancelled else C["success"]
            message = f"Audio Verification finished: {len(results)} analyzed, {flagged} flagged."
            if skipped:
                message += f" {skipped} skipped."
        if cancelled:
            message += " Cancelled."
        self.main._set_status(message, color)
        if self._dialog is not None:
            try:
                self._dialog.shutdown()
            except Exception:
                pass
        dialog = VerificationReportDialog(self.main, results, paths, cancelled, self)
        dialog.destroyed.connect(self._on_dialog_destroyed)
        self._dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_dialog_destroyed(self, *_args) -> None:
        self._dialog = None

    def _on_error(self, title: str, tb: str, session: Optional[int] = None) -> None:
        if session is not None and session != self._session:
            return
        self._pending = None
        self._dl_worker = None

        def _reset():
            self.main._progress.setVisible(False)
            self._set_busy(False)

        self.main._on_error(title, tb, reset_fn=_reset)

    def shutdown(self) -> None:
        if self._dialog is not None:
            try:
                self._dialog.shutdown()
            except Exception:
                pass
            self._dialog = None
        self._ner_cancel_requested = True
        for w in [self.worker, self._dl_worker, self._extra_worker,
                  self._ner_worker, *self._retired_workers]:
            if w is None:
                continue
            try:
                if w.isRunning():
                    if hasattr(w, "request_cancel"):
                        w.request_cancel()
                    w.wait(15000)
                    if w.isRunning():
                        w.terminate()
                        w.wait(3000)
            except RuntimeError:
                pass


_CONTROLLERS: List[VerificationController] = []
_SHUTDOWN_REGISTERED = False


def _register_shutdown() -> None:
    global _SHUTDOWN_REGISTERED
    if _SHUTDOWN_REGISTERED:
        return
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is not None:
        app.aboutToQuit.connect(_shutdown_all)
    _SHUTDOWN_REGISTERED = True


def _shutdown_all() -> None:
    for ctrl in _CONTROLLERS:
        ctrl.shutdown()


def get_controller(tab) -> VerificationController:
    ctrl = getattr(tab, "_verification_controller", None)
    if ctrl is None:
        ctrl = VerificationController(tab)
        tab._verification_controller = ctrl
        _CONTROLLERS.append(ctrl)
    return ctrl


def start_verification(tab) -> None:
    get_controller(tab).start()