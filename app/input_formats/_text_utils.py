"""Shared text helpers restored from the pre-refactor ``input_formats.py``.

Unchanged original implementation.  The only addition is a function-local
``from . import Segment`` inside ``_merge_continuations`` - importing it at
module level would make the package import circular again.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:  # pragma: no cover
    from . import Segment


_WHITESPACE_RE = re.compile(r'\s+')
_NOISE_RE = re.compile(r'^[\W\d\s]+$')
_FOOTNOTE_RE = re.compile(r'\[\d+\]|(?<=\w)[\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u2070]+')
_URL_RE = re.compile(r'https?://\S+|www\.\S+')
_SENTENCE_SPLIT_RE = re.compile(
    r'(?<=[.!?\u2026])\s+'
    r'(?=[A-Z\u00C0-\u00D6\u00D8-\u00DE\u0410-\u042F\u0401\u201e""\u00ab\u00bb\u2018\u2019])'
)
_SENTENCE_END_RE = re.compile(r'[.!?\u2026]\s*$')


def _local_tag(tag: str) -> str:
    return tag.split('}', 1)[-1] if '}' in tag else tag


def _clean_text(text: str) -> str:
    text = _URL_RE.sub('', text)
    text = _FOOTNOTE_RE.sub('', text)
    return _WHITESPACE_RE.sub(' ', text).strip()


def _split_sentences(text: str, merge_orphans: bool = True) -> List[str]:
    if not text or len(text) < 5:
        return [text] if text else []

    parts = _SENTENCE_SPLIT_RE.split(text)
    result = []

    for part in parts:
        part = part.strip()
        if not part or _NOISE_RE.fullmatch(part):
            continue
        result.append(part)

    if merge_orphans and len(result) > 1:
        final = [result[0]]
        for part in result[1:]:
            if not _SENTENCE_END_RE.search(final[-1]):
                final[-1] = final[-1] + ' ' + part
            else:
                final.append(part)
        result = final

    return result or [text]


_PRONOUN_I_RE = re.compile(r"^I\b")


def _is_continuation_start(text: str) -> bool:
    text = text.lstrip()
    if not text:
        return False
    ch = text[0]
    if ch.isdigit():
        return True
    if not ch.isalpha():
        return True
    if ch.lower() == ch.upper():
        return True
    if ch.islower():
        return True
    return bool(_PRONOUN_I_RE.match(text))


def _merge_continuations(
    segments: List[Segment],
    max_gap_ms: int = 1000,
    min_len: int = 5,
) -> List[Segment]:
    from . import Segment  # local import - keeps the package import acyclic

    if not segments:
        return segments

    merged = []
    i = 0
    while i < len(segments):
        seg = segments[i]
        while i + 1 < len(segments):
            nxt = segments[i + 1]
            gap = nxt.start_ms - seg.end_ms
            a_text = seg.text.strip() if seg.text else ''
            b_text = nxt.text.strip() if nxt.text else ''
            same_speaker = seg.speaker == nxt.speaker
            if (
                gap <= max_gap_ms
                and len(a_text) >= min_len
                and len(b_text) >= min_len
                and a_text[-1] not in '.?!\u2026'
                and _is_continuation_start(b_text)
                and same_speaker
            ):
                seg = Segment(
                    index=seg.index,
                    start_ms=seg.start_ms,
                    end_ms=nxt.end_ms,
                    text=a_text + ' ' + b_text,
                    speaker=seg.speaker if seg.speaker else nxt.speaker,
                )
                i += 1
            else:
                break
        merged.append(seg)
        i += 1

    for new_idx, seg in enumerate(merged):
        merged[new_idx] = Segment(
            index=new_idx,
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            text=seg.text,
            speaker=seg.speaker,
        )

    return merged