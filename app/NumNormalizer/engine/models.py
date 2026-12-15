from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Optional


@dataclass(frozen=True)
class NumericSpan:
    start: int
    end: int
    raw: str
    number_text: str
    kind: str
    value: Optional[Decimal] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TokenInfo:
    text: str
    lemma: str = ""
    upos: str = ""
    xpos: str = ""
    feats: str = ""
    head: int = 0
    deprel: str = ""
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    sentence_id: int = 0
    token_id: int = 0


@dataclass(frozen=True)
class GrammaticalRequest:
    language: str
    number_type: str = "cardinal"
    grammatical_case: str = "nom"
    gender: Optional[str] = None
    grammatical_number: Optional[str] = None
    context: str = ""
    confidence: float = 0.5
    source: str = "default"
    features: dict[str, Any] = field(default_factory=dict)
