from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Thresholds:
    auto: float = 0.50
    review: float = 0.35

    @classmethod
    def from_env(cls) -> "Thresholds":
        return cls(
            float(os.environ.get("NUMBER_NORMALIZER_AUTO_THRESHOLD", cls.auto)),
            float(os.environ.get("NUMBER_NORMALIZER_REVIEW_THRESHOLD", cls.review)),
        )
