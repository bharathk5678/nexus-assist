"""Cache result and answer-kind types."""

from dataclasses import dataclass
from typing import Literal

# Only "answer" is ever cached. Refusals, clarifications, errors and degraded
# (chunks-only) answers must be recomputed every time.
AnswerKind = Literal["answer", "refusal", "clarification", "error", "degraded"]


@dataclass(frozen=True)
class CacheHit:
    answer: str
    similarity: float
    entry_id: str
    source_doc_ids: tuple[str, ...]
