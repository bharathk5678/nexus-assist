"""Rules for what must never touch the cache."""

from nexus.cache.models import AnswerKind
from nexus.guardrails.pii import find_pii


def contains_personal_identifier(text: str) -> bool:
    """Same definition of "personal identifier" as the input guardrail."""
    return bool(find_pii(text))


def is_cacheable(kind: AnswerKind) -> bool:
    return kind == "answer"
