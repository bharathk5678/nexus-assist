"""Conversation history and its summarizer."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Turn:
    question: str  # already redacted by the input guardrails
    answer: str


class Summarizer(Protocol):
    def summarize(self, turns: Sequence[Turn]) -> str: ...


class StubSummarizer:
    """Deterministic stand-in: lists the last few questions and says how many it left out."""

    def __init__(self, keep: int = 3) -> None:
        self._keep = keep

    def summarize(self, turns: Sequence[Turn]) -> str:
        if not turns:
            return ""
        recent = turns[-self._keep :]
        omitted = len(turns) - len(recent)
        note = f" ({omitted} earlier not shown)" if omitted else ""
        return f"Earlier questions{note}: " + " | ".join(t.question for t in recent)
