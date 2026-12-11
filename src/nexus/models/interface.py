"""The LLM interface. Pipeline code depends on this, never on a vendor SDK."""

from dataclasses import dataclass
from typing import Protocol

NO_ANSWER_TEXT = "The provided policy clauses do not answer this question."


class ModelError(Exception):
    """A model call failed (down, timed out, rejected). Real adapters raise this, wrapping the
    SDK's own errors, so the orchestrator can take the fault path without catching everything."""


@dataclass(frozen=True)
class Completion:
    text: str
    model: str  # the model's name, for the record


class LLM(Protocol):
    name: str

    def generate(self, system: str, user: str, max_tokens: int) -> Completion: ...
