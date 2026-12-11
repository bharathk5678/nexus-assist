"""Cascade: generate, gate, and escalate to the strong model once if the small one fails."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from nexus.models.factory import ModelSet
from nexus.observability.tracing import step
from nexus.quality.gate import GateResult, QualityGate
from nexus.retrieval.models import RetrievedChunk
from nexus.routing.router import Route

HANDOFF_MESSAGE = (
    "I couldn't produce an answer I can verify against the policy documents. "
    "Please hand this question to a senior loan officer or the policy team, "
    "quoting the correlation ID."
)


@dataclass(frozen=True)
class Attempt:
    model: str
    gate: GateResult


@dataclass(frozen=True)
class CascadeResult:
    kind: Literal["answer", "refusal"]  # same vocabulary as cache.models.AnswerKind
    text: str
    route: Route
    attempts: tuple[Attempt, ...]
    chunks: tuple[RetrievedChunk, ...]  # the ones the answer may cite; empty for a refusal

    @property
    def model(self) -> str | None:
        """The model whose answer was returned; None for a refusal."""
        return self.attempts[-1].model if self.kind == "answer" else None

    @property
    def escalated(self) -> bool:
        return len(self.attempts) > 1


class Cascade:
    def __init__(self, models: ModelSet, gate: QualityGate, max_tokens: int = 800) -> None:
        self._models = models
        self._gate = gate
        self._max_tokens = max_tokens

    def run(
        self,
        system: str,
        user: str,
        chunks: Sequence[RetrievedChunk],
        route: Route,
        access_group: str = "unknown",
    ) -> CascadeResult:
        """`chunks` are the ones in the prompt. A refusal is not cacheable (kind != "answer")."""
        with step("quality.cascade", access_group=access_group, route=route.tier) as span:
            tiers = [route.tier] if route.tier == "strong" else ["small", "strong"]
            attempts: list[Attempt] = []
            for tier in tiers:
                model = self._models.small if tier == "small" else self._models.strong
                with step("models.generate", model=model.name, tier=tier):
                    completion = model.generate(system, user, self._max_tokens)
                result = self._gate.check(completion.text, chunks)
                attempts.append(Attempt(completion.model, result))
                if result.passed:
                    span.set_attribute("cascade.outcome", "answer")
                    span.set_attribute("cascade.attempts", len(attempts))
                    return CascadeResult(
                        "answer", completion.text, route, tuple(attempts), tuple(chunks)
                    )
            span.set_attribute("cascade.outcome", "refusal")
            span.set_attribute("cascade.attempts", len(attempts))
            return CascadeResult("refusal", HANDOFF_MESSAGE, route, tuple(attempts), ())
