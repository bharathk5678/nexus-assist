"""Rule-based model routing. No model decides this, so it is cheap, testable and explainable."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from nexus.observability.tracing import step
from nexus.retrieval.models import RetrievedChunk
from nexus.settings import Settings

Tier = Literal["small", "strong"]


@dataclass(frozen=True)
class Route:
    tier: Tier
    reason: str  # a short code, e.g. "sensitive_topic:hardship"; never question text


class RuleRouter:
    """First matching rule wins:

    1. question mentions a sensitive topic            -> strong
    2. fewer than `min_chunks` chunks in the context  -> strong
    3. top rerank score below `weak_score`            -> strong
    4. top rerank score at or above `strong_score`    -> small
    5. otherwise (the band between)                   -> `default`
    """

    def __init__(
        self,
        sensitive_topics: Sequence[str],
        min_chunks: int = 2,
        weak_score: float = 0.30,
        strong_score: float = 0.45,
        default: Tier = "small",
    ) -> None:
        if weak_score > strong_score:
            raise ValueError("weak_score must not exceed strong_score")
        self._topics = [t.lower() for t in sensitive_topics]
        self.min_chunks = min_chunks
        self.weak_score = weak_score
        self.strong_score = strong_score
        self.default = default

    @classmethod
    def from_settings(cls, settings: Settings) -> "RuleRouter":
        return cls(
            settings.sensitive_topics,
            settings.route_min_chunks,
            settings.route_weak_score,
            settings.route_strong_score,
            settings.route_default,
        )

    def route(
        self, question: str, chunks: Sequence[RetrievedChunk], access_group: str = "unknown"
    ) -> Route:
        with step("routing.route", access_group=access_group, chunks=len(chunks)) as span:
            route = self._decide(question, chunks)
            span.set_attribute("route.tier", route.tier)
            span.set_attribute("route.reason", route.reason)
            return route

    def _decide(self, question: str, chunks: Sequence[RetrievedChunk]) -> Route:
        lowered = " ".join(question.lower().split())
        for topic in self._topics:
            if topic in lowered:
                return Route("strong", f"sensitive_topic:{topic}")
        if len(chunks) < self.min_chunks:
            return Route("strong", f"few_chunks:{len(chunks)}")
        top = max(c.rerank_score for c in chunks)
        if top < self.weak_score:
            return Route("strong", f"weak_top_score:{top:.2f}")
        if top >= self.strong_score:
            return Route("small", f"strong_evidence:{top:.2f}")
        return Route(self.default, f"default:{top:.2f}")
