"""The cache the pipeline talks to: backend + the rules about what may be cached."""

from collections.abc import Sequence

from nexus.cache.guards import contains_personal_identifier, is_cacheable
from nexus.cache.interfaces import Cache
from nexus.cache.models import AnswerKind, CacheHit
from nexus.observability.tracing import step


class GuardedCache:
    """Adds the question-aware rules the vector-only Cache interface cannot see.

    - Questions with personal identifiers skip the cache entirely (no lookup, no store).
    - Only real answers are stored: never refusals, clarifications, errors or degraded answers.
    - Answers with no source documents are not stored (nothing could invalidate them).
    It also satisfies the ingestion CacheInvalidator interface.
    """

    def __init__(self, backend: Cache, default_ttl_s: float = 3600.0) -> None:
        self.backend = backend
        self.default_ttl_s = default_ttl_s

    def lookup(
        self, question: str, question_vector: Sequence[float], access_group: str
    ) -> CacheHit | None:
        with step("cache.lookup", access_group=access_group) as span:
            if contains_personal_identifier(question):
                span.set_attribute("skipped", "personal_identifier")
                return None
            hit = self.backend.lookup(question_vector, access_group)
            span.set_attribute("hit", hit is not None)
            if hit is not None:
                span.set_attribute("similarity", round(hit.similarity, 4))
            return hit

    def store(
        self,
        question: str,
        question_vector: Sequence[float],
        answer: str,
        access_group: str,
        source_doc_ids: Sequence[str],
        ttl: float | None = None,
        kind: AnswerKind = "answer",
    ) -> bool:
        with step("cache.store", access_group=access_group, kind=kind) as span:
            skipped = self._skip_reason(question, answer, source_doc_ids, kind)
            if skipped is None:
                ttl = self.default_ttl_s if ttl is None else ttl
                if self.backend.store(question_vector, answer, access_group, source_doc_ids, ttl):
                    span.set_attribute("stored", True)
                    return True
                skipped = "backend_rejected"
            span.set_attribute("stored", False)
            span.set_attribute("skipped", skipped)
            return False

    def invalidate_by_doc(self, doc_id: str) -> int:
        with step("cache.invalidate_by_doc", doc_id=doc_id) as span:
            removed = self.backend.invalidate_by_doc(doc_id)
            span.set_attribute("removed", removed)
            return removed

    @staticmethod
    def _skip_reason(
        question: str, answer: str, source_doc_ids: Sequence[str], kind: AnswerKind
    ) -> str | None:
        if not is_cacheable(kind):
            return f"kind_{kind}"
        if contains_personal_identifier(question):
            return "personal_identifier"
        if not answer.strip():
            return "empty_answer"
        if not source_doc_ids:
            return "no_sources"
        return None
