"""Hybrid retrieval: access-filtered vector + BM25 in parallel, RRF, rerank, attach parents."""

import contextvars
from concurrent.futures import ThreadPoolExecutor

from nexus.ingestion.interfaces import DocumentStore, Embedder, KeywordIndex, Vector, VectorIndex
from nexus.ingestion.models import Hit
from nexus.ingestion.scope import MetadataFilter
from nexus.observability.tracing import step
from nexus.retrieval.access import allowed_groups
from nexus.retrieval.fusion import reciprocal_rank_fusion
from nexus.retrieval.models import Fused, RetrievedChunk
from nexus.retrieval.reranker import Reranker


class HybridRetriever:
    def __init__(
        self,
        *,
        embedder: Embedder,
        vectors: VectorIndex,
        keywords: KeywordIndex,
        docs: DocumentStore,
        reranker: Reranker,
        candidates: int = 20,
        top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.vectors = vectors
        self.keywords = keywords
        self.docs = docs
        self.reranker = reranker
        self.candidates = candidates
        self.top_k = top_k

    def retrieve(
        self,
        question: str,
        asker_group: str,
        query_vector: Vector | None = None,
        where: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Search and rerank in one call."""
        groups = allowed_groups(asker_group)  # raises for unknown groups
        with step("retrieval.hybrid", asker_group=asker_group, top_k=self.top_k):
            fused = self._search(question, groups, query_vector, where)
            return self._rerank(question, fused)

    def search(
        self,
        question: str,
        asker_group: str,
        query_vector: Vector | None = None,
        where: MetadataFilter | None = None,
    ) -> list[Fused]:
        """First stage only: access-filtered vector + BM25 searches, fused by RRF."""
        groups = allowed_groups(asker_group)
        with step("retrieval.search", asker_group=asker_group):
            return self._search(question, groups, query_vector, where)

    def rerank(self, question: str, fused: list[Fused]) -> list[RetrievedChunk]:
        """Second stage: rerank the fused candidates, keep top_k, attach parent sections."""
        return self._rerank(question, fused)

    def _search(
        self,
        question: str,
        groups: frozenset[str],
        query_vector: Vector | None,
        where: MetadataFilter | None,
    ) -> list[Fused]:
        vector = query_vector or self.embedder.embed([question])[0]
        where = where or MetadataFilter()  # never unfiltered: superseded and state-scoped are out
        with ThreadPoolExecutor(max_workers=2) as pool:
            # One context copy per task so each span nests under the caller's span.
            v_future = pool.submit(
                contextvars.copy_context().run, self._vector_search, vector, groups, where
            )
            k_future = pool.submit(
                contextvars.copy_context().run, self._keyword_search, question, groups, where
            )
            vector_hits, keyword_hits = v_future.result(), k_future.result()

        with step("retrieval.fusion") as span:
            fused = reciprocal_rank_fusion(vector_hits, keyword_hits)
            span.set_attribute("candidates", len(fused))
            return fused

    def _rerank(self, question: str, fused: list[Fused]) -> list[RetrievedChunk]:
        with step("retrieval.rerank", candidates=len(fused)):
            scores = self.reranker.score(question, [f.chunk for f in fused])
        ranked = sorted(
            zip(fused, scores, strict=True),
            key=lambda p: (-p[1], -p[0].rrf_score, p[0].chunk.chunk_id),
        )[: self.top_k]

        with step("retrieval.attach_parents", results=len(ranked)):
            return [
                RetrievedChunk(
                    chunk=f.chunk,
                    parent=self.docs.get(f.chunk.parent_id),
                    rerank_score=score,
                    rrf_score=f.rrf_score,
                    vector_rank=f.vector_rank,
                    keyword_rank=f.keyword_rank,
                    vector_score=f.vector_score,
                    keyword_score=f.keyword_score,
                )
                for f, score in ranked
            ]

    def _vector_search(
        self, vector: Vector, groups: frozenset[str], where: MetadataFilter | None
    ) -> list[Hit]:
        with step("retrieval.vector_search", k=self.candidates) as span:
            hits = self.vectors.search(vector, self.candidates, groups, where)
            span.set_attribute("hits", len(hits))
            return hits

    def _keyword_search(
        self, question: str, groups: frozenset[str], where: MetadataFilter | None
    ) -> list[Hit]:
        with step("retrieval.keyword_search", k=self.candidates) as span:
            hits = self.keywords.search(question, self.candidates, groups, where)
            span.set_attribute("hits", len(hits))
            return hits
