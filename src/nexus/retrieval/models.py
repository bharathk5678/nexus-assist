"""Retrieval result types."""

from dataclasses import dataclass

from nexus.ingestion.models import Chunk, Parent


@dataclass(frozen=True)
class Fused:
    chunk: Chunk
    rrf_score: float
    vector_rank: int | None  # 1-based; None if the vector search did not return it
    keyword_rank: int | None
    vector_score: float | None
    keyword_score: float | None


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    parent: Parent | None
    rerank_score: float
    rrf_score: float
    vector_rank: int | None
    keyword_rank: int | None
    vector_score: float | None
    keyword_score: float | None

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def clause_no(self) -> str:
        return self.chunk.clause_no

    @property
    def access_group(self) -> str:
        return self.chunk.access_group
