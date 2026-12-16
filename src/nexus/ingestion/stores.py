"""In-memory VectorIndex, KeywordIndex and DocumentStore."""

import math
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from nexus.ingestion.interfaces import Vector
from nexus.ingestion.models import Chunk, Hit, Parent
from nexus.ingestion.scope import MetadataFilter
from nexus.ingestion.text import tokenize


def _allowed(chunk: Chunk, groups: frozenset[str] | None, where: MetadataFilter | None) -> bool:
    if groups is not None and chunk.access_group not in groups:
        return False
    return where is None or where.allows(chunk)


class InMemoryVectorIndex:
    def __init__(self) -> None:
        self._items: dict[str, tuple[Chunk, Vector]] = {}

    def upsert(self, items: Sequence[tuple[Chunk, Vector]]) -> None:
        for chunk, vector in items:
            self._items[chunk.chunk_id] = (chunk, vector)

    def delete_doc(self, doc_id: str, keep_version: int | None = None) -> None:
        self._items = {
            cid: (c, v)
            for cid, (c, v) in self._items.items()
            if not (c.doc_id == doc_id and c.version != keep_version)
        }

    def count(self, doc_id: str | None = None) -> int:
        return sum(1 for c, _ in self._items.values() if doc_id in (None, c.doc_id))

    def search(
        self,
        vector: Vector,
        k: int,
        access_groups: frozenset[str] | None = None,
        where: MetadataFilter | None = None,
    ) -> list[Hit]:
        """Cosine similarity; vectors are expected to be L2-normalised, but we normalise anyway."""
        qn = math.sqrt(sum(x * x for x in vector)) or 1.0
        hits = []
        for chunk, vec in self._items.values():
            if _allowed(chunk, access_groups, where):
                vn = math.sqrt(sum(x * x for x in vec)) or 1.0
                hits.append(
                    Hit(chunk, sum(a * b for a, b in zip(vector, vec, strict=True)) / (qn * vn))
                )
        return sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))[:k]


class InMemoryKeywordIndex:
    """BM25 via rank-bm25 over "doc_id + clause text", so exact ids like HL-204 match."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._bm25: BM25Okapi | None = None
        self._order: list[Chunk] = []

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        self._bm25 = None

    def delete_doc(self, doc_id: str, keep_version: int | None = None) -> None:
        self._chunks = {
            cid: c
            for cid, c in self._chunks.items()
            if not (c.doc_id == doc_id and c.version != keep_version)
        }
        self._bm25 = None

    def count(self, doc_id: str | None = None) -> int:
        return sum(1 for c in self._chunks.values() if doc_id in (None, c.doc_id))

    def search(
        self,
        query: str,
        k: int,
        access_groups: frozenset[str] | None = None,
        where: MetadataFilter | None = None,
    ) -> list[Hit]:
        if not self._chunks:
            return []
        if self._bm25 is None:
            self._order = sorted(self._chunks.values(), key=lambda c: c.chunk_id)
            self._bm25 = BM25Okapi([tokenize(f"{c.doc_id} {c.text}") for c in self._order])
        scores = self._bm25.get_scores(tokenize(query))
        hits = [
            Hit(c, float(s))
            for c, s in zip(self._order, scores, strict=True)
            if s > 0 and _allowed(c, access_groups, where)
        ]
        return sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))[:k]


class InMemoryDocumentStore:
    def __init__(self) -> None:
        self._parents: dict[str, Parent] = {}

    def put_parents(self, parents: Sequence[Parent]) -> None:
        for parent in parents:
            self._parents[parent.parent_id] = parent

    def get(self, parent_id: str) -> Parent | None:
        return self._parents.get(parent_id)

    def live_version(self, doc_id: str) -> int | None:
        versions = [p.version for p in self._parents.values() if p.doc_id == doc_id]
        return max(versions) if versions else None

    def delete_doc(self, doc_id: str, keep_version: int | None = None) -> None:
        self._parents = {
            pid: p
            for pid, p in self._parents.items()
            if not (p.doc_id == doc_id and p.version != keep_version)
        }

    def count(self, doc_id: str | None = None) -> int:
        return sum(1 for p in self._parents.values() if doc_id in (None, p.doc_id))
