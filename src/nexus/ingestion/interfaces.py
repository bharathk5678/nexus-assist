"""Interfaces for every external dependency of ingestion. In-memory versions live beside them."""

from collections.abc import Sequence
from typing import Protocol

from nexus.ingestion.models import Chunk, DeadLetter, Hit, Job, Parent
from nexus.ingestion.scope import MetadataFilter

Vector = list[float]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> list[Vector]: ...


class VectorIndex(Protocol):
    def upsert(self, items: Sequence[tuple[Chunk, Vector]]) -> None: ...
    def delete_doc(self, doc_id: str, keep_version: int | None = None) -> None: ...
    def count(self, doc_id: str | None = None) -> int: ...
    def search(
        self,
        vector: Vector,
        k: int,
        access_groups: frozenset[str] | None = None,
        where: MetadataFilter | None = None,
    ) -> list[Hit]: ...


class KeywordIndex(Protocol):
    def upsert(self, chunks: Sequence[Chunk]) -> None: ...
    def delete_doc(self, doc_id: str, keep_version: int | None = None) -> None: ...
    def count(self, doc_id: str | None = None) -> int: ...
    def search(
        self,
        query: str,
        k: int,
        access_groups: frozenset[str] | None = None,
        where: MetadataFilter | None = None,
    ) -> list[Hit]: ...


class DocumentStore(Protocol):
    """Holds parent sections."""

    def put_parents(self, parents: Sequence[Parent]) -> None: ...
    def get(self, parent_id: str) -> Parent | None: ...
    def live_version(self, doc_id: str) -> int | None:
        """Version of the document currently served, or None if it is not ingested."""

    def delete_doc(self, doc_id: str, keep_version: int | None = None) -> None: ...
    def count(self, doc_id: str | None = None) -> int: ...


class JobQueue(Protocol):
    def enqueue(self, job: Job) -> bool:
        """Add a job. Returns False if its doc_id+version is already done or pending."""

    def dequeue(self) -> Job | None: ...
    def mark_done(self, job: Job) -> None: ...
    def is_done(self, key: str) -> bool: ...
    def dead_letter(self, job: Job, reason: str) -> None: ...
    def dead_letters(self) -> list[DeadLetter]: ...


class CacheInvalidator(Protocol):
    def invalidate_by_doc(self, doc_id: str) -> int:
        """Drop cached answers that cite doc_id. Returns the number of entries removed."""
