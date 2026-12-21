"""Plain data types shared across the ingestion pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Clause:
    number: str  # e.g. "2.1"
    text: str


@dataclass(frozen=True)
class Section:
    number: int
    title: str
    clauses: tuple[Clause, ...]


@dataclass(frozen=True)
class ParsedDoc:
    doc_id: str
    title: str
    version: int
    access_group: str
    effective_date: str
    sections: tuple[Section, ...]
    status: str = "active"  # active or superseded
    state_scope: tuple[str, ...] = ()  # empty: national; otherwise the states it applies to

    @property
    def clause_count(self) -> int:
        return sum(len(s.clauses) for s in self.sections)


@dataclass(frozen=True)
class Parent:
    """A section, stored in the document store for context expansion."""

    parent_id: str
    doc_id: str
    version: int
    access_group: str
    section_no: int
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """A single clause, tagged for access control and versioning."""

    chunk_id: str
    doc_id: str
    version: int
    access_group: str
    parent_id: str
    clause_no: str
    text: str
    effective_date: str = ""
    status: str = "active"
    state_scope: tuple[str, ...] = ()


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Job:
    doc_id: str
    version: int
    path: Path
    attempts: int = 0

    @property
    def key(self) -> str:
        """Idempotency key: one logical job per document version."""
        return f"{self.doc_id}@v{self.version}"


@dataclass(frozen=True)
class DeadLetter:
    job: Job
    reason: str
