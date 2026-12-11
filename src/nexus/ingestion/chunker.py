"""Chunking: parent = section, child = single clause."""

from dataclasses import dataclass

from nexus.ingestion.models import ParsedDoc


@dataclass(frozen=True)
class ParentDraft:
    section_no: int
    title: str
    text: str


@dataclass(frozen=True)
class ChildDraft:
    section_no: int
    clause_no: str
    text: str


@dataclass(frozen=True)
class Chunked:
    parents: tuple[ParentDraft, ...]
    children: tuple[ChildDraft, ...]


def chunk(doc: ParsedDoc) -> Chunked:
    parents = tuple(
        ParentDraft(
            s.number, s.title, "\n".join([s.title, *(f"{c.number} {c.text}" for c in s.clauses)])
        )
        for s in doc.sections
    )
    children = tuple(
        ChildDraft(s.number, c.number, c.text) for s in doc.sections for c in s.clauses
    )
    return Chunked(parents, children)
