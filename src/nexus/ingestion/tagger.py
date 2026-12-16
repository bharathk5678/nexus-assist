"""Tagging: attach access_group, doc_id, version, parent_id and clause_no to every chunk.

IDs are deterministic, so re-indexing the same doc_id + version overwrites instead of duplicating.
"""

from nexus.ingestion.chunker import Chunked
from nexus.ingestion.models import Chunk, Parent, ParsedDoc


def parent_id(doc_id: str, version: int, section_no: int) -> str:
    return f"{doc_id}@v{version}:s{section_no}"


def chunk_id(doc_id: str, version: int, clause_no: str) -> str:
    return f"{doc_id}@v{version}:c{clause_no}"


def tag(doc: ParsedDoc, chunked: Chunked) -> tuple[list[Parent], list[Chunk]]:
    parents = [
        Parent(
            parent_id=parent_id(doc.doc_id, doc.version, p.section_no),
            doc_id=doc.doc_id,
            version=doc.version,
            access_group=doc.access_group,
            section_no=p.section_no,
            title=p.title,
            text=p.text,
        )
        for p in chunked.parents
    ]
    chunks = [
        Chunk(
            chunk_id=chunk_id(doc.doc_id, doc.version, c.clause_no),
            doc_id=doc.doc_id,
            version=doc.version,
            access_group=doc.access_group,
            parent_id=parent_id(doc.doc_id, doc.version, c.section_no),
            clause_no=c.clause_no,
            text=c.text,
            effective_date=doc.effective_date,
            status=doc.status,
            state_scope=doc.state_scope,
        )
        for c in chunked.children
    ]
    return parents, chunks
