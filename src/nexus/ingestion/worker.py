"""The ingestion worker: runs one job through every step, with retries and a DLQ."""

import time
from collections.abc import Callable
from dataclasses import replace

from nexus.ingestion.chunker import chunk
from nexus.ingestion.interfaces import (
    CacheInvalidator,
    DocumentStore,
    Embedder,
    JobQueue,
    KeywordIndex,
    VectorIndex,
)
from nexus.ingestion.models import Job
from nexus.ingestion.parse_gate import ParseGateError, Register, check
from nexus.ingestion.parser import ParseError, parse
from nexus.ingestion.source import read_policy_text
from nexus.ingestion.tagger import tag
from nexus.observability.tracing import step


class IngestionWorker:
    def __init__(
        self,
        *,
        queue: JobQueue,
        embedder: Embedder,
        vectors: VectorIndex,
        keywords: KeywordIndex,
        docs: DocumentStore,
        invalidator: CacheInvalidator,
        register: Register,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 3,
        base_delay_s: float = 0.5,
    ) -> None:
        self.queue = queue
        self.embedder = embedder
        self.vectors = vectors
        self.keywords = keywords
        self.docs = docs
        self.invalidator = invalidator
        self.register = register
        self.sleep = sleep
        self.max_attempts = max_attempts
        self.base_delay_s = base_delay_s

    def run(self) -> None:
        """Process jobs until the queue is empty."""
        while (job := self.queue.dequeue()) is not None:
            self._handle(job)

    def _handle(self, job: Job) -> None:
        try:
            self.process(job)
        except (ParseError, ParseGateError) as exc:  # bad input: retrying cannot help
            self._dead_letter(job, f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # transient: retry with exponential backoff
            attempts = job.attempts + 1
            if attempts >= self.max_attempts:
                self._dead_letter(job, f"{type(exc).__name__}: {exc} (after {attempts} attempts)")
            else:
                self.sleep(self.base_delay_s * 2**job.attempts)
                self.queue.enqueue(replace(job, attempts=attempts))

    def _dead_letter(self, job: Job, reason: str) -> None:
        with step("ingest.dead_letter", doc_id=job.doc_id, version=job.version):
            self.queue.dead_letter(job, reason)

    def process(self, job: Job) -> None:
        with step("ingest.job", doc_id=job.doc_id, version=job.version, attempt=job.attempts):
            if self.queue.is_done(job.key):
                return
            with step("ingest.parse", doc_id=job.doc_id):
                doc = parse(read_policy_text(job.path))
                if (doc.doc_id, doc.version) != (job.doc_id, job.version):
                    raise ParseError("document id or version differs from the job")
            with step("ingest.parse_gate", doc_id=doc.doc_id, clauses_found=doc.clause_count):
                check(doc, self.register)
            with step("ingest.chunk", doc_id=doc.doc_id):
                chunked = chunk(doc)
            with step("ingest.tag", doc_id=doc.doc_id):
                parents, chunks = tag(doc, chunked)
            with step("ingest.embed", doc_id=doc.doc_id, chunks=len(chunks)):
                vectors = self.embedder.embed([c.text for c in chunks])
            with step("ingest.index", doc_id=doc.doc_id, chunks=len(chunks)):
                self.docs.put_parents(parents)
                self.vectors.upsert(list(zip(chunks, vectors, strict=True)))
                self.keywords.upsert(chunks)
                # New version is fully indexed: drop older versions of this document.
                for store in (self.docs, self.vectors, self.keywords):
                    store.delete_doc(doc.doc_id, keep_version=doc.version)
            with step("ingest.invalidate_cache", doc_id=doc.doc_id):
                self.invalidator.invalidate_by_doc(doc.doc_id)
            with step("ingest.mark_done", doc_id=doc.doc_id):
                self.queue.mark_done(job)
