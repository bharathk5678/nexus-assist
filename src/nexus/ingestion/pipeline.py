"""Wires the in-memory components and worker together."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from nexus.cache.factory import make_cache
from nexus.cache.guarded import GuardedCache
from nexus.cache.interfaces import VersionLookup
from nexus.ingestion.embedders import make_embedder
from nexus.ingestion.interfaces import Embedder, KeywordIndex, VectorIndex
from nexus.ingestion.parse_gate import load_register
from nexus.ingestion.queue import InMemoryJobQueue
from nexus.ingestion.stores import InMemoryDocumentStore, InMemoryKeywordIndex, InMemoryVectorIndex
from nexus.ingestion.worker import IngestionWorker
from nexus.settings import Settings


@dataclass
class Components:
    worker: IngestionWorker
    queue: InMemoryJobQueue
    vectors: VectorIndex
    keywords: KeywordIndex
    docs: InMemoryDocumentStore
    cache: GuardedCache


def build_components(
    settings: Settings,
    *,
    sleep: Callable[[float], None] = time.sleep,
    embedder: Embedder | None = None,
    vectors: VectorIndex | None = None,
    keywords: KeywordIndex | None = None,
    cache_factory: Callable[[VersionLookup], GuardedCache] | None = None,
) -> Components:
    queue = InMemoryJobQueue()
    vectors = vectors or InMemoryVectorIndex()
    keywords = keywords or InMemoryKeywordIndex()
    docs = InMemoryDocumentStore()
    cache = (cache_factory or (lambda versions: make_cache(settings, versions)))(docs.live_version)
    worker = IngestionWorker(
        queue=queue,
        embedder=embedder
        or make_embedder(
            settings.embedder_backend,
            model=settings.openai_embedding_model,
            dimensions=settings.openai_embedding_dimensions,
        ),
        vectors=vectors,
        keywords=keywords,
        docs=docs,
        invalidator=cache,
        register=load_register(settings.data_dir / "register.json"),
        sleep=sleep,
        max_attempts=settings.ingest_max_attempts,
        base_delay_s=settings.ingest_retry_base_delay_s,
    )
    return Components(worker, queue, vectors, keywords, docs, cache)
