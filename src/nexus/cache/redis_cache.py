"""Semantic cache on Redis Stack (RediSearch vector search). Start it with docker compose.

Each entry is a hash: vector (FLOAT32 bytes), answer, access_group (TAG), docs (TAG, one value
per source doc) and versions (JSON). The access-group filter runs inside the KNN query; expiry
is Redis' own key TTL.
"""

import json
import math
import re
import uuid
from array import array
from collections.abc import Sequence
from typing import Any

from nexus.cache.interfaces import VersionLookup
from nexus.cache.models import CacheHit


def _tag(value: str) -> str:
    """RediSearch TAG values: keep letters, digits and underscores only."""
    return re.sub(r"[^A-Za-z0-9_]", "_", value)


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class RedisSemanticCache:
    def __init__(
        self,
        versions: VersionLookup,
        *,
        url: str = "redis://localhost:6379",
        threshold: float = 0.92,
        dim: int = 256,
        index_name: str = "nexus_cache",
        prefix: str = "nexus:cache:",
        knn: int = 5,
    ) -> None:
        try:
            import redis
        except ImportError as exc:
            raise RuntimeError('redis missing: pip install -e ".[redis]"') from exc
        self._redis = redis.Redis.from_url(url)
        self.versions = versions
        self.threshold = threshold
        self.dim = dim
        self.index_name = index_name
        self.prefix = prefix
        self.knn = knn
        self._ensure_index()

    def _ensure_index(self) -> None:
        from redis.commands.search.field import TagField, VectorField
        from redis.commands.search.index_definition import IndexDefinition, IndexType
        from redis.exceptions import ResponseError

        try:
            self._redis.ft(self.index_name).create_index(
                [
                    TagField("access_group"),
                    TagField("docs"),
                    VectorField(
                        "vector",
                        "FLAT",
                        {"TYPE": "FLOAT32", "DIM": self.dim, "DISTANCE_METRIC": "COSINE"},
                    ),
                ],
                definition=IndexDefinition(prefix=[self.prefix], index_type=IndexType.HASH),
            )
        except ResponseError as exc:
            if "already exists" not in str(exc).lower():
                raise

    def clear(self) -> None:
        """Drop all entries (used by tests)."""
        self._redis.ft(self.index_name).dropindex(delete_documents=True)
        self._ensure_index()

    def _blob(self, vector: Sequence[float]) -> bytes | None:
        norm = math.sqrt(sum(x * x for x in vector))
        if not norm or len(vector) != self.dim:
            return None
        return array("f", (x / norm for x in vector)).tobytes()

    def lookup(self, question_vector: Sequence[float], access_group: str) -> CacheHit | None:
        from redis.commands.search.query import Query

        blob = self._blob(question_vector)
        if blob is None:
            return None
        query = (
            Query(
                f"(@access_group:{{{_tag(access_group)}}})=>[KNN {self.knn} @vector $vec AS dist]"
            )
            .sort_by("dist")
            .return_fields("answer", "dist", "versions")
            .dialect(2)
        )
        result = self._redis.ft(self.index_name).search(query, query_params={"vec": blob})
        for doc in result.docs:  # nearest first
            similarity = 1.0 - float(doc.dist)
            if similarity < self.threshold:
                return None
            versions: dict[str, int] = json.loads(_text(doc.versions))
            if all(self.versions(d) == v for d, v in versions.items()):
                return CacheHit(_text(doc.answer), similarity, _text(doc.id), tuple(versions))
        return None

    def store(
        self,
        question_vector: Sequence[float],
        answer: str,
        access_group: str,
        source_doc_ids: Sequence[str],
        ttl: float,
    ) -> bool:
        blob = self._blob(question_vector)
        versions = {d: self.versions(d) for d in source_doc_ids}
        if blob is None or any(v is None for v in versions.values()):
            return False
        key = f"{self.prefix}{uuid.uuid4().hex}"
        self._redis.hset(
            key,
            mapping={
                "vector": blob,
                "answer": answer,
                "access_group": _tag(access_group),
                "docs": ",".join(_tag(d) for d in versions),
                "versions": json.dumps(versions),
            },
        )
        self._redis.pexpire(key, max(1, int(ttl * 1000)))
        return True

    def invalidate_by_doc(self, doc_id: str) -> int:
        from redis.commands.search.query import Query

        removed = 0
        query = Query(f"@docs:{{{_tag(doc_id)}}}").no_content().paging(0, 500).dialect(2)
        while keys := [d.id for d in self._redis.ft(self.index_name).search(query).docs]:
            removed += self._redis.delete(*keys)
        return removed
