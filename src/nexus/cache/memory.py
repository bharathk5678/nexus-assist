"""In-memory semantic cache using cosine similarity."""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import count

from nexus.cache.interfaces import VersionLookup
from nexus.cache.models import CacheHit


@dataclass
class _Entry:
    entry_id: str
    vector: list[float]  # L2-normalised
    answer: str
    access_group: str
    versions: dict[str, int]  # doc_id -> version the answer was built from
    expires_at: float


def _normalise(vector: Sequence[float]) -> list[float] | None:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else None


class InMemorySemanticCache:
    def __init__(
        self,
        versions: VersionLookup,
        threshold: float = 0.92,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.versions = versions
        self.threshold = threshold
        self._clock = clock
        self._entries: dict[str, _Entry] = {}
        self._ids = count(1)

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, question_vector: Sequence[float], access_group: str) -> CacheHit | None:
        query = _normalise(question_vector)
        if query is None:
            return None
        now = self._clock()
        best: tuple[float, _Entry] | None = None
        for entry in list(self._entries.values()):
            if entry.expires_at <= now or not self._current(entry):
                del self._entries[entry.entry_id]  # expired or built from a replaced version
                continue
            if entry.access_group != access_group:
                continue
            similarity = sum(a * b for a, b in zip(query, entry.vector, strict=True))
            if similarity >= self.threshold and (best is None or similarity > best[0]):
                best = (similarity, entry)
        if best is None:
            return None
        similarity, entry = best
        return CacheHit(entry.answer, similarity, entry.entry_id, tuple(entry.versions))

    def store(
        self,
        question_vector: Sequence[float],
        answer: str,
        access_group: str,
        source_doc_ids: Sequence[str],
        ttl: float,
    ) -> bool:
        vector = _normalise(question_vector)
        versions = {d: self.versions(d) for d in source_doc_ids}
        if vector is None or any(v is None for v in versions.values()):
            return False
        entry_id = f"mem-{next(self._ids)}"
        self._entries[entry_id] = _Entry(
            entry_id,
            vector,
            answer,
            access_group,
            {d: v for d, v in versions.items() if v is not None},
            self._clock() + ttl,
        )
        return True

    def invalidate_by_doc(self, doc_id: str) -> int:
        doomed = [e.entry_id for e in self._entries.values() if doc_id in e.versions]
        for entry_id in doomed:
            del self._entries[entry_id]
        return len(doomed)

    def _current(self, entry: _Entry) -> bool:
        return all(self.versions(d) == v for d, v in entry.versions.items())
