"""The Cache interface. In-memory and Redis implementations sit behind it."""

from collections.abc import Callable, Sequence
from typing import Protocol

from nexus.cache.models import CacheHit

# Returns the version of a document that is live right now, or None if it is unknown.
VersionLookup = Callable[[str], int | None]


class Cache(Protocol):
    def lookup(self, question_vector: Sequence[float], access_group: str) -> CacheHit | None:
        """Best entry in the same access group with similarity >= threshold, or None.

        An entry only counts if every source doc is still at the version it was built from.
        """

    def store(
        self,
        question_vector: Sequence[float],
        answer: str,
        access_group: str,
        source_doc_ids: Sequence[str],
        ttl: float,
    ) -> bool:
        """Cache an answer for `ttl` seconds. Returns False if it could not be stored
        (for example a source doc has no live version)."""

    def invalidate_by_doc(self, doc_id: str) -> int:
        """Remove every entry built from `doc_id`. Returns how many were removed."""
