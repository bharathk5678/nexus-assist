"""Build the configured cache."""

from nexus.cache.guarded import GuardedCache
from nexus.cache.interfaces import Cache, VersionLookup
from nexus.cache.memory import InMemorySemanticCache
from nexus.settings import Settings


def make_cache(settings: Settings, versions: VersionLookup) -> GuardedCache:
    backend: Cache
    if settings.cache_backend == "redis":
        from nexus.cache.redis_cache import RedisSemanticCache

        backend = RedisSemanticCache(
            versions, url=settings.redis_url, threshold=settings.cache_similarity_threshold
        )
    else:
        backend = InMemorySemanticCache(versions, threshold=settings.cache_similarity_threshold)
    return GuardedCache(backend, default_ttl_s=settings.cache_ttl_s)
