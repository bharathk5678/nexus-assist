import json
import math
import os
import uuid
from collections.abc import Callable, Iterator

import pytest

from nexus.cache.factory import make_cache
from nexus.cache.guarded import GuardedCache
from nexus.cache.guards import contains_personal_identifier
from nexus.cache.interfaces import Cache
from nexus.cache.memory import InMemorySemanticCache
from nexus.ingestion.embedders import HashingEmbedder
from nexus.settings import Settings
from tests.conftest import DATA, ingest_policies, make_job

DIM = 4
REDIS_URL = os.environ.get("NEXUS_REDIS_URL", "redis://localhost:6379")
PAIRS = json.loads((DATA / "cache_pairs.json").read_text(encoding="utf-8"))
EMB = HashingEmbedder()


def angle(degrees: float) -> list[float]:
    """Unit vector; cosine similarity of two of these is cos(difference of angles)."""
    r = math.radians(degrees)
    return [math.cos(r), math.sin(r), 0.0, 0.0]


def vec(text: str) -> list[float]:
    return EMB.embed([text])[0]


# ---- backend contract: runs on memory always, on Redis Stack when one is reachable --------------

BackendFactory = Callable[[dict[str, int]], Cache]


@pytest.fixture(params=["memory", "redis"])
def make_backend(request: pytest.FixtureRequest) -> Iterator[BackendFactory]:
    if request.param == "memory":
        yield lambda versions: InMemorySemanticCache(versions.get, threshold=0.92)
        return
    try:
        import redis

        client = redis.Redis.from_url(REDIS_URL)
        client.ping()
        client.ft("probe").info  # noqa: B018  (RediSearch client available)
        modules = {m[b"name"].lower() for m in client.module_list()}
        assert b"search" in modules or b"searchlight" in modules
    except Exception:
        pytest.skip(f"no Redis Stack at {REDIS_URL} (docker compose up -d redis)")
    from nexus.cache.redis_cache import RedisSemanticCache

    created: list[RedisSemanticCache] = []

    def build(versions: dict[str, int]) -> Cache:
        tag = uuid.uuid4().hex[:8]
        cache = RedisSemanticCache(
            versions.get, url=REDIS_URL, dim=DIM, index_name=f"t_{tag}", prefix=f"t:{tag}:"
        )
        created.append(cache)
        return cache

    yield build
    for cache in created:
        cache._redis.ft(cache.index_name).dropindex(delete_documents=True)


def test_hit_requires_same_group_and_threshold(make_backend: BackendFactory) -> None:
    cache = make_backend({"HL-101": 1})
    assert cache.store(angle(0), "620", "retail", ["HL-101"], ttl=60)
    hit = cache.lookup(angle(20), "retail")  # cos 20deg = 0.94
    assert (
        hit is not None and hit.answer == "620" and hit.similarity == pytest.approx(0.94, abs=0.01)
    )
    assert cache.lookup(angle(26), "retail") is None  # cos 26deg = 0.90 < 0.92
    assert cache.lookup(angle(0), "underwriting") is None  # same vector, different group
    assert cache.lookup(angle(0), "compliance") is None


def test_best_match_wins(make_backend: BackendFactory) -> None:
    cache = make_backend({"D": 1})
    cache.store(angle(10), "near", "retail", ["D"], ttl=60)
    cache.store(angle(-18), "far", "retail", ["D"], ttl=60)
    hit = cache.lookup(angle(5), "retail")
    assert hit is not None and hit.answer == "near"


def test_hit_requires_every_source_doc_at_its_cached_version(make_backend: BackendFactory) -> None:
    versions = {"HL-101": 1, "HL-118": 1}
    cache = make_backend(versions)
    cache.store(angle(0), "answer", "retail", ["HL-101", "HL-118"], ttl=60)
    assert cache.lookup(angle(0), "retail") is not None
    versions["HL-118"] = 2  # one of the two sources moves on; nobody invalidated the cache
    assert cache.lookup(angle(0), "retail") is None


def test_store_refuses_unknown_documents(make_backend: BackendFactory) -> None:
    assert not make_backend({}).store(angle(0), "x", "retail", ["GHOST"], ttl=60)


def test_invalidate_by_doc_removes_only_entries_built_from_it(make_backend: BackendFactory) -> None:
    cache = make_backend({"HL-101": 1, "AL-210": 1, "HL-118": 1})
    cache.store(angle(0), "a", "retail", ["HL-101"], ttl=60)
    cache.store(angle(90), "b", "retail", ["HL-101", "HL-118"], ttl=60)
    cache.store(angle(45), "c", "retail", ["AL-210"], ttl=60)
    assert cache.invalidate_by_doc("HL-101") == 2
    assert cache.lookup(angle(0), "retail") is None
    assert cache.lookup(angle(90), "retail") is None
    assert cache.lookup(angle(45), "retail") is not None
    assert cache.invalidate_by_doc("HL-101") == 0


def test_entries_expire_after_ttl() -> None:
    now = [1000.0]
    cache = InMemorySemanticCache({"D": 1}.get, clock=lambda: now[0])
    cache.store(angle(0), "x", "retail", ["D"], ttl=30)
    now[0] += 29
    assert cache.lookup(angle(0), "retail") is not None
    now[0] += 2
    assert cache.lookup(angle(0), "retail") is None and len(cache) == 0


# ---- the guarded cache the pipeline uses ---------------------------------------------------------


def guarded(versions: dict[str, int] | None = None) -> GuardedCache:
    return GuardedCache(InMemorySemanticCache((versions or {"HL-101": 1}).get))


def test_paraphrase_hits_within_the_same_group() -> None:
    cache = guarded()
    original = "What is the minimum credit score required for a conforming mortgage loan?"
    paraphrase = "What is the minimum credit score required for a conforming mortgage?"
    assert cache.store(original, vec(original), "620", "retail", ["HL-101"])
    hit = cache.lookup(paraphrase, vec(paraphrase), "retail")
    assert hit is not None and hit.answer == "620" and hit.similarity >= 0.92


def test_same_question_from_another_group_misses() -> None:
    cache = guarded()
    q = "What is the minimum credit score for a conforming mortgage?"
    cache.store(q, vec(q), "620", "retail", ["HL-101"])
    assert cache.lookup(q, vec(q), "retail") is not None
    assert cache.lookup(q, vec(q), "underwriting") is None
    assert cache.lookup(q, vec(q), "compliance") is None


@pytest.mark.parametrize("kind", ["refusal", "clarification", "error", "degraded"])
def test_only_real_answers_are_stored(kind: str) -> None:
    cache = guarded()
    q = "What is the minimum credit score for a conforming mortgage?"
    assert not cache.store(q, vec(q), "I can't help with that.", "retail", ["HL-101"], kind=kind)  # type: ignore[arg-type]
    assert len(cache.backend) == 0  # type: ignore[arg-type]
    assert cache.lookup(q, vec(q), "retail") is None
    assert cache.store(q, vec(q), "620", "retail", ["HL-101"], kind="answer")


def test_answers_without_sources_or_text_are_not_stored() -> None:
    cache = guarded()
    q = "What is the minimum credit score?"
    assert not cache.store(q, vec(q), "620", "retail", [])
    assert not cache.store(q, vec(q), "  ", "retail", ["HL-101"])


PII = [
    "My customer's SSN is 123-45-6789, what is the minimum credit score?",
    "Customer 123456789 wants to know the rate lock period",
    "Look up account number 44001234 for the term limit",
    "acct: 12345678901234 fee question",
    "Card 4111 1111 1111 1111 on file, what is the origination fee?",
]
NOT_PII = [
    "What is the appraisal fee for a 750,000 dollar loan?",
    "Does HL-204 apply from 2026-01-01?",
    "Is 100,000 miles the mileage cap?",
    "What is 0.25 percent of the loan amount?",
    "Compare credit scores 620 640 680 across products",
]


@pytest.mark.parametrize("text", PII)
def test_personal_identifiers_are_detected(text: str) -> None:
    assert contains_personal_identifier(text)


@pytest.mark.parametrize("text", NOT_PII)
def test_ordinary_numbers_are_not_personal_identifiers(text: str) -> None:
    assert not contains_personal_identifier(text)


def test_questions_with_identifiers_skip_the_cache_entirely() -> None:
    cache = guarded()
    clean = "What is the minimum credit score?"
    cache.store(clean, vec(clean), "620", "retail", ["HL-101"])
    pii = "What is the minimum credit score? SSN 123-45-6789"
    assert cache.lookup(pii, vec(clean), "retail") is None  # would hit if it were allowed
    assert not cache.store(pii, vec(pii), "620", "retail", ["HL-101"])
    assert len(cache.backend) == 1  # type: ignore[arg-type]


def test_reingesting_hl101_v2_invalidates_its_cached_answers(rig) -> None:
    parts = ingest_policies(rig())
    cache = parts.cache
    q_hl, q_al = "minimum credit score conforming loan", "maximum term new vehicle loan"
    assert cache.store(q_hl, vec(q_hl), "620", "retail", ["HL-101"])
    assert cache.store(q_al, vec(q_al), "72 months", "retail", ["AL-210"])
    assert cache.lookup(q_hl, vec(q_hl), "retail") and cache.lookup(q_al, vec(q_al), "retail")

    parts.queue.enqueue(make_job(DATA / "policies_v2" / "HL-101.md"))
    parts.worker.run()

    assert cache.lookup(q_hl, vec(q_hl), "retail") is None  # built from HL-101 v1
    assert cache.lookup(q_al, vec(q_al), "retail") is not None  # unrelated, untouched
    assert len(cache.backend) == 1  # type: ignore[arg-type]
    assert cache.invalidated.count("HL-101") == 2  # once per version ingested
    # A fresh answer is cached against the new version.
    assert cache.store(q_hl, vec(q_hl), "640", "retail", ["HL-101"])
    hit = cache.lookup(q_hl, vec(q_hl), "retail")
    assert hit is not None and hit.answer == "640"


def test_threshold_comes_from_settings() -> None:
    assert Settings(_env_file=None).cache_similarity_threshold == 0.92
    cache = make_cache(Settings(_env_file=None, cache_similarity_threshold=0.5), {"D": 1}.get)
    assert cache.backend.threshold == 0.5  # type: ignore[attr-defined]
    assert cache.default_ttl_s == 3600.0


def test_wrong_hit_rate_on_near_miss_pairs() -> None:
    """Ten pairs that look alike but have different answers. Report: `make cache-check`."""
    pairs = PAIRS["near_misses"]
    assert len(pairs) == 10
    wrong = 0
    for p in pairs:
        cache = guarded({"D": 1})
        cache.backend.store(vec(p["a"]), "cached", "retail", ["D"], ttl=60)
        wrong += cache.backend.lookup(vec(p["b"]), "retail") is not None
    rate = wrong / len(pairs)
    print(f"wrong-hit rate at 0.92 (hashing embedder): {wrong}/{len(pairs)} = {rate:.0%}")
    assert rate <= 0.1


def test_cache_steps_emit_spans(spans) -> None:
    cache = guarded()
    q = "What is the minimum credit score?"
    cache.store(q, vec(q), "620", "retail", ["HL-101"])
    cache.lookup(q, vec(q), "retail")
    cache.lookup("SSN 123-45-6789", vec(q), "retail")
    cache.invalidate_by_doc("HL-101")
    finished = spans.get_finished_spans()
    assert {s.name for s in finished} == {"cache.store", "cache.lookup", "cache.invalidate_by_doc"}
    lookups = [s for s in finished if s.name == "cache.lookup"]
    assert [s.attributes.get("hit") for s in lookups] == [True, None]  # type: ignore[union-attr]
    assert lookups[1].attributes["skipped"] == "personal_identifier"  # type: ignore[index]
