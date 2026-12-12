from nexus.ingestion.detect import detect_changes
from nexus.ingestion.parse_gate import load_register
from nexus.ingestion.stores import InMemoryKeywordIndex
from tests.conftest import DATA, make_job

# The main corpus only: documents directly under data/policies, not the extra PDF folders.
_MAIN = {p.stem for p in (DATA / "policies").glob("*.md")}
REGISTER = {k: v for k, v in load_register(DATA / "register.json").items() if k[0] in _MAIN}


def ingest_all(parts) -> None:
    for job in detect_changes(DATA / "policies"):
        parts.queue.enqueue(job)
    parts.worker.run()


def test_normal_ingestion(rig) -> None:
    parts = rig()
    ingest_all(parts)
    assert parts.queue.dead_letters() == []
    for (doc_id, version), clauses in REGISTER.items():
        if version == 1:
            assert parts.vectors.count(doc_id) == clauses
            assert parts.keywords.count(doc_id) == clauses
    assert parts.vectors.count() == parts.keywords.count() == 52
    assert parts.docs.count() == 18  # sections across the six documents
    assert sorted(parts.cache.invalidated) == sorted({d for d, _ in REGISTER})
    hit = parts.keywords.search("fair lending review approval-rate gap", 1)[0].chunk
    assert (hit.doc_id, hit.clause_no, hit.access_group) == ("CM-320", "2.1", "compliance")
    assert parts.docs.get(hit.parent_id).section_no == 2  # type: ignore[union-attr]


def test_corrupted_document_goes_to_dlq_and_old_version_stays_live(rig, tmp_path, delays) -> None:
    parts = rig()
    parts.queue.enqueue(make_job(DATA / "policies" / "HL-101.md"))
    parts.worker.run()
    live_before = parts.vectors.count("HL-101")

    lines = (DATA / "policies_v2" / "HL-101.md").read_text(encoding="utf-8").splitlines()
    corrupted = tmp_path / "HL-101.md"
    corrupted.write_text(
        "\n".join(ln for ln in lines if not ln.startswith(("2.4", "2.5", "2.6", "3.2")))
    )
    parts.queue.enqueue(make_job(corrupted))
    parts.worker.run()

    (dead,) = parts.queue.dead_letters()
    assert dead.job.key == "HL-101@v2" and "ParseGateError" in dead.reason
    assert delays == []  # bad input is not retried
    assert not parts.queue.is_done("HL-101@v2")
    assert parts.vectors.count("HL-101") == live_before == 10
    assert {h.chunk.version for h in parts.keywords.search("minimum credit score", 10)} == {1}
    assert parts.cache.invalidated == ["HL-101"]  # cache cleared only for v1


class CrashOnce(InMemoryKeywordIndex):
    """Fails on the first upsert, after the vector index has already been written."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def upsert(self, chunks) -> None:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("worker crashed")
        super().upsert(chunks)


def test_crashed_worker_is_retried_without_duplicates(rig, delays) -> None:
    parts = rig(keywords=CrashOnce())
    parts.queue.enqueue(make_job(DATA / "policies" / "HL-101.md"))
    parts.worker.run()
    assert delays == [0.5]  # one retry after the first backoff
    assert parts.queue.dead_letters() == [] and parts.queue.is_done("HL-101@v1")
    assert parts.vectors.count("HL-101") == parts.keywords.count("HL-101") == 10
    assert parts.docs.count("HL-101") == 3
    assert parts.cache.invalidated == ["HL-101"]
    assert not parts.queue.enqueue(make_job(DATA / "policies" / "HL-101.md"))  # idempotent


def test_exhausted_retries_dead_letter_with_exponential_backoff(rig, delays) -> None:
    class AlwaysCrash(InMemoryKeywordIndex):
        def upsert(self, chunks) -> None:
            raise RuntimeError("down")

    parts = rig(keywords=AlwaysCrash())
    parts.queue.enqueue(make_job(DATA / "policies" / "HL-101.md"))
    parts.worker.run()
    assert delays == [0.5, 1.0]  # third failure dead-letters instead of sleeping
    assert "after 3 attempts" in parts.queue.dead_letters()[0].reason


def test_reingesting_hl101_v2_replaces_v1(rig) -> None:
    parts = rig()
    parts.queue.enqueue(make_job(DATA / "policies" / "HL-101.md"))
    parts.worker.run()
    parts.queue.enqueue(make_job(DATA / "policies_v2" / "HL-101.md"))
    parts.worker.run()
    assert parts.queue.dead_letters() == []
    assert parts.vectors.count("HL-101") == parts.keywords.count("HL-101") == 10
    assert parts.docs.count("HL-101") == 3
    top = parts.keywords.search("minimum credit score conforming loan", 10)
    assert {h.chunk.version for h in top} == {2}
    assert "640" in parts.keywords.search("640", 1)[0].chunk.text
    assert parts.keywords.search("620", 5) == []
    assert parts.cache.invalidated == ["HL-101", "HL-101"]


def test_every_step_emits_a_span(rig, spans) -> None:
    parts = rig()
    parts.queue.enqueue(make_job(DATA / "policies" / "HL-101.md"))
    parts.worker.run()
    names = {s.name for s in spans.get_finished_spans()}
    assert names >= {
        "ingest.job", "ingest.parse", "ingest.parse_gate", "ingest.chunk", "ingest.tag",
        "ingest.embed", "ingest.index", "ingest.invalidate_cache", "ingest.mark_done",
    }  # fmt: skip
    for span in spans.get_finished_spans():
        assert all(isinstance(v, str | int | bool) for v in (span.attributes or {}).values())
