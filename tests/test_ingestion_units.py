import math

import pytest

from nexus.ingestion.chunker import chunk
from nexus.ingestion.embedders import HashingEmbedder
from nexus.ingestion.models import Job
from nexus.ingestion.parse_gate import ParseGateError, check, load_register
from nexus.ingestion.parser import ParseError, clean, parse
from nexus.ingestion.queue import InMemoryJobQueue
from nexus.ingestion.stores import InMemoryKeywordIndex, InMemoryVectorIndex
from nexus.ingestion.tagger import tag
from tests.conftest import DATA


def hl101():
    return parse((DATA / "policies" / "HL-101.md").read_text(encoding="utf-8"))


def test_parse_hl101() -> None:
    doc = hl101()
    assert (doc.doc_id, doc.version, doc.access_group) == ("HL-101", 1, "retail")
    assert [s.number for s in doc.sections] == [1, 2, 3]
    assert doc.clause_count == 10


def test_clean_normalises_line_endings_and_blank_runs() -> None:
    assert clean("a  \r\n\r\n\r\n\r\nb\r\n") == "a\n\nb\n"


def test_parse_wrapped_clause_and_errors() -> None:
    head = (
        "---\ndoc_id: X-1\ntitle: T\nversion: 1\naccess_group: retail\n"
        "effective_date: 2026-01-01\n---\n"
    )
    doc = parse(head + "## 1. S\n\n1.1 first part\nsecond part\n")
    assert doc.sections[0].clauses[0].text == "first part second part"
    with pytest.raises(ParseError):
        parse("no front matter")
    with pytest.raises(ParseError):
        parse(head + "## 1. S\n\n2.1 wrong section\n")


def test_parse_gate_tolerance() -> None:
    register = load_register(DATA / "register.json")
    doc = hl101()
    check(doc, register)  # exact match passes
    assert register[("HL-101", 2)] == 10
    with pytest.raises(ParseGateError):
        check(doc, {("HL-101", 1): 11})  # 1/11 = 9 percent
    with pytest.raises(ParseGateError):
        check(doc, {})  # unknown document


def test_chunker_and_tagger() -> None:
    doc = hl101()
    parents, chunks = tag(doc, chunk(doc))
    assert len(parents) == 3 and len(chunks) == 10
    assert {p.parent_id for p in parents} >= {c.parent_id for c in chunks}
    first = chunks[0]
    assert (first.doc_id, first.version, first.access_group, first.clause_no) == (
        "HL-101",
        1,
        "retail",
        "1.1",
    )
    assert first.parent_id == "HL-101@v1:s1"
    assert all("\n" not in c.text for c in chunks)  # single clauses


def test_hashing_embedder_is_deterministic_256d_unit_norm() -> None:
    e = HashingEmbedder()
    a, b = e.embed(["minimum credit score"]), e.embed(["minimum credit score"])
    assert a == b and len(a[0]) == 256 == e.dim
    assert math.isclose(sum(x * x for x in a[0]), 1.0)


def test_indexes_rank_and_filter_by_access_group() -> None:
    doc = hl101()
    _, chunks = tag(doc, chunk(doc))
    emb = HashingEmbedder()
    vec, kw = InMemoryVectorIndex(), InMemoryKeywordIndex()
    vec.upsert(list(zip(chunks, emb.embed([c.text for c in chunks]), strict=True)))
    kw.upsert(chunks)
    query = "minimum credit score for a conforming loan"
    assert "2.1" in [h.chunk.clause_no for h in vec.search(emb.embed([query])[0], 3)]
    assert kw.search("620", 3)[0].chunk.clause_no == "2.1"
    assert kw.search("620", 3, frozenset({"compliance"})) == []
    assert vec.search(emb.embed([query])[0], 3, frozenset({"underwriting"})) == []


def test_queue_idempotency_and_dlq(tmp_path) -> None:
    q = InMemoryJobQueue()
    job = Job("D-1", 1, tmp_path / "x.md")
    assert q.enqueue(job) and not q.enqueue(job)  # already pending
    assert q.dequeue() == job and q.dequeue() is None
    q.mark_done(job)
    assert not q.enqueue(job)  # already done
    q.dead_letter(Job("D-2", 1, tmp_path / "y.md"), "boom")
    assert [d.reason for d in q.dead_letters()] == ["boom"]
