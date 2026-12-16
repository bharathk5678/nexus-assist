"""PDF policy sources and the metadata filters: status, effective date, state, access group."""

import json
import re
from pathlib import Path

import pytest

from nexus.gateway.models import AskRequest
from nexus.ingestion.detect import detect_changes
from nexus.ingestion.models import Chunk
from nexus.ingestion.parser import ParseError, parse
from nexus.ingestion.scope import MetadataFilter
from nexus.ingestion.source import ACCESS_FILE, pdf_to_policy_text, read_policy_text
from nexus.orchestrator.nodes import cache_scope
from nexus.retrieval.reranker import LexicalOverlapReranker
from nexus.retrieval.retriever import HybridRetriever
from tests.conftest import DATA

BATCH = DATA / "policies" / "new docs" / "crestline_bank_policies_batch_1_to_3"
ACCESS = json.loads((BATCH / ACCESS_FILE).read_text(encoding="utf-8"))


def doc(doc_id: str):
    return parse(read_policy_text(BATCH / f"{doc_id}.pdf"))


# ---- PDF conversion --------------------------------------------------------------------------


def test_pdf_header_becomes_metadata() -> None:
    old, usda, national = doc("HL-301"), doc("HL-308"), doc("HL-302")
    assert (old.status, old.state_scope, old.effective_date) == ("superseded", (), "2025-03-01")
    assert usda.state_scope == ("NC", "SC", "VA", "GA")
    assert (national.status, national.state_scope) == ("active", ())
    assert usda.title == "USDA Rural Loan Rules" and usda.version == 1


def test_all_twenty_pdfs_parse_and_match_the_register() -> None:
    register = {
        e["doc_id"]: e["clause_count"]
        for e in json.loads((DATA / "register.json").read_text())["documents"]
    }
    pdfs = sorted(BATCH.glob("*.pdf"))
    assert len(pdfs) == 20
    for path in pdfs:
        parsed = doc(path.stem)
        assert parsed.doc_id == path.stem and parsed.clause_count == register[path.stem]
        assert parsed.clause_count >= 9


def test_noise_and_page_furniture_never_reach_clause_text() -> None:
    for path in BATCH.glob("*.pdf"):
        text = " ".join(c.text for s in doc(path.stem).sections for c in s.clauses)
        assert "[NOISE]" not in text and not re.search(r"\bPage \d\b", text)


def test_sub_clauses_stay_inside_their_clause() -> None:
    clauses = {c.number: c.text for s in doc("HL-312").sections for c in s.clauses}
    assert "1.1(c)(i)" in clauses["1.1"] and "1.1(a)" not in clauses  # not clauses of their own


def test_a_number_at_the_start_of_a_wrapped_line_is_not_a_new_clause() -> None:
    # HL-312 has a table line beginning "0.250": it must not become clause 0.250.
    assert "0.250" not in {c.number for s in doc("HL-312").sections for c in s.clauses}


def test_pdf_without_an_access_group_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "HL-301.pdf").write_bytes((BATCH / "HL-301.pdf").read_bytes())
    with pytest.raises(ParseError, match=ACCESS_FILE):
        pdf_to_policy_text(tmp_path / "HL-301.pdf")
    (tmp_path / ACCESS_FILE).write_text("{}")
    with pytest.raises(ParseError, match="HL-301"):
        pdf_to_policy_text(tmp_path / "HL-301.pdf")


def test_every_pdf_has_one_of_the_three_access_groups() -> None:
    assert set(ACCESS) == {p.stem for p in BATCH.glob("*.pdf")}
    assert set(ACCESS.values()) == {"retail", "underwriting", "compliance"}


def test_bad_status_and_state_codes_are_rejected() -> None:
    base = (
        "---\ndoc_id: X-1\ntitle: T\nversion: 1\naccess_group: retail\neffective_date: 2026-01-01\n"
    )
    body = "---\n\n## 1. S\n1.1 Text.\n"
    with pytest.raises(ParseError, match="status"):
        parse(base + "status: draft\n" + body)
    with pytest.raises(ParseError, match="state"):
        parse(base + "state_scope: north carolina\n" + body)
    assert parse(base + "status: active\nstate_scope: NC, TX\n" + body).state_scope == ("NC", "TX")


# ---- the filter itself -----------------------------------------------------------------------


def chunk(**kw) -> Chunk:
    return Chunk("c", "D-1", 1, "retail", "p", "1.1", "text", **kw)


def test_filter_rules() -> None:
    assert MetadataFilter().allows(chunk())
    assert not MetadataFilter().allows(chunk(status="superseded"))
    assert MetadataFilter(include_superseded=True).allows(chunk(status="superseded"))
    future = chunk(effective_date="2026-04-01")
    assert not MetadataFilter(as_of="2026-03-31").allows(future)
    assert MetadataFilter(as_of="2026-04-01").allows(future)
    assert MetadataFilter().allows(future)  # no as_of: the date check is off
    scoped = chunk(state_scope=("NC", "TX"))
    assert MetadataFilter(state="NC").allows(scoped)
    assert not MetadataFilter(state="SC").allows(scoped)
    assert not MetadataFilter().allows(scoped)  # no state given: national documents only
    assert MetadataFilter(state="SC").allows(chunk())  # national applies everywhere


# ---- end to end through the indexes ----------------------------------------------------------


@pytest.fixture
def retriever(rig) -> HybridRetriever:
    parts = rig()
    for folder in (DATA / "policies", BATCH):
        for job in detect_changes(folder):
            parts.queue.enqueue(job)
    parts.worker.run()
    assert parts.queue.dead_letters() == []
    return HybridRetriever(
        embedder=parts.worker.embedder,
        vectors=parts.vectors,
        keywords=parts.keywords,
        docs=parts.docs,
        reranker=LexicalOverlapReranker(),
        candidates=20,
        top_k=5,
    )


def docs_for(r: HybridRetriever, question: str, group: str, where: MetadataFilter) -> set[str]:
    return {c.doc_id for c in r.retrieve(question, group, where=where)}


def test_superseded_documents_are_never_retrieved(retriever) -> None:
    q = "HL-301 conforming purchase loan limits and property types"
    assert "HL-301" not in docs_for(retriever, q, "retail", MetadataFilter())
    assert "HL-301" in docs_for(retriever, q, "retail", MetadataFilter(include_superseded=True))
    q2 = "HL-311 standard rate lock periods and pricing"
    assert "HL-311" not in docs_for(retriever, q2, "retail", MetadataFilter())


def test_leaving_the_filter_out_still_hides_superseded_and_state_scoped(retriever) -> None:
    got = {c.doc_id for c in retriever.retrieve("HL-301 conforming purchase loan limits", "retail")}
    assert "HL-301" not in got
    got = {
        c.doc_id for c in retriever.retrieve("USDA rural loan household income HL-308", "retail")
    }
    assert "HL-308" not in got


def test_state_scoped_documents_follow_the_askers_state(retriever) -> None:
    q = "USDA rural loan household income eligibility HL-308"
    assert "HL-308" in docs_for(retriever, q, "retail", MetadataFilter(state="NC"))
    assert "HL-308" not in docs_for(retriever, q, "retail", MetadataFilter(state="TX"))
    assert "HL-308" not in docs_for(retriever, q, "retail", MetadataFilter())


def test_documents_not_yet_effective_are_hidden(retriever) -> None:
    q = "HL-318 construction to permanent loan"
    nc = {"state": "NC"}
    assert "HL-318" not in docs_for(
        retriever, q, "retail", MetadataFilter(as_of="2026-03-31", **nc)
    )
    assert "HL-318" in docs_for(retriever, q, "retail", MetadataFilter(as_of="2026-04-01", **nc))


def test_access_groups_still_apply_on_top_of_metadata(retriever) -> None:
    where = MetadataFilter(as_of="2026-12-11")
    q = "HL-304 jumbo reserves and exceptions"
    assert "HL-304" not in docs_for(retriever, q, "retail", where)
    assert "HL-304" in docs_for(retriever, q, "underwriting", where)
    assert "HL-304" not in docs_for(retriever, q, "compliance", where)
    q2 = "HL-314 mortgage insurance cancellation HL-313 escrow"
    assert docs_for(retriever, q2, "compliance", where) & {"HL-313", "HL-314"}
    assert not docs_for(retriever, q2, "retail", where) & {"HL-313", "HL-314"}


# ---- gateway and cache -----------------------------------------------------------------------


def test_state_in_the_request_is_a_two_letter_code() -> None:
    assert AskRequest(question="q", session_id="s", state="NC").state == "NC"
    assert AskRequest(question="q", session_id="s").state is None
    for bad in ("nc", "North Carolina", "N", "NCC"):
        with pytest.raises(ValueError):
            AskRequest(question="q", session_id="s", state=bad)


def test_cache_is_not_shared_across_states() -> None:
    assert cache_scope({"access_group": "retail", "state": "NC"}) == "retail:NC"  # type: ignore[typeddict-item]
    assert cache_scope({"access_group": "retail", "state": None}) == "retail:national"  # type: ignore[typeddict-item]
    assert cache_scope({"access_group": "retail"}) == "retail:national"  # type: ignore[typeddict-item]


@pytest.mark.parametrize(
    "question",
    [
        "What are the standard rate lock periods and fees?",
        "How long can a HELOC draw period last?",
        "Do USDA loans have an income limit?",
        "When does PMI cancel?",
    ],
)
def test_questions_about_the_new_products_are_on_topic(question: str) -> None:
    from nexus.guardrails.topic import is_lending_topic

    assert is_lending_topic(question)
