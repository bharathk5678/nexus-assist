import json

import pytest

from nexus.ingestion.models import Chunk, Hit
from nexus.ingestion.stores import InMemoryKeywordIndex, InMemoryVectorIndex
from nexus.retrieval.access import allowed_groups
from nexus.retrieval.fusion import reciprocal_rank_fusion
from nexus.retrieval.reranker import LexicalOverlapReranker, make_reranker
from nexus.retrieval.retriever import HybridRetriever
from tests.conftest import DATA, ingest_policies

GROUPS = ("retail", "underwriting", "compliance")
GOLDEN = [
    g
    for g in (
        json.loads(ln) for ln in (DATA / "golden_set_v1.jsonl").read_text().splitlines() if ln
    )
    if g.get("answerable", True)
]


def retriever_for(parts, **kw) -> HybridRetriever:
    return HybridRetriever(
        embedder=parts.worker.embedder,
        vectors=kw.pop("vectors", parts.vectors),
        keywords=kw.pop("keywords", parts.keywords),
        docs=parts.docs,
        reranker=LexicalOverlapReranker(),
        **kw,
    )


def chunk(cid: str, group: str = "retail") -> Chunk:
    return Chunk(cid, "D-1", 1, group, "p", cid, f"text {cid}")


# ---- access ---------------------------------------------------------------------------------


def test_access_matrix() -> None:
    assert allowed_groups("retail") == {"retail"}
    assert allowed_groups("underwriting") == {"retail", "underwriting"}
    assert allowed_groups("compliance") == {"retail", "compliance"}
    with pytest.raises(ValueError):
        allowed_groups("admin")


class SpyVector(InMemoryVectorIndex):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[frozenset[str] | None, list[Hit]]] = []

    def search(self, vector, k, access_groups=None, where=None):
        hits = super().search(vector, k, access_groups, where)
        self.calls.append((access_groups, hits))
        return hits


class SpyKeyword(InMemoryKeywordIndex):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[frozenset[str] | None, list[Hit]]] = []

    def search(self, query, k, access_groups=None, where=None):
        hits = super().search(query, k, access_groups, where)
        self.calls.append((access_groups, hits))
        return hits


def test_no_chunk_from_a_higher_group_leaks_to_a_lower_group(rig) -> None:
    spy_v, spy_k = SpyVector(), SpyKeyword()
    parts = ingest_policies(rig(vectors=spy_v, keywords=spy_k))
    retriever = retriever_for(parts, vectors=spy_v, keywords=spy_k)
    # Every golden question plus questions aimed squarely at restricted documents.
    questions = [g["question"] for g in GOLDEN] + [
        "HL-204 underwriting exception debt-to-income 50 percent",
        "fair lending review approval-rate gap 10 percentage points",
        "CM-320 senior underwriter sign-off",
    ]
    for group in GROUPS:
        allowed = allowed_groups(group)
        for q in questions:
            results = retriever.retrieve(q, group)
            assert len(results) == 5
            assert {r.access_group for r in results} <= allowed
    retail = [r for q in questions for r in retriever.retrieve(q, "retail")]
    assert {r.doc_id for r in retail}.isdisjoint({"HL-204", "CM-320"})
    # The filter is applied inside both searches: every call carried a group set, and
    # nothing either index returned falls outside it.
    assert spy_v.calls and spy_k.calls
    for groups, hits in spy_v.calls + spy_k.calls:
        assert groups in {allowed_groups(g) for g in GROUPS}
        assert all(h.chunk.access_group in groups for h in hits)


def test_higher_groups_reach_their_own_documents(ingested) -> None:
    retriever = retriever_for(ingested)
    uw = retriever.retrieve(
        "When can an underwriter approve a debt-to-income ratio of 50 percent?", "underwriting"
    )
    assert (uw[0].doc_id, uw[0].clause_no, uw[0].access_group) == ("HL-204", "2.1", "underwriting")
    co = retriever.retrieve("When is a fair lending review triggered?", "compliance")
    assert (co[0].doc_id, co[0].clause_no) == ("CM-320", "2.1")
    # The same questions from a lower group return nothing from those documents.
    assert "HL-204" not in {
        r.doc_id for r in retriever.retrieve("underwriter debt-to-income 50 percent", "retail")
    }
    assert "CM-320" not in {
        r.doc_id for r in retriever.retrieve("fair lending review", "underwriting")
    }


# ---- BM25 vs vector -------------------------------------------------------------------------


class BlindVector(InMemoryVectorIndex):
    """Simulates a vector search that misses a document entirely."""

    def search(self, vector, k, access_groups=None, where=None):
        hits = super().search(vector, k + 100, access_groups, where)
        return [h for h in hits if h.chunk.doc_id != "HL-204"][:k]


def test_exact_term_is_found_by_bm25_when_vector_search_misses(rig) -> None:
    blind = BlindVector()
    parts = ingest_policies(rig(vectors=blind))
    retriever = retriever_for(parts, vectors=blind)
    results = retriever.retrieve("HL-204", "underwriting")
    assert {r.doc_id for r in results} == {"HL-204"}
    assert all(r.vector_rank is None and r.keyword_rank is not None for r in results)
    # A retail asker naming the same document finds nothing from it.
    assert "HL-204" not in {r.doc_id for r in retriever.retrieve("HL-204", "retail")}


# ---- fusion ---------------------------------------------------------------------------------


def test_rrf_scores_follow_the_formula() -> None:
    a, b = chunk("a"), chunk("b")
    fused = {
        f.chunk.chunk_id: f
        for f in reciprocal_rank_fusion([Hit(a, 0.9), Hit(b, 0.5)], [Hit(b, 7.0)])
    }
    assert fused["a"].rrf_score == pytest.approx(1 / 61)
    assert fused["b"].rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert (fused["b"].vector_rank, fused["b"].keyword_rank) == (2, 1)
    assert (fused["a"].keyword_rank, fused["a"].keyword_score) == (None, None)


def test_rrf_ranks_chunk_found_by_both_above_chunk_found_by_one() -> None:
    both, only_vec, only_kw = chunk("both"), chunk("only_vec"), chunk("only_kw")
    # The single-list chunks are rank 1 in their list; "both" is rank 2 in each.
    fused = reciprocal_rank_fusion(
        [Hit(only_vec, 1.0), Hit(both, 0.5)], [Hit(only_kw, 9.0), Hit(both, 4.0)]
    )
    assert fused[0].chunk.chunk_id == "both"
    assert {f.chunk.chunk_id for f in fused[1:]} == {"only_vec", "only_kw"}


# ---- results --------------------------------------------------------------------------------


def test_returns_top_five_with_parent_ids_scores_and_metadata(ingested) -> None:
    results = retriever_for(ingested).retrieve("minimum credit score conforming loan", "retail")
    assert len(results) == 5
    top = results[0]
    assert (top.doc_id, top.clause_no, top.access_group) == ("HL-101", "2.1", "retail")
    assert top.parent is not None and top.parent.parent_id == top.chunk.parent_id
    assert "2.1" in top.parent.text and "2.2" in top.parent.text  # the whole section
    assert top.rerank_score >= results[1].rerank_score
    assert top.rrf_score > 0 and top.keyword_score is not None


def test_lexical_reranker_prefers_the_matching_clause() -> None:
    good = Chunk(
        "g",
        "AL-210",
        1,
        "retail",
        "p",
        "2.1",
        "The maximum term for a new vehicle loan is 72 months.",
    )
    bad = Chunk(
        "b",
        "AL-225",
        1,
        "retail",
        "p",
        "2.3",
        "The origination fee for a used vehicle loan is 1.5 percent.",
    )
    scores = LexicalOverlapReranker().score("maximum term new vehicle loan", [bad, good])
    assert scores[1] > scores[0]
    assert LexicalOverlapReranker().score("", [good]) == [0.0]


def test_default_reranker_is_lexical() -> None:
    assert isinstance(make_reranker("lexical"), LexicalOverlapReranker)


def test_retrieval_steps_emit_spans(ingested, spans) -> None:
    retriever_for(ingested).retrieve("minimum credit score conforming loan", "retail")
    names = {s.name for s in spans.get_finished_spans()}
    assert names >= {
        "retrieval.hybrid", "retrieval.vector_search", "retrieval.keyword_search",
        "retrieval.fusion", "retrieval.rerank", "retrieval.attach_parents",
    }  # fmt: skip
    by_name = {s.name: s for s in spans.get_finished_spans()}
    root = by_name["retrieval.hybrid"].context.span_id
    assert by_name["retrieval.vector_search"].parent.span_id == root  # nested despite threads
    assert by_name["retrieval.keyword_search"].parent.span_id == root
