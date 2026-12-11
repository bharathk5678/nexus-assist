import json

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from nexus.ingestion.models import Chunk
from nexus.ingestion.pipeline import Components
from nexus.models import (
    NO_ANSWER_TEXT,
    Completion,
    LLMConfigError,
    ModelSet,
    make_models,
    register_backend,
)
from nexus.models.fake import FakeSmallModel, FakeStrongModel, parse_context
from nexus.quality import HANDOFF_MESSAGE, Cascade, CascadeResult, FaithfulnessGate
from nexus.quality.gate import numbers_in
from nexus.retrieval.models import RetrievedChunk
from nexus.retrieval.reranker import LexicalOverlapReranker
from nexus.retrieval.retriever import HybridRetriever
from nexus.routing.budget import ContextAssembler
from nexus.routing.router import Route, RuleRouter
from nexus.settings import Settings
from tests.conftest import DATA

GOLDEN = {
    r["id"]: r
    for r in (
        json.loads(ln) for ln in (DATA / "golden_set_v1.jsonl").read_text().splitlines() if ln
    )
}
SETTINGS = Settings()


class WrongModel:
    """Always fails the gate: cites a clause that was not retrieved."""

    name = "wrong-model"

    def generate(self, system: str, user: str, max_tokens: int) -> Completion:
        return Completion("The limit is 5 [HL-101 9.9].", self.name)


def make_chunk(doc: str, clause: str, text: str, score: float = 0.8) -> RetrievedChunk:
    chunk = Chunk(f"{doc}@v1:c{clause}", doc, 1, "retail", "p", clause, text)
    return RetrievedChunk(chunk, None, score, 0.0, 1, 1, 0.0, 0.0)


def answer_question(
    parts: Components, golden_id: str, models: ModelSet | None = None
) -> tuple[CascadeResult, InMemorySpanExporter | None]:
    record = GOLDEN[golden_id]
    retriever = HybridRetriever(
        embedder=parts.worker.embedder,
        vectors=parts.vectors,
        keywords=parts.keywords,
        docs=parts.docs,
        reranker=LexicalOverlapReranker(),
    )
    chunks = retriever.retrieve(record["question"], record["asker_group"])
    prompt = ContextAssembler().assemble(record["question"], chunks)
    route = RuleRouter.from_settings(SETTINGS).route(record["question"], prompt.chunks)
    cascade = Cascade(models or make_models(SETTINGS), FaithfulnessGate())
    return cascade.run(prompt.system, prompt.user, prompt.chunks, route), None


# ---- the four paths ------------------------------------------------------------------------


def test_small_passes(ingested: Components) -> None:
    result, _ = answer_question(ingested, "g01")
    assert result.kind == "answer"
    assert result.route.tier == "small"
    assert result.route.reason.startswith("strong_evidence")
    assert result.model == "fake-small"
    assert [a.gate.passed for a in result.attempts] == [True]
    assert not result.escalated
    assert "[HL-101 2.1]" in result.text or "[HL-101" in result.text


def test_small_fails_then_strong_passes(ingested: Components) -> None:
    result, _ = answer_question(ingested, "g13")  # two-part question: the small model slips
    assert result.route.tier == "small"
    assert result.kind == "answer"
    assert result.escalated
    assert [a.model for a in result.attempts] == ["fake-small", "fake-strong"]
    assert [a.gate.passed for a in result.attempts] == [False, True]
    assert result.attempts[0].gate.reasons[0].startswith("number_not_in_context:")
    assert result.model == "fake-strong"
    assert "9973" not in result.text


def test_both_fail_then_refuse_and_do_not_cache(ingested: Components) -> None:
    models = ModelSet(small=FakeSmallModel(), strong=WrongModel())
    result, _ = answer_question(ingested, "g13", models)
    assert result.kind == "refusal"
    assert result.text == HANDOFF_MESSAGE
    assert result.model is None
    assert result.chunks == ()
    assert [a.model for a in result.attempts] == ["fake-small", "wrong-model"]
    assert not any(a.gate.passed for a in result.attempts)

    cache = ingested.cache
    vector = ingested.worker.embedder.embed([GOLDEN["g13"]["question"]])[0]
    cache.store(  # the caller passes the cascade's kind through; the guard refuses
        GOLDEN["g13"]["question"], vector, result.text, "retail", ["AL-210"], kind=result.kind
    )
    assert cache.lookup(GOLDEN["g13"]["question"], vector, "retail") is None


def test_sensitive_topic_goes_straight_to_strong(ingested: Components) -> None:
    result, _ = answer_question(ingested, "g15")  # "fair lending"
    assert result.route == Route("strong", "sensitive_topic:fair lending")
    assert [a.model for a in result.attempts] == ["fake-strong"]  # small never ran
    assert result.kind == "answer"


def test_strong_first_failure_refuses_without_a_second_try(ingested: Components) -> None:
    models = ModelSet(small=FakeSmallModel(), strong=WrongModel())
    result, _ = answer_question(ingested, "g15", models)
    assert result.kind == "refusal"
    assert len(result.attempts) == 1


# ---- router --------------------------------------------------------------------------------


def chunks_with(*scores: float) -> list[RetrievedChunk]:
    return [make_chunk("HL-101", f"1.{i}", "text", s) for i, s in enumerate(scores, 1)]


@pytest.mark.parametrize("topic", ["adverse action", "hardship", "fair lending"])
def test_each_sensitive_topic_routes_strong(topic: str) -> None:
    router = RuleRouter.from_settings(SETTINGS)
    route = router.route(f"What is the {topic.upper()}  policy for a loan?", chunks_with(0.9, 0.9))
    assert route == Route("strong", f"sensitive_topic:{topic}")


@pytest.mark.parametrize(
    ("scores", "tier", "reason_prefix"),
    [
        ((0.9, 0.5), "small", "strong_evidence"),
        ((0.45, 0.1), "small", "strong_evidence"),  # boundary is inclusive
        ((0.2, 0.2), "strong", "weak_top_score"),
        ((0.9,), "strong", "few_chunks"),
        ((), "strong", "few_chunks"),
        ((0.35, 0.3), "small", "default"),  # the band between uses the default
    ],
)
def test_routing_rules(scores: tuple[float, ...], tier: str, reason_prefix: str) -> None:
    route = RuleRouter.from_settings(SETTINGS).route("loan question", chunks_with(*scores))
    assert (route.tier, route.reason.split(":")[0]) == (tier, reason_prefix)


def test_default_is_configurable_and_thresholds_are_validated() -> None:
    router = RuleRouter.from_settings(Settings(route_default="strong"))
    assert router.route("loan?", chunks_with(0.35, 0.35)).tier == "strong"
    with pytest.raises(ValueError):
        RuleRouter([], weak_score=0.6, strong_score=0.4)
    with pytest.raises(ValueError):
        Settings(route_weak_score=0.9, route_strong_score=0.4)


# ---- quality gate --------------------------------------------------------------------------

CONTEXT = [
    make_chunk("HL-101", "2.1", "The minimum credit score is 620 and the fee is 1,250.50 dollars."),
    make_chunk("AL-210", "3.2", "The term is at most 72 months, effective 2026-07-01."),
]


@pytest.mark.parametrize(
    "answer",
    [
        "The minimum credit score is 620 [HL-101 2.1].",
        "The fee is 1250.5 dollars [HL-101 2.1] and the term is 72 months [AL-210 3.2].",
        "Effective 2026-07-01, per HL-101 [AL-210 3.2], 72 months.",
        NO_ANSWER_TEXT,
    ],
)
def test_gate_passes_faithful_answers(answer: str) -> None:
    result = FaithfulnessGate().check(answer, CONTEXT)
    assert result.passed, result.reasons
    assert result.reasons == ()


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("The minimum credit score is 640 [HL-101 2.1].", "number_not_in_context:640"),
        ("It is 620 [HL-101 9.9].", "citation_not_retrieved:HL-101 9.9"),
        ("It is 620 [CM-320 2.1].", "citation_not_retrieved:CM-320 2.1"),
        ("It is 620 [HL-101].", "malformed_citation:[HL-101]"),
        ("It is 620.", "no_citation"),
        ("Rate is 6.5 percent [HL-101 2.1].", "number_not_in_context:6.5"),
    ],
)
def test_gate_fails_unfaithful_answers_with_reasons(answer: str, reason: str) -> None:
    result = FaithfulnessGate().check(answer, CONTEXT)
    assert not result.passed
    assert reason in result.reasons


def test_gate_collects_every_reason() -> None:
    result = FaithfulnessGate().check("It is 9 or 8 [HL-101 7.7].", CONTEXT)
    assert len(result.reasons) == 3  # one citation, two numbers


def test_gate_ignores_digits_inside_citations() -> None:
    assert FaithfulnessGate().check("Yes [HL-101 2.1].", CONTEXT).passed
    assert numbers_in("750,000 and 750000 and 1.250") == {"750000", "1.25"}


# ---- fake models ---------------------------------------------------------------------------

USER = (
    "Policy clauses:\n[HL-101 2.1] Eligibility\nThe minimum credit score is 620.\n\n"
    "[HL-101 2.2] Eligibility\nThe maximum ratio is 43 percent.\n\n"
    "Question: What is the minimum credit score? Also what is the ratio?"
)


def test_parse_context() -> None:
    question, clauses = parse_context(USER)
    assert question.startswith("What is the minimum")
    assert [(c.doc_id, c.clause_no) for c in clauses] == [("HL-101", "2.1"), ("HL-101", "2.2")]


def test_fakes_are_deterministic_and_quote_with_citations() -> None:
    strong = FakeStrongModel().generate("", USER, 100)
    assert strong == FakeStrongModel().generate("", USER, 100)
    assert "[HL-101 2.1]" in strong.text and "[HL-101 2.2]" in strong.text
    small = FakeSmallModel().generate("", USER, 100)
    assert "9973" in small.text  # "Also what" matches the default multi-part pattern


def test_small_model_patterns_are_configurable() -> None:
    plain = "Policy clauses:\n[HL-101 2.1] T\nThe score is 620.\n\nQuestion: the score?"
    assert "9973" not in FakeSmallModel().generate("", plain, 100).text
    assert "9973" in FakeSmallModel([r"score"]).generate("", plain, 100).text


def test_fake_says_so_when_nothing_matches() -> None:
    text = FakeStrongModel().generate("", "Question: what is the weather", 100).text
    assert text == NO_ANSWER_TEXT


# ---- adapter slot --------------------------------------------------------------------------


def test_unknown_backend_is_a_clear_error() -> None:
    with pytest.raises(LLMConfigError, match="no adapter registered"):
        make_models(Settings(llm_backend="nonesuch"))


def test_a_registered_adapter_is_chosen_by_the_env_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEXUS_LLM_BACKEND", "mine")
    monkeypatch.setenv("NEXUS_SMALL_MODEL_NAME", "tiny-1")
    seen: list[str] = []

    def factory(settings: Settings) -> ModelSet:
        seen.append(settings.small_model_name)
        return ModelSet(small=WrongModel(), strong=FakeStrongModel())

    register_backend("mine", factory)
    models = make_models(Settings())
    assert models.small.name == "wrong-model" and seen == ["tiny-1"]
    with pytest.raises(ValueError):
        register_backend("fake", factory)


# ---- tracing -------------------------------------------------------------------------------


def test_spans_for_the_cascade_carry_no_text(
    ingested: Components, spans: InMemorySpanExporter
) -> None:
    answer_question(ingested, "g13")
    finished = spans.get_finished_spans()
    names = [s.name for s in finished]
    for name in ("routing.route", "models.generate", "quality.gate", "quality.cascade"):
        assert name in names
    assert names.count("models.generate") == 2
    values = [str(v) for s in finished for v in (s.attributes or {}).values()]
    assert not any(GOLDEN["g13"]["question"][:20] in v or "9973" in v for v in values)
