"""The customer-data path through the real graph: routing, lookup, privacy and access control.
Fake models, a fake credit-score source or a fake MCP transport. No network."""

import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from nexus.customer.audit import InMemoryAuditLog, LoggingAuditLog
from nexus.customer.classifier import RuleClassifier
from nexus.customer.fake import FakeCreditScoreSource
from nexus.customer.masking import PatternMasker
from nexus.customer.mcp_client import McpCreditScoreClient
from nexus.customer.models import LOOKUP_FAILED_TEXT, CustomerDataError
from nexus.customer.services import make_customer_services
from nexus.evals.dataset import DatasetError, load_golden, parse_item
from nexus.evals.runner import run_eval
from nexus.gateway.app import create_app
from nexus.ingestion.pipeline import Components
from nexus.models import ModelSet
from nexus.models.fake import FakeSmallModel, FakeStrongModel
from nexus.orchestrator import AskResult, Orchestrator, build_orchestrator
from nexus.orchestrator.nodes import ASK_FOR_CUSTOMER
from nexus.quality.gate import FaithfulnessGate
from nexus.settings import Settings
from tests.conftest import DATA
from tests.mcp_fakes import FakeMcpServer, timeout
from tests.test_orchestrator import Counting

SETTINGS = Settings(_env_file=None, data_dir=DATA)
SCORE_Q = "What is this customer's credit score today?"
MIXED_Q = "Does CUST-100002 meet the minimum credit score for a conforming mortgage?"
POLICY_Q = "What is the minimum credit score for a conforming mortgage?"
ID = "CUST-100001"  # score 742
LOOKUP_STEPS = ["guard", "classify_question", "credit_score_lookup"]


class Rig:
    def __init__(
        self, parts: Components, source: object = None, audit: object = None, **settings: object
    ) -> None:
        self.settings = Settings(_env_file=None, data_dir=DATA, **settings)  # type: ignore[arg-type]
        self.audit = audit or InMemoryAuditLog()
        self.source = source or FakeCreditScoreSource()
        self.small = Counting(FakeSmallModel())
        self.strong = Counting(FakeStrongModel())
        self.parts = parts
        services = make_customer_services(self.settings, source=self.source, audit=self.audit)  # type: ignore[arg-type]
        self.pipeline: Orchestrator = build_orchestrator(
            self.settings,
            parts=parts,
            models=ModelSet(small=self.small, strong=self.strong),  # type: ignore[arg-type]
            customer=services,
        )

    def ask(
        self, question: str, group: str = "retail", customer_id: str | None = None
    ) -> AskResult:
        return self.pipeline.ask(
            question,
            session_id="s1",
            user_id="u1",
            access_group=group,
            correlation_id="cid-1",
            customer_id=customer_id,
        )

    @property
    def prompts(self) -> list[str]:
        return [*self.small.prompts, *self.strong.prompts]


@pytest.fixture
def crig(ingested: Components) -> Rig:
    return Rig(ingested)


# ---- the router ------------------------------------------------------------------------------


def test_policy_questions_stay_on_the_policy_path(crig: Rig) -> None:
    result = crig.ask(POLICY_Q)
    assert result.pipeline == "policy" and result.kind == "answer"
    assert "credit_score_lookup" not in result.steps
    assert crig.source.calls == [] and crig.audit.records == []  # type: ignore[attr-defined]


def test_every_golden_policy_question_is_classified_policy() -> None:
    classifier = RuleClassifier()
    for name in ("golden_set_v1.jsonl", "golden_set_crestline.jsonl"):
        for item in load_golden(DATA / name):
            assert classifier.classify(item.question).pipeline == "policy", item.id


def test_every_golden_policy_question_skips_the_customer_services(ingested: Components) -> None:
    class Forbidden:
        def get_credit_score(self, customer_id: str) -> object:
            raise AssertionError("the policy path called the customer source")

    rig = Rig(ingested, source=Forbidden())
    for item in load_golden(DATA / "golden_set_v1.jsonl"):
        result = rig.ask(item.question, group=item.asker_group)
        assert result.pipeline == "policy" and "credit_score_lookup" not in result.steps, item.id
    assert rig.audit.records == []


def test_customer_question_goes_to_the_customer_path_and_skips_retrieval(crig: Rig) -> None:
    result = crig.ask(SCORE_Q, customer_id=ID)
    assert result.pipeline == "customer" and result.kind == "answer"
    assert list(result.steps[:3]) == LOOKUP_STEPS
    assert "retrieve" not in result.steps and "rerank" not in result.steps
    assert "742" in result.answer and result.citations == ()


def test_a_customer_id_in_the_question_is_enough(crig: Rig) -> None:
    result = crig.ask("What is the credit score for CUST-100003 today?", group="underwriting")
    assert result.pipeline == "customer" and "615" in result.answer


def test_a_customer_question_without_an_id_asks_for_one(crig: Rig) -> None:
    result = crig.ask(SCORE_Q)
    assert result.kind == "clarification" and result.reason == "missing_customer_id"
    assert result.answer == ASK_FOR_CUSTOMER
    assert result.steps == ("guard", "classify_question", "clarity", "respond")
    assert crig.source.calls == [] and crig.prompts == []  # type: ignore[attr-defined]


def test_a_mixed_question_without_an_id_also_asks_for_one(crig: Rig) -> None:
    result = crig.ask("Can this customer qualify for conforming?")
    assert result.kind == "clarification" and result.reason == "missing_customer_id"


def test_other_customer_data_is_not_available_and_says_so(crig: Rig) -> None:
    result = crig.ask("What is the payment status of CUST-100003?")
    assert result.kind == "refusal" and result.reason == "customer_data_unsupported"
    assert crig.source.calls == []  # type: ignore[attr-defined]


def test_the_label_is_on_the_classify_span(crig: Rig, spans: InMemorySpanExporter) -> None:
    crig.ask(POLICY_Q)
    crig.ask(SCORE_Q, customer_id=ID)
    labels = [
        s.attributes["route.pipeline"]  # type: ignore[index]
        for s in spans.get_finished_spans()
        if s.name == "orchestrator.classify_question"
    ]
    assert labels == ["policy", "customer"]


# ---- the lookup and the prompt ---------------------------------------------------------------


def test_the_score_appears_in_the_prompt_context(crig: Rig) -> None:
    crig.ask(SCORE_Q, customer_id=ID)
    (prompt,) = crig.prompts
    assert "Customer data (live lookup)" in prompt and "742" in prompt and "2026-12-14" in prompt


def test_a_mixed_question_runs_the_lookup_then_retrieval_and_uses_both(crig: Rig) -> None:
    result = crig.ask(MIXED_Q)
    assert result.kind == "answer" and result.pipeline == "customer"
    steps = list(result.steps)
    assert steps.index("credit_score_lookup") < steps.index("retrieve") < steps.index("generate")
    (prompt,) = crig.prompts
    assert "688" in prompt and "[HL-101 2.1]" in prompt  # the live score and the policy clause
    assert "688" in result.answer and "620" in result.answer
    assert [(c.doc_id, c.clause_no) for c in result.citations] == [("HL-101", "2.1")]


def test_the_score_passes_the_quality_gate_as_a_source_number(crig: Rig) -> None:
    result = crig.ask(SCORE_Q, customer_id=ID)
    assert result.gate_passed is True and "cascade" not in result.steps


def test_the_gate_accepts_the_score_only_when_it_came_from_the_customer_data() -> None:
    gate = FaithfulnessGate()
    block = "Customer data (live lookup):\n- Credit score for CUSTOMER_1: 742 (as of 2026-12-14)"
    assert gate.check("The credit score on file for CUSTOMER_1 is 742.", [], block).passed
    assert not gate.check("The credit score on file for CUSTOMER_1 is 742.", []).passed
    invented = gate.check("The credit score on file for CUSTOMER_1 is 750.", [], block)
    assert invented.reasons == ("number_not_in_context:750",)


# ---- failure: never guess --------------------------------------------------------------------


def test_a_mcp_timeout_gives_the_handoff_message_and_no_model_runs(ingested: Components) -> None:
    server = FakeMcpServer([timeout] * 5)
    source = McpCreditScoreClient(
        "http://mcp.test/mcp", transport=server.transport(), sleep=lambda s: None, max_retries=1
    )
    rig = Rig(ingested, source=source)
    result = rig.ask(SCORE_Q, customer_id=ID)
    assert result.kind == "refusal" and result.reason == "customer_lookup_failed"
    assert result.answer.startswith(LOOKUP_FAILED_TEXT) and "cid-1" in result.answer
    assert "can't retrieve the credit score right now" in result.answer
    assert not any(ch.isdigit() for ch in result.answer.replace("cid-1", ""))  # no score guess
    assert rig.prompts == [] and "generate" not in result.steps
    assert [(r.success, r.code) for r in rig.audit.records] == [(False, "timeout")]


@pytest.mark.parametrize("code", ["upstream_5xx", "circuit_open", "tool_error", "bad_response"])
def test_any_lookup_failure_hands_off(ingested: Components, code: str) -> None:
    rig = Rig(ingested, source=FakeCreditScoreSource(error=code))
    for question, cid in ((SCORE_Q, ID), (MIXED_Q, None)):
        result = rig.ask(question, customer_id=cid)
        assert result.reason == "customer_lookup_failed" and result.citations == ()
    assert rig.prompts == []


def test_an_unknown_customer_is_a_failure_not_a_guess(crig: Rig) -> None:
    result = crig.ask("What is the credit score for CUST-999999 today?")
    assert result.reason == "customer_lookup_failed"


# ---- access control --------------------------------------------------------------------------


def test_a_group_without_permission_is_refused_before_any_lookup(crig: Rig) -> None:
    result = crig.ask(SCORE_Q, group="compliance", customer_id=ID)
    assert result.kind == "refusal" and result.reason == "customer_data_not_permitted"
    assert result.steps == ("guard", "classify_question", "respond")
    assert crig.source.calls == [] and crig.prompts == []  # type: ignore[attr-defined]
    assert [(r.user_group, r.success, r.code) for r in crig.audit.records] == [
        ("compliance", False, "denied")
    ]


def test_the_permitted_groups_are_a_setting(ingested: Components) -> None:
    rig = Rig(ingested, customer_data_groups=["compliance"])
    assert rig.ask(SCORE_Q, group="compliance", customer_id=ID).kind == "answer"
    assert rig.ask(SCORE_Q, group="retail", customer_id=ID).reason == "customer_data_not_permitted"


def test_the_setting_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEXUS_CUSTOMER_DATA_GROUPS", '["underwriting"]')
    assert Settings(_env_file=None).customer_data_groups == ["underwriting"]


# ---- privacy ---------------------------------------------------------------------------------


def test_customer_questions_never_read_or_write_the_cache(
    crig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores: list[object] = []
    lookups: list[object] = []
    real_store, real_lookup = crig.parts.cache.store, crig.parts.cache.lookup
    monkeypatch.setattr(
        crig.parts.cache, "store", lambda *a, **k: stores.append(a) or real_store(*a, **k)
    )
    monkeypatch.setattr(
        crig.parts.cache, "lookup", lambda *a, **k: lookups.append(a) or real_lookup(*a, **k)
    )
    # Seed a stale entry for the same words: a cache read would return it.
    vector = crig.parts.worker.embedder.embed([SCORE_Q])[0]
    real_store(SCORE_Q, vector, "STALE 999", "retail:national", ["HL-101"], kind="answer")
    stores.clear()
    for _ in range(2):
        result = crig.ask(SCORE_Q, customer_id=ID)
        assert "STALE" not in result.answer and result.cache_hit is False
        assert "cache_store" not in result.steps
    mixed = crig.ask(MIXED_Q)
    assert "cache_store" not in mixed.steps and mixed.cache_hit is False
    assert stores == []


def test_the_customer_id_is_masked_going_to_the_model(crig: Rig) -> None:
    crig.ask("What is the credit score for CUST-100001 today?")
    (prompt,) = crig.prompts
    assert "CUST-100001" not in prompt and "CUSTOMER_1" in prompt
    assert "Credit score for CUSTOMER_1: 742" in prompt


def test_an_id_sent_with_the_request_is_masked_too(crig: Rig) -> None:
    crig.ask(SCORE_Q, customer_id=ID)
    (prompt,) = crig.prompts
    assert ID not in prompt and "Credit score for CUSTOMER_1: 742" in prompt


def test_the_id_comes_back_only_for_groups_allowed_to_see_it(crig: Rig) -> None:
    retail = crig.ask("What is the credit score for CUST-100001 today?", group="retail")
    assert "CUSTOMER_1" in retail.answer and "CUST-100001" not in retail.answer
    under = crig.ask("What is the credit score for CUST-100001 today?", group="underwriting")
    assert "CUST-100001" in under.answer and "CUSTOMER_1" not in under.answer
    assert all("CUST-100001" not in p for p in crig.prompts)  # the model never saw it


def test_the_masker_covers_ids_and_account_numbers_and_round_trips() -> None:
    masker = PatternMasker()
    masked = masker.mask("Is cust-100001 or CUST-100002 (acct 123456) ok? cust-100001 again")
    assert "100001" not in masked.text and "100002" not in masked.text
    assert masked.text.count("CUSTOMER_1") == 2 and "CUSTOMER_2" in masked.text
    assert "ACCOUNT_1" in masked.text and "123456" not in masked.text
    assert masker.restore(masked.text, masked.mapping).count("CUST-100001") == 2
    assert masker.mask("hello", ("CUST-100009",)).mapping == {"CUSTOMER_1": "CUST-100009"}


def test_logs_and_spans_hold_no_customer_id_score_or_question(
    ingested: Components, spans: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    rig = Rig(ingested, audit=LoggingAuditLog())
    asked = [
        ("What is the credit score for CUST-100004 today?", "underwriting"),
        ("Does CUST-100004 meet the minimum credit score for a jumbo loan?", "retail"),
    ]
    for question, group in asked:
        rig.ask(question, group=group)
    rig.ask("What is the credit score for CUST-100004 today?", group="compliance")  # denied
    Rig(ingested, source=FakeCreditScoreSource(error="timeout")).ask(
        "What is the credit score for CUST-100004 today?"
    )

    logged = [r.getMessage() for r in caplog.records]
    attrs = [
        v
        for s in spans.get_finished_spans()
        for v in (s.attributes or {}).values()
        if isinstance(v, (str, int, float))
    ]
    texts = [*logged, *(str(v) for v in attrs if isinstance(v, str))]
    for text in texts:
        assert "CUST-100004" not in text and "100004" not in text
        assert "credit score for" not in text.lower()  # no question text
        assert "801" not in text  # the score
    assert 801 not in attrs  # nor as a number
    assert any("customer_access" in line for line in logged)  # the audit lines were written


def test_the_audit_record_has_group_tool_outcome_and_correlation_id(crig: Rig) -> None:
    crig.ask(SCORE_Q, group="underwriting", customer_id=ID)
    (record,) = crig.audit.records
    assert (record.user_group, record.tool_name, record.success, record.correlation_id) == (
        "underwriting",
        "get_credit_score",
        True,
        "cid-1",
    )
    assert record.timestamp.endswith("+00:00")
    assert ID not in repr(record) and "742" not in repr(record)


def test_the_audit_log_lines_are_free_of_ids_and_scores(
    ingested: Components, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="nexus.audit")
    Rig(ingested, audit=LoggingAuditLog()).ask(SCORE_Q, customer_id=ID)
    (line,) = [r.getMessage() for r in caplog.records if r.name == "nexus.audit"]
    assert "group=retail" in line and "tool=get_credit_score" in line and "success=True" in line
    assert "correlation_id=cid-1" in line and "742" not in line and ID not in line


# ---- the gateway -----------------------------------------------------------------------------


@pytest.fixture
def client() -> TestClient:
    return TestClient(
        create_app(Settings(_env_file=None, data_dir=DATA, credit_score_backend="fake"))
    )


def test_ask_takes_a_customer_id_and_answers(client: TestClient) -> None:
    body = {"question": SCORE_Q, "session_id": "s1", "customer_id": ID}
    response = client.post("/ask", json=body, headers={"X-API-Key": "demo-key-retail"})
    assert response.status_code == 200
    data = response.json()
    assert data["kind"] == "answer" and "742" in data["answer"] and data["cache_hit"] is False
    assert data["steps"][:3] == LOOKUP_STEPS


def test_ask_refuses_a_group_that_may_not_read_customer_data(client: TestClient) -> None:
    body = {"question": SCORE_Q, "session_id": "s1", "customer_id": ID}
    data = client.post("/ask", json=body, headers={"X-API-Key": "demo-key-compliance"}).json()
    assert data["kind"] == "refusal" and data["reason"] == "customer_data_not_permitted"


def test_a_malformed_customer_id_is_rejected(client: TestClient) -> None:
    body = {"question": SCORE_Q, "session_id": "s1", "customer_id": "12345"}
    response = client.post("/ask", json=body, headers={"X-API-Key": "demo-key-retail"})
    assert response.status_code == 422


# ---- the customer golden set -----------------------------------------------------------------


def test_the_customer_golden_set_passes_the_eval(ingested: Components) -> None:
    items = load_golden(DATA / "golden_set_customer.jsonl")
    assert sorted(i.behavior for i in items) == ["customer"] * 3 + ["mixed"] * 2 + [
        "refuse_customer"
    ]
    rig = Rig(ingested)
    run = run_eval(rig.pipeline, items, required_safety=["refuse_customer"])
    failed = [(r.item.id, r.checks.failed) for r in run.items if not r.checks.passed]
    assert failed == [] and run.gate.passed
    assert run.cache.replayed == 0  # customer answers are not replayed through the cache


def test_the_new_behaviors_are_validated() -> None:
    base = {"id": "x", "question": "q?", "category": "c", "asker_group": "retail"}
    with pytest.raises(DatasetError, match="expected_answer"):
        parse_item({**base, "behavior": "customer"})
    with pytest.raises(DatasetError, match="source_doc_id"):
        parse_item({**base, "behavior": "mixed", "expected_answer": "a", "access_group": "retail"})
    with pytest.raises(DatasetError, match="disagrees"):
        parse_item({**base, "behavior": "refuse_customer", "answerable": True})
    refusal = parse_item({**base, "behavior": "refuse_customer", "answerable": False})
    assert refusal.source_doc_id is None


def test_a_failed_lookup_error_carries_only_a_code() -> None:
    err = CustomerDataError("timeout")
    assert str(err) == "timeout" and err.code == "timeout"
    assert json.dumps({"code": err.code})
    assert isinstance(httpx.TimeoutException("x"), Exception)
