import json

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from nexus.gateway.app import create_app
from nexus.models import Completion, ModelError, ModelSet
from nexus.models.fake import FakeSmallModel, FakeStrongModel
from nexus.observability.metrics import Metrics
from nexus.observability.setup import PROJECT_NAME_KEY, build_tracer_provider, configure_tracing
from nexus.orchestrator import build_orchestrator
from nexus.settings import Settings
from tests.conftest import DATA

RETAIL = {"X-API-Key": "demo-key-retail"}
NORMAL = {
    "question": "What is the minimum credit score for a conforming mortgage?",
    "session_id": "s1",
}
TWO_PART = {
    "question": "What is the longest term for a used vehicle loan and how old can the vehicle be?",
    "session_id": "s2",
}
NODES_NORMAL = [
    *(
        "guard",
        "classify_question",
        "embed",
        "cache_lookup",
        "clarity",
        "retrieve",
        "rerank",
        "budget",
        "route",
    ),
    *("generate", "quality_gate", "respond", "cache_store"),
]


class Down:
    def __init__(self, name: str) -> None:
        self.name = name

    def generate(self, system: str, user: str, max_tokens: int) -> Completion:
        raise ModelError("down")


class Wrong:
    name = "wrong-strong"

    def generate(self, system: str, user: str, max_tokens: int) -> Completion:
        return Completion("The limit is 5 [HL-101 9.9].", self.name)


def make_client(models: ModelSet | None = None, **overrides: object) -> TestClient:
    settings = Settings(**{"data_dir": DATA, **overrides})  # type: ignore[arg-type]
    pipeline = build_orchestrator(settings, models=models)
    return TestClient(create_app(settings, orchestrator=pipeline))


@pytest.fixture
def client() -> TestClient:
    return make_client()


def by_name(spans: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    return {s.name: s for s in spans.get_finished_spans()}


# ---- spans ---------------------------------------------------------------------------------


def test_a_normal_request_has_a_parent_span_and_a_child_for_every_node(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    response = client.post("/ask", json=NORMAL, headers=RETAIL)
    assert response.json()["steps"] == NODES_NORMAL

    finished = spans.get_finished_spans()
    roots = [s for s in finished if s.name == "request"]
    assert len(roots) == 1
    root = roots[0]
    assert root.parent is None

    for node in NODES_NORMAL:
        matching = [s for s in finished if s.name == f"orchestrator.{node}"]
        assert len(matching) == 1, node
        assert matching[0].parent.span_id == root.context.span_id, node  # type: ignore[union-attr]
    for name in ("gateway.auth", "gateway.rate_limit"):
        assert next(s for s in finished if s.name == name).parent.span_id == root.context.span_id  # type: ignore[union-attr]
    assert {s.context.trace_id for s in finished} == {root.context.trace_id}


def test_correlation_id_matches_across_all_spans(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    response = client.post("/ask", json=NORMAL, headers=RETAIL)
    cid = response.headers["X-Correlation-ID"]
    finished = spans.get_finished_spans()
    assert len(finished) > 20
    assert {s.attributes["correlation_id"] for s in finished} == {cid}  # type: ignore[index]
    names = {s.name for s in finished}
    assert {"retrieval.vector_search", "retrieval.keyword_search"} <= names  # worker threads too


def test_two_requests_have_different_traces_and_correlation_ids(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    a = client.post("/ask", json=NORMAL, headers=RETAIL).headers["X-Correlation-ID"]
    b = client.post("/ask", json=TWO_PART, headers=RETAIL).headers["X-Correlation-ID"]
    roots = [s for s in spans.get_finished_spans() if s.name == "request"]
    assert [r.attributes["correlation_id"] for r in roots] == [a, b]  # type: ignore[index]
    assert roots[0].context.trace_id != roots[1].context.trace_id


def test_the_request_span_carries_the_summary_attributes(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    client.post("/ask", json=NORMAL, headers=RETAIL)
    attrs = dict(by_name(spans)["request"].attributes)  # type: ignore[arg-type]
    assert attrs["session.id"] == "s1"
    assert attrs["user.group"] == "retail"
    assert attrs["cache.hit"] is False
    assert attrs["retrieval.doc_ids"][0] == "HL-101"
    assert len(attrs["retrieval.scores"]) == len(attrs["retrieval.doc_ids"])
    assert attrs["model.name"] == "fake-small"
    assert attrs["route.reason"].startswith("strong_evidence")
    assert attrs["tokens.in"] > 0 and attrs["tokens.out"] > 0
    assert attrs["cost.estimate_usd"] > 0
    assert attrs["gate.faithful"] is True
    assert attrs["fallback.used"] is False
    assert attrs["http.status_code"] == 200
    assert attrs["openinference.span.kind"] == "CHAIN"


def test_node_spans_carry_their_own_attributes(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    client.post("/ask", json=NORMAL, headers=RETAIL)
    node = {n: dict(s.attributes) for n, s in by_name(spans).items()}  # type: ignore[arg-type]
    assert node["orchestrator.cache_lookup"]["cache.hit"] is False
    assert node["orchestrator.rerank"]["retrieval.doc_ids"][0] == "HL-101"
    assert node["orchestrator.rerank"]["retrieval.documents.0.document.id"].startswith("HL-101")
    assert node["orchestrator.route"]["route.reason"].startswith("strong_evidence")
    assert node["orchestrator.quality_gate"]["gate.faithful"] is True
    generate = node["orchestrator.generate"]
    assert generate["model.name"] == "fake-small"
    assert generate["llm.token_count.prompt"] == generate["tokens.in"]
    expected = (generate["tokens.in"] * 0.0005 + generate["tokens.out"] * 0.0015) / 1000
    assert generate["cost.estimate_usd"] == pytest.approx(expected, abs=1e-6)
    assert node["orchestrator.retrieve"]["openinference.span.kind"] == "RETRIEVER"


def test_cache_hit_is_recorded_on_the_second_request(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    client.post("/ask", json=NORMAL, headers=RETAIL)
    spans.clear()
    client.post("/ask", json=NORMAL, headers=RETAIL)
    attrs = dict(by_name(spans)["request"].attributes)  # type: ignore[arg-type]
    assert attrs["cache.hit"] is True
    assert dict(by_name(spans)["orchestrator.cache_lookup"].attributes)["cache.hit"] is True  # type: ignore[arg-type]
    assert not any(s.name == "orchestrator.generate" for s in spans.get_finished_spans())


def test_fallback_and_cascade_are_visible(spans: InMemorySpanExporter) -> None:
    down = make_client(ModelSet(small=Down("fake-small"), strong=FakeStrongModel()))
    down.post("/ask", json=NORMAL, headers=RETAIL)
    assert dict(by_name(spans)["orchestrator.fault"].attributes)["fallback.used"] is True  # type: ignore[arg-type]
    assert dict(by_name(spans)["request"].attributes)["fallback.used"] is True  # type: ignore[arg-type]
    assert dict(by_name(spans)["request"].attributes)["model.name"] == "fake-strong"  # type: ignore[arg-type]

    spans.clear()
    make_client().post("/ask", json=TWO_PART, headers=RETAIL)
    cascade = dict(by_name(spans)["orchestrator.cascade"].attributes)  # type: ignore[arg-type]
    gate = dict(by_name(spans)["orchestrator.quality_gate"].attributes)  # type: ignore[arg-type]
    assert gate["gate.faithful"] is False and cascade["gate.faithful"] is True
    root = dict(by_name(spans)["request"].attributes)  # type: ignore[arg-type]
    assert root["gate.faithful"] is True and root["tokens.in"] > cascade["tokens.in"]  # both calls


def test_no_raw_customer_identifiers_in_any_attribute(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    body = {
        "question": "Applicant SSN 123-45-6789 acct 998877665544: " + NORMAL["question"],
        "session_id": "123456789",  # a client could put anything in here
    }
    response = client.post("/ask", json=body, headers=RETAIL)
    assert response.status_code == 200
    finished = spans.get_finished_spans()
    blob = json.dumps([dict(s.attributes) for s in finished], default=str)  # type: ignore[arg-type]
    for secret in ("123-45-6789", "998877665544", "123456789", "demo-key", "minimum credit score"):
        assert secret not in blob
    assert dict(by_name(spans)["request"].attributes)["session.id"] == "[redacted]"  # type: ignore[arg-type]
    assert dict(by_name(spans)["orchestrator.guard"].attributes)["guard.pii_redacted"] is True  # type: ignore[arg-type]


def test_probes_are_not_traced(client: TestClient, spans: InMemorySpanExporter) -> None:
    client.get("/health")
    client.get("/metrics")
    assert not any(s.name == "request" for s in spans.get_finished_spans())


def test_failed_auth_still_gets_a_request_span(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    response = client.post("/ask", json=NORMAL)
    root = by_name(spans)["request"]
    assert root.attributes["http.status_code"] == 401  # type: ignore[index]
    assert root.attributes["correlation_id"] == response.headers["X-Correlation-ID"]  # type: ignore[index]


# ---- exporter setup ------------------------------------------------------------------------


def test_tracing_is_off_by_default() -> None:
    assert configure_tracing(Settings()) is None


def test_provider_names_the_project_for_phoenix() -> None:
    exporter = InMemorySpanExporter()
    provider = build_tracer_provider(Settings(otel_service_name="nexus-test"), exporter)
    attrs = provider.resource.attributes
    assert attrs["service.name"] == "nexus-test"
    assert attrs[PROJECT_NAME_KEY] == "nexus-test"
    provider.shutdown()


def test_default_endpoint_is_local_phoenix() -> None:
    assert Settings().otel_endpoint == "http://localhost:6006/v1/traces"


# ---- metrics -------------------------------------------------------------------------------


def scrape(client: TestClient) -> str:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return response.text


def value(client: TestClient, series: str) -> float:
    for line in scrape(client).splitlines():
        if line.startswith(series + " "):
            return float(line.split()[-1])
    return 0.0


def test_metrics_endpoint_exposes_every_family(client: TestClient) -> None:
    client.post("/ask", json=NORMAL, headers=RETAIL)
    text = scrape(client)
    for family in (
        "nexus_node_latency_seconds_bucket",
        "nexus_requests_total",
        "nexus_cache_lookups_total",
        "nexus_routed_total",
        "nexus_escalations_total",
        "nexus_small_resolved_total",
        "nexus_errors_total",
        "nexus_circuit_breaker_state",
    ):
        assert family in text or family.replace("_total", "") in text, family


def test_latency_histogram_has_one_series_per_node(client: TestClient) -> None:
    client.post("/ask", json=NORMAL, headers=RETAIL)
    for node in NODES_NORMAL:
        assert value(client, f'nexus_node_latency_seconds_count{{node="{node}"}}') == 1, node
    assert value(client, 'nexus_node_latency_seconds_count{node="cascade"}') == 0


def test_cache_hit_rate_inputs(client: TestClient) -> None:
    client.post("/ask", json=NORMAL, headers=RETAIL)
    client.post("/ask", json=NORMAL, headers=RETAIL)
    hit = value(client, 'nexus_cache_lookups_total{result="hit"}')
    miss = value(client, 'nexus_cache_lookups_total{result="miss"}')
    assert (hit, miss) == (1, 1)
    assert value(client, 'nexus_requests_total{kind="answer"}') == 2


def test_escalation_and_small_resolve_rates() -> None:
    client = make_client()
    client.post("/ask", json=NORMAL, headers=RETAIL)  # small answers
    client.post("/ask", json=TWO_PART, headers=RETAIL)  # small fails the gate, strong answers
    assert value(client, 'nexus_routed_total{tier="small"}') == 2
    assert value(client, "nexus_small_resolved_total") == 1  # 1 of 2 small-routed
    assert value(client, "nexus_escalations_total") == 1  # 1 of 2 escalated


def test_error_counts_by_type() -> None:
    client = make_client()
    client.post("/ask", json=NORMAL)  # no key
    for _ in range(31):
        client.post("/ask", json=NORMAL, headers=RETAIL)
    assert value(client, 'nexus_errors_total{type="auth_failed"}') == 1
    assert value(client, 'nexus_errors_total{type="rate_limited"}') == 1


def test_model_failures_are_counted() -> None:
    both_down = make_client(ModelSet(small=Down("s"), strong=Down("t")))
    both_down.post("/ask", json=NORMAL, headers=RETAIL)
    assert value(both_down, 'nexus_errors_total{type="model_error"}') == 2
    assert value(both_down, 'nexus_errors_total{type="degraded_answer"}') == 1
    assert value(both_down, 'nexus_requests_total{kind="degraded"}') == 1

    refusing = make_client(ModelSet(small=FakeSmallModel(), strong=Wrong()))
    refusing.post("/ask", json=TWO_PART, headers=RETAIL)
    assert value(refusing, 'nexus_errors_total{type="unverified_answer"}') == 1


def test_budget_errors_are_counted() -> None:
    tiny = make_client(context_window_tokens=100, answer_reserve_tokens=50)
    assert tiny.post("/ask", json=NORMAL, headers=RETAIL).status_code == 413
    assert value(tiny, 'nexus_errors_total{type="budget_exceeded"}') == 1
    assert value(tiny, 'nexus_node_latency_seconds_count{node="budget"}') == 1  # timed anyway


def test_circuit_breaker_gauge_defaults_closed_and_follows_the_setter() -> None:
    metrics = Metrics()
    assert metrics.value("nexus_circuit_breaker_state", dependency="small_model") == 0
    metrics.set_circuit_state("small_model", "open")
    metrics.set_circuit_state("strong_model", "half_open")
    assert metrics.value("nexus_circuit_breaker_state", dependency="small_model") == 2
    assert metrics.value("nexus_circuit_breaker_state", dependency="strong_model") == 1


def test_each_app_has_its_own_registry() -> None:
    a, b = make_client(), make_client()
    a.post("/ask", json=NORMAL, headers=RETAIL)
    assert value(a, 'nexus_requests_total{kind="answer"}') == 1
    assert value(b, 'nexus_requests_total{kind="answer"}') == 0


def test_metrics_labels_never_hold_user_data(client: TestClient) -> None:
    client.post("/ask", json={**NORMAL, "session_id": "sess-abc"}, headers=RETAIL)
    text = scrape(client)
    assert "sess-abc" not in text and "officer-retail" not in text and "demo-key" not in text
