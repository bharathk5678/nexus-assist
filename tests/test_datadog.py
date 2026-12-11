import json
import re
import socket
from collections.abc import Mapping
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from nexus.gateway.app import create_app
from nexus.observability import setup
from nexus.observability.metrics import DATADOG_METRICS, Metrics
from nexus.observability.setup import (
    build_tracer_provider,
    configure_tracing,
    default_exporters,
    make_stats_client,
)
from nexus.observability.stats import DogStatsdClient, NullStatsClient
from nexus.orchestrator import build_orchestrator
from nexus.orchestrator.usage import Usage
from nexus.settings import Settings
from tests.conftest import DATA

ROOT = Path(__file__).resolve().parents[1]
RETAIL = {"X-API-Key": "demo-key-retail"}
NORMAL = {
    "question": "What is the minimum credit score for a conforming mortgage?",
    "session_id": "sess-1",
}
TWO_PART = {
    "question": "What is the longest term for a used vehicle loan and how old can the vehicle be?",
    "session_id": "sess-2",
}


class Recorder:
    """A StatsClient that remembers every metric."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, float, dict[str, str]]] = []

    def increment(self, name: str, value: float = 1, tags: Mapping[str, str] | None = None) -> None:
        self.sent.append(("c", name, value, dict(tags or {})))

    def gauge(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None:
        self.sent.append(("g", name, value, dict(tags or {})))

    def histogram(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None:
        self.sent.append(("h", name, value, dict(tags or {})))

    def names(self) -> set[str]:
        return {name for _, name, _, _ in self.sent}

    def total(self, name: str, **tags: str) -> float:
        return sum(
            v
            for _, n, v, t in self.sent
            if n == name and all(t.get(k) == x for k, x in tags.items())
        )


def client_with(stats: Recorder, **overrides: object) -> TestClient:
    settings = Settings(**{"data_dir": DATA, **overrides})  # type: ignore[arg-type]
    pipeline = build_orchestrator(settings, metrics=Metrics(stats=stats))
    return TestClient(create_app(settings, orchestrator=pipeline))


# ---- compose file and secrets ----------------------------------------------------------------


def test_compose_reads_the_key_and_site_from_the_environment_only() -> None:
    text = (ROOT / "docker-compose.datadog.yml").read_text()
    assert "${DD_API_KEY:?" in text  # required, no default
    assert "${DD_SITE:-datadoghq.com}" in text
    assert not re.search(r"[0-9a-f]{32}", text)
    for needle in (
        "DD_OTLP_CONFIG_RECEIVER_PROTOCOLS_HTTP_ENDPOINT: 0.0.0.0:4318",
        "DD_OTLP_CONFIG_RECEIVER_PROTOCOLS_GRPC_ENDPOINT: 0.0.0.0:4317",
        "DD_DOGSTATSD_NON_LOCAL_TRAFFIC",
    ):
        assert needle in text
    ports = re.findall(r'- "([^"]+)"', text)
    assert ports and all(p.startswith("127.0.0.1:") for p in ports)
    assert "docker.sock" not in text


def test_no_datadog_secret_appears_in_committed_files() -> None:
    candidates = [
        *ROOT.glob("*.yml"), *ROOT.glob("*.md"), ROOT / ".env.example", ROOT / "Makefile",
        *(ROOT / "deploy").rglob("*.json"), *(ROOT / "src").rglob("*.py"),
    ]  # fmt: skip
    for path in candidates:
        text = path.read_text()
        assert not re.search(r"DD_(API|APP)_KEY\s*[=:]\s*['\"]?[0-9a-fA-F]{20,}", text), path
        assert not re.search(r"\b[0-9a-f]{32}\b.*datadog|datadog.*\b[0-9a-f]{32}\b", text, re.I), (
            path
        )
    example = (ROOT / ".env.example").read_text()
    assert not re.search(r"^DD_", example, re.M)  # the key is never set there


# ---- trace export ----------------------------------------------------------------------------


def endpoint(exporter: object) -> str:
    return exporter._endpoint  # type: ignore[attr-defined,no-any-return]


def test_exporters_follow_the_flags() -> None:
    assert default_exporters(Settings()) == []
    phoenix = default_exporters(Settings(otel_enabled=True))
    assert [endpoint(e) for e in phoenix] == ["http://localhost:6006/v1/traces"]
    datadog = default_exporters(Settings(datadog_enabled=True))
    assert [endpoint(e) for e in datadog] == ["http://localhost:4318/v1/traces"]
    both = default_exporters(Settings(otel_enabled=True, datadog_enabled=True))
    assert [endpoint(e) for e in both] == [
        "http://localhost:6006/v1/traces",
        "http://localhost:4318/v1/traces",
    ]


def test_the_same_spans_go_to_every_exporter() -> None:
    first, second = InMemorySpanExporter(), InMemorySpanExporter()
    provider = build_tracer_provider(Settings(), [first, second])
    with provider.get_tracer("t").start_as_current_span("request"):
        pass
    provider.force_flush()
    for exporter in (first, second):
        assert [s.name for s in exporter.get_finished_spans()] == ["request"]
    provider.shutdown()


def test_resource_carries_service_env_and_version_for_datadog() -> None:
    provider = build_tracer_provider(Settings(env="staging"), [InMemorySpanExporter()])
    attrs = provider.resource.attributes
    assert attrs["service.name"] == "nexus-assist"
    assert attrs["deployment.environment"] == "staging"
    assert attrs["service.version"]
    provider.shutdown()


def test_tracing_is_installed_when_either_backend_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    installed: list[object] = []
    monkeypatch.setattr(setup.trace, "set_tracer_provider", installed.append)
    assert configure_tracing(Settings()) is None and installed == []
    for flags in ({"otel_enabled": True}, {"datadog_enabled": True}):
        provider = configure_tracing(Settings(**flags))
        assert provider is not None and installed[-1] is provider
        provider.shutdown()


# ---- DogStatsD client ------------------------------------------------------------------------


@pytest.fixture
def udp_server():  # type: ignore[no-untyped-def]
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(2)
    yield server
    server.close()


def test_datagram_format_and_tags(udp_server: socket.socket) -> None:
    client = DogStatsdClient("127.0.0.1", udp_server.getsockname()[1], {"service": "nexus-assist"})
    client.increment("nexus.requests", 1, {"kind": "answer"})
    client.gauge("nexus.circuit_breaker.state", 2, {"dependency": "small_model"})
    client.histogram("nexus.request.latency", 0.25)
    client.increment("nexus.cost.estimate_usd", 0.000135)
    lines = [udp_server.recv(1024).decode() for _ in range(4)]
    assert lines == [
        "nexus.requests:1|c|#service:nexus-assist,kind:answer",
        "nexus.circuit_breaker.state:2|g|#service:nexus-assist,dependency:small_model",
        "nexus.request.latency:0.25|h|#service:nexus-assist",
        "nexus.cost.estimate_usd:0.000135|c|#service:nexus-assist",
    ]


def test_tag_text_cannot_break_the_protocol(udp_server: socket.socket) -> None:
    client = DogStatsdClient("127.0.0.1", udp_server.getsockname()[1])
    client.increment("m", 1, {"type": "a,b|c#d:e f"})
    assert udp_server.recv(1024).decode() == "m:1|c|#type:a_b_c_d_e_f"


def test_a_failed_send_is_dropped_not_raised() -> None:
    client = DogStatsdClient("127.0.0.1", 9)
    client.close()
    client.increment("m")  # the socket is closed: the metric is lost, the request is not


def test_stats_client_is_null_unless_datadog_is_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(make_stats_client(Settings()), NullStatsClient)
    assert isinstance(
        make_stats_client(Settings(datadog_enabled=True, dogstatsd_host="127.0.0.1")),
        DogStatsdClient,
    )

    def no_dns(host: str) -> str:
        raise socket.gaierror("unresolvable")

    monkeypatch.setattr(socket, "gethostbyname", no_dns)
    assert isinstance(
        make_stats_client(Settings(datadog_enabled=True, dogstatsd_host="agent.invalid")),
        NullStatsClient,
    )


# ---- what the app sends ----------------------------------------------------------------------


def test_each_record_method_sends_the_matching_datadog_metric() -> None:
    stats = Recorder()
    metrics = Metrics(stats=stats)
    stats.sent.clear()
    metrics.record_cache_lookup("hit")
    metrics.record_routed("small")
    metrics.record_escalation()
    metrics.record_small_resolved()
    metrics.record_no_evidence()
    metrics.record_error("model_error")
    metrics.record_request("answer")
    metrics.record_node_latency("guard", 0.01)
    metrics.record_request_latency(1.5)
    metrics.record_usage(Usage("small", "fake-small", 200, 50, 0.000175))
    metrics.set_circuit_state("strong_model", "open")
    assert {
        (kind, name, tags.get("result") or tags.get("tier") or tags.get("type") or tags.get("kind")
         or tags.get("node") or tags.get("dependency") or tags.get("direction"))
        for kind, name, _, tags in stats.sent
    } >= {
        ("c", "nexus.cache.lookups", "hit"),
        ("c", "nexus.escalations", None),
        ("c", "nexus.errors", "model_error"),
        ("h", "nexus.node.latency", "guard"),
        ("h", "nexus.request.latency", None),
        ("g", "nexus.circuit_breaker.state", "strong_model"),
    }  # fmt: skip
    assert stats.total("nexus.tokens", direction="in", tier="small") == 200
    assert stats.total("nexus.tokens", direction="out", tier="small") == 50
    assert stats.total("nexus.cost.estimate_usd", tier="small") == pytest.approx(0.000175)
    assert stats.total("nexus.circuit_breaker.state", dependency="strong_model") == 2
    assert stats.names() <= set(DATADOG_METRICS)


def test_a_normal_request_sends_the_expected_metrics() -> None:
    stats = Recorder()
    client = client_with(stats)
    assert client.post("/ask", json=NORMAL, headers=RETAIL).status_code == 200
    assert stats.names() == set(DATADOG_METRICS) - {
        "nexus.escalations", "nexus.no_evidence", "nexus.errors",
    }  # fmt: skip
    assert stats.total("nexus.cache.lookups", result="miss") == 1
    assert stats.total("nexus.routed", tier="small") == 1
    assert stats.total("nexus.small_resolved") == 1
    assert stats.total("nexus.requests", kind="answer") == 1
    assert stats.total("nexus.tokens", direction="in") > 0
    assert stats.total("nexus.cost.estimate_usd") > 0
    nodes = {t["node"] for k, n, _, t in stats.sent if n == "nexus.node.latency"}
    assert len(nodes) == 12 and "generate" in nodes
    states = {t["dependency"]: v for k, n, v, t in stats.sent if n == "nexus.circuit_breaker.state"}
    assert states == {"small_model": 0, "strong_model": 0}


def test_escalation_and_cache_hit_are_counted_for_datadog() -> None:
    stats = Recorder()
    client = client_with(stats)
    client.post("/ask", json=TWO_PART, headers=RETAIL)
    client.post("/ask", json=TWO_PART, headers=RETAIL)
    assert stats.total("nexus.escalations") == 1
    assert stats.total("nexus.cache.lookups", result="hit") == 1
    assert stats.total("nexus.cache.lookups", result="miss") == 1
    assert stats.total("nexus.tokens", tier="strong", direction="in") > 0


def test_request_latency_is_only_sent_for_authenticated_requests() -> None:
    stats = Recorder()
    client = client_with(stats)
    client.post("/ask", json=NORMAL)  # 401
    assert "nexus.request.latency" not in stats.names()
    client.post("/ask", json=NORMAL, headers=RETAIL)
    assert sum(1 for _, n, _, _ in stats.sent if n == "nexus.request.latency") == 1
    client.get("/health")
    assert sum(1 for _, n, _, _ in stats.sent if n == "nexus.request.latency") == 1


def test_a_500_counts_toward_the_error_rate() -> None:
    stats = Recorder()
    client = client_with(stats)

    @client.app.post("/boom")  # type: ignore[attr-defined]
    def boom() -> None:
        raise RuntimeError("x")

    quiet = TestClient(client.app, raise_server_exceptions=False)
    assert quiet.post("/boom").status_code == 500
    assert stats.total("nexus.requests", kind="internal_error") == 1
    assert stats.total("nexus.errors", type="internal_error") == 1


def test_no_user_data_in_any_metric_or_tag() -> None:
    stats = Recorder()
    client = client_with(stats)
    body = {
        **NORMAL,
        "question": "SSN 123-45-6789 " + NORMAL["question"],
        "session_id": "sess-secret",
    }
    client.post("/ask", json=body, headers=RETAIL)
    blob = json.dumps(stats.sent)
    for secret in ("123-45-6789", "sess-secret", "demo-key", "officer-retail", "credit score"):
        assert secret not in blob
    allowed = {"result", "tier", "kind", "type", "node", "direction", "dependency"}
    assert {k for *_, tags in stats.sent for k in tags} <= allowed


def test_prometheus_still_works_and_now_has_tokens_and_cost() -> None:
    client = client_with(Recorder())
    client.post("/ask", json=NORMAL, headers=RETAIL)
    text = client.get("/metrics").text
    assert 'nexus_tokens_total{direction="in",tier="small"}' in text
    assert 'nexus_cost_estimate_usd_total{tier="small"}' in text
    assert "nexus_request_latency_seconds_count 1.0" in text


# ---- dashboard and monitors ------------------------------------------------------------------

DEPLOY = ROOT / "deploy" / "datadog"


def metrics_in(text: str) -> set[str]:
    found = set(re.findall(r"nexus\.[a-z_.0-9]+[a-z0-9]", text))
    return {re.sub(r"\.(95percentile|avg|max|median|count)$", "", name) for name in found}


def test_dashboard_is_valid_and_uses_only_metrics_we_send() -> None:
    dashboard = json.loads((DEPLOY / "dashboard.json").read_text())
    assert dashboard["layout_type"] == "ordered"
    assert dashboard["template_variables"][0]["name"] == "env"
    widgets = [w["definition"] for w in dashboard["widgets"]]
    assert len(widgets) >= 10
    for widget in widgets:
        for request in widget["requests"]:
            names = {q["name"] for q in request["queries"]}
            assert names, widget["title"]
            for formula in request["formulas"]:
                assert any(n in formula["formula"] for n in names)
            for q in request["queries"]:
                assert q["data_source"] == "metrics"
                assert "service:nexus-assist" in q["query"] and "$env" in q["query"]
    assert metrics_in(json.dumps(dashboard)) <= set(DATADOG_METRICS)


def test_monitors_cover_the_four_alerts() -> None:
    monitors = json.loads((DEPLOY / "monitors.json").read_text())
    by_name = {m["name"].split("] ", 1)[1]: m for m in monitors}
    assert set(by_name) == {
        "p95 latency above 8 seconds",
        "escalation rate above 30%",
        "error rate above 2%",
        "circuit breaker open",
    }
    latency = by_name["p95 latency above 8 seconds"]
    assert latency["query"].endswith("> 8") and latency["options"]["thresholds"]["critical"] == 8
    assert "nexus.request.latency.95percentile" in latency["query"]
    escalation = by_name["escalation rate above 30%"]
    assert escalation["query"].endswith("> 0.3") and "tier:small" in escalation["query"]
    errors = by_name["error rate above 2%"]
    assert errors["query"].endswith("> 0.02")
    assert all(k in errors["query"] for k in ("kind:degraded", "kind:error", "kind:internal_error"))
    breaker = by_name["circuit breaker open"]
    assert "by {dependency}" in breaker["query"] and breaker["query"].endswith("> 1")  # open is 2
    for monitor in monitors:
        assert monitor["type"] == "query alert"
        assert re.match(r"^(avg|sum|max)\(last_\d+m\):", monitor["query"])
        assert "service:nexus-assist" in monitor["query"]
        assert monitor["options"]["thresholds"]["critical"] is not None


def test_every_metric_we_send_is_used_by_the_dashboard_or_a_monitor() -> None:
    used = metrics_in(
        (DEPLOY / "dashboard.json").read_text() + (DEPLOY / "monitors.json").read_text()
    )
    assert used == set(DATADOG_METRICS)
