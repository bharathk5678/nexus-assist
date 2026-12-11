"""Metrics, recorded once and published twice: Prometheus (`/metrics`) and, when enabled,
Datadog through DogStatsD. Call the `record_*` methods; nothing else touches the collectors.

Prometheus rates are PromQL over the counters:

    cache hit rate     sum(rate(nexus_cache_lookups_total{result="hit"}[5m]))
                       / sum(rate(nexus_cache_lookups_total{result=~"hit|miss"}[5m]))
    escalation rate    rate(nexus_escalations_total[5m])
                       / rate(nexus_routed_total{tier="small"}[5m])
    small resolve rate rate(nexus_small_resolved_total[5m])
                       / rate(nexus_routed_total{tier="small"}[5m])

Datadog gets the same counts and derives the rates in queries (see deploy/datadog), which stays
correct when several instances run; a rate computed per process would not.
"""

from typing import TYPE_CHECKING, Literal

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from nexus.observability.stats import NullStatsClient, StatsClient

if TYPE_CHECKING:
    from nexus.orchestrator.usage import Usage

CircuitState = Literal["closed", "half_open", "open"]
_STATE_VALUE: dict[str, int] = {"closed": 0, "half_open": 1, "open": 2}
DEPENDENCIES = ("small_model", "strong_model")
_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

# Every custom metric sent to Datadog: name -> type. Histograms also appear in Datadog as
# `<name>.95percentile`, `.avg`, `.max`, `.median` and `.count`. A test keeps the dashboard and
# monitor definitions inside this list.
DATADOG_METRICS: dict[str, str] = {
    "nexus.requests": "count",
    "nexus.cache.lookups": "count",
    "nexus.routed": "count",
    "nexus.escalations": "count",
    "nexus.small_resolved": "count",
    "nexus.no_evidence": "count",
    "nexus.errors": "count",
    "nexus.tokens": "count",
    "nexus.cost.estimate_usd": "count",
    "nexus.request.latency": "histogram",
    "nexus.node.latency": "histogram",
    "nexus.circuit_breaker.state": "gauge",
}


class Metrics:
    content_type = CONTENT_TYPE_LATEST

    def __init__(
        self, registry: CollectorRegistry | None = None, stats: StatsClient | None = None
    ) -> None:
        self.registry = registry or CollectorRegistry()
        self.stats: StatsClient = stats or NullStatsClient()
        r = self.registry
        self._node_latency = Histogram(
            "nexus_node_latency_seconds", "Time spent in each pipeline node", ["node"],
            buckets=_BUCKETS, registry=r,
        )  # fmt: skip
        self._request_latency = Histogram(
            "nexus_request_latency_seconds", "End-to-end /ask latency", buckets=_BUCKETS,
            registry=r,
        )  # fmt: skip
        self._requests = Counter(
            "nexus_requests_total", "Answered /ask requests by outcome kind", ["kind"], registry=r
        )
        self._cache_lookups = Counter(
            "nexus_cache_lookups_total",
            "Semantic cache lookups; result is hit, miss, or skipped (personal identifier)",
            ["result"],
            registry=r,
        )
        self._routed = Counter(
            "nexus_routed_total", "Requests that reached routing, by chosen tier", ["tier"],
            registry=r,
        )  # fmt: skip
        self._escalations = Counter(
            "nexus_escalations_total", "Small-model drafts that failed the gate and went to strong",
            registry=r,
        )  # fmt: skip
        self._small_resolved = Counter(
            "nexus_small_resolved_total",
            "Small-routed requests answered by the small model on the first try",
            registry=r,
        )
        self._no_evidence = Counter(
            "nexus_no_evidence_total",
            "Questions refused because no retrieved clause was relevant enough",
            registry=r,
        )
        self._errors = Counter(
            "nexus_errors_total", "Errors and degraded outcomes by type", ["type"], registry=r
        )
        self._tokens = Counter(
            "nexus_tokens_total", "Estimated tokens by direction and tier", ["direction", "tier"],
            registry=r,
        )  # fmt: skip
        self._cost = Counter(
            "nexus_cost_estimate_usd_total", "Estimated model cost in USD by tier", ["tier"],
            registry=r,
        )  # fmt: skip
        self._breaker = Gauge(
            "nexus_circuit_breaker_state",
            "Circuit breaker per dependency: 0 closed, 1 half-open, 2 open",
            ["dependency"],
            registry=r,
        )
        self._state = dict.fromkeys(DEPENDENCIES, 0)
        for dependency in DEPENDENCIES:  # no breaker exists yet; report closed until one does
            self.set_circuit_state(dependency, "closed")

    # ---- recording ---------------------------------------------------------------------------

    def record_node_latency(self, node: str, seconds: float) -> None:
        self._node_latency.labels(node).observe(seconds)
        self.stats.histogram("nexus.node.latency", seconds, {"node": node})

    def record_request_latency(self, seconds: float) -> None:
        self._request_latency.observe(seconds)
        self.stats.histogram("nexus.request.latency", seconds)

    def record_request(self, kind: str) -> None:
        self._requests.labels(kind).inc()
        self.stats.increment("nexus.requests", 1, {"kind": kind})

    def record_cache_lookup(self, result: Literal["hit", "miss", "skipped"]) -> None:
        self._cache_lookups.labels(result).inc()
        self.stats.increment("nexus.cache.lookups", 1, {"result": result})

    def record_routed(self, tier: str) -> None:
        self._routed.labels(tier).inc()
        self.stats.increment("nexus.routed", 1, {"tier": tier})

    def record_escalation(self) -> None:
        self._escalations.inc()
        self.stats.increment("nexus.escalations")

    def record_small_resolved(self) -> None:
        self._small_resolved.inc()
        self.stats.increment("nexus.small_resolved")

    def record_no_evidence(self) -> None:
        self._no_evidence.inc()
        self.stats.increment("nexus.no_evidence")

    def record_error(self, kind: str) -> None:
        self._errors.labels(kind).inc()
        self.stats.increment("nexus.errors", 1, {"type": kind})

    def record_usage(self, usage: "Usage") -> None:
        """Estimated tokens and cost of one model call."""
        for direction, count in (("in", usage.tokens_in), ("out", usage.tokens_out)):
            self._tokens.labels(direction, usage.tier).inc(count)
            self.stats.increment(
                "nexus.tokens", count, {"direction": direction, "tier": usage.tier}
            )
        self._cost.labels(usage.tier).inc(usage.cost_usd)
        self.stats.increment("nexus.cost.estimate_usd", usage.cost_usd, {"tier": usage.tier})

    def set_circuit_state(self, dependency: str, state: CircuitState) -> None:
        """For the resilience layer to call whenever a breaker changes state."""
        self._state[dependency] = _STATE_VALUE[state]
        self._breaker.labels(dependency).set(_STATE_VALUE[state])
        self.stats.gauge(
            "nexus.circuit_breaker.state", _STATE_VALUE[state], {"dependency": dependency}
        )

    def report_circuit_states(self) -> None:
        """Re-send every breaker's state, so Datadog sees a gauge even when nothing changed."""
        for dependency, value in self._state.items():
            self.stats.gauge("nexus.circuit_breaker.state", value, {"dependency": dependency})

    # ---- reading -----------------------------------------------------------------------------

    def value(self, name: str, **labels: str) -> float:
        """Current value of one series, 0 if it has not been written. Handy in tests and logs."""
        found = self.registry.get_sample_value(name, labels)
        return found or 0.0

    def render(self) -> bytes:
        return generate_latest(self.registry)
