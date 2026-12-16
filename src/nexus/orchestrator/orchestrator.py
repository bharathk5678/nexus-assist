"""The orchestrator: runs one question through the graph and returns a plain result."""

from dataclasses import dataclass

from nexus.guardrails.models import Outcome
from nexus.observability.metrics import Metrics
from nexus.orchestrator.graph import build_graph
from nexus.orchestrator.nodes import Deps, Nodes
from nexus.orchestrator.state import Kind, PipelineState
from nexus.orchestrator.telemetry import Attrs, request_attributes
from nexus.routing.router import Route


@dataclass(frozen=True)
class Citation:
    doc_id: str
    clause_no: str
    link: str | None  # None when the answer came from the cache and the version is not known


@dataclass(frozen=True)
class AskResult:
    kind: Kind
    answer: str
    reason: str | None
    citations: tuple[Citation, ...]
    route: Route | None
    model: str | None
    cache_hit: bool
    steps: tuple[str, ...]
    guardrails: tuple[Outcome, ...]
    correlation_id: str
    retrieved_doc_ids: tuple[str, ...]  # documents in the retrieved top-k; empty on a cache hit
    gate_passed: bool | None  # last quality-gate result; None if no gate ran (cache hit, refusal)
    trace_attributes: Attrs  # summary for the request's parent span
    pipeline: str = "policy"  # which path answered: policy or customer


class Orchestrator:
    def __init__(self, deps: Deps) -> None:
        self.metrics: Metrics = deps.metrics
        self._graph = build_graph(Nodes(deps), deps.metrics)

    def ask(
        self,
        question: str,
        *,
        session_id: str,
        user_id: str,
        access_group: str,
        correlation_id: str,
        state: str | None = None,
        customer_id: str | None = None,
    ) -> AskResult:
        initial: PipelineState = {
            "question": question,
            "session_id": session_id,
            "user_id": user_id,
            "access_group": access_group,
            "state": state,
            "correlation_id": correlation_id,
            "customer_id": customer_id,
            "cache_hit": False,
            "cacheable": False,
            "steps": [],
            "attempts": [],
            "usage": [],
        }
        final: PipelineState = self._graph.invoke(initial)
        self._count_outcome(final)
        return AskResult(
            kind=final["kind"],
            answer=final["answer"],
            reason=final.get("reason"),
            citations=tuple(Citation(**c) for c in final["citations"]),  # type: ignore[arg-type]
            route=final.get("route"),
            model=final["model"],
            cache_hit=final["cache_hit"],
            steps=tuple(final["steps"]),
            guardrails=final.get("guardrails", ()),
            correlation_id=correlation_id,
            retrieved_doc_ids=tuple(dict.fromkeys(c.doc_id for c in final.get("chunks", ()))),
            gate_passed=final["attempts"][-1].gate.passed if final.get("attempts") else None,
            trace_attributes=request_attributes(final),
            pipeline=final.get("pipeline", "policy"),
        )

    def _count_outcome(self, final: PipelineState) -> None:
        self.metrics.record_request(final["kind"])
        if final["kind"] == "degraded":
            self.metrics.record_error("degraded_answer")
        elif final.get("reason") == "unverified_answer":
            self.metrics.record_error("unverified_answer")
        elif final["kind"] == "error":
            self.metrics.record_error("no_context")
