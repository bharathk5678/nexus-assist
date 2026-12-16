"""The LangGraph graph. Nodes match CLAUDE.md's request flow, plus fault and degraded."""

import time
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from nexus.observability.metrics import Metrics
from nexus.observability.tracing import step
from nexus.orchestrator.nodes import Nodes
from nexus.orchestrator.state import PipelineState
from nexus.orchestrator.telemetry import node_attributes

NODE_NAMES = (
    "guard",
    "classify_question",
    "credit_score_lookup",
    "embed",
    "cache_lookup",
    "clarity",
    "retrieve",
    "rerank",
    "budget",
    "route",
    "generate",
    "quality_gate",
    "cascade",
    "fault",
    "degraded",
    "respond",
    "cache_store",
)


def _traced(
    name: str, fn: Callable[[PipelineState], PipelineState], metrics: Metrics
) -> Callable[..., Any]:
    """Wrap a node: a span with its attributes, a latency observation, and its name in `steps`."""

    def run(state: PipelineState) -> PipelineState:
        started = time.perf_counter()
        try:
            with step(
                f"orchestrator.{name}", access_group=state.get("access_group", "unknown")
            ) as span:
                update = fn(state)
                span.set_attributes(node_attributes(name, state, update))
        finally:  # a node that raises (for example BudgetError) is still timed
            metrics.record_node_latency(name, time.perf_counter() - started)
        return {**update, "steps": [name]}

    return run


# Conditional edges: each returns the name of the next node.


def _after_guard(s: PipelineState) -> str:
    return "respond" if s.get("refusal_reason") else "classify_question"


def _after_classify(s: PipelineState) -> str:
    if s.get("refusal_reason"):  # not permitted, or data that has no tool
        return "respond"
    if s.get("pipeline") != "customer":
        return "embed"  # the policy path, unchanged
    return "credit_score_lookup" if s.get("customer_id") else "clarity"  # no id: ask for it


def _after_lookup(s: PipelineState) -> str:
    if s.get("customer_error"):
        return "respond"  # "I can't retrieve the credit score right now", with a handoff
    return "embed" if s.get("mixed") else "budget"  # mixed: policy retrieval comes next


def _after_cache_lookup(s: PipelineState) -> str:
    return "respond" if s["cache_hit"] else "clarity"


def _after_clarity(s: PipelineState) -> str:
    return "respond" if s["follow_up"] else "retrieve"


def _after_rerank(s: PipelineState) -> str:
    return "respond" if s["no_evidence"] else "budget"


def _after_model_call(s: PipelineState) -> str:
    return "fault" if s["fault"] else "quality_gate"


def _after_fault(s: PipelineState) -> str:
    return "degraded" if s["fault"] else "quality_gate"


def _after_gate(s: PipelineState) -> str:
    return "respond" if s["gate"].passed else "cascade"


def _after_cascade(s: PipelineState) -> str:
    return "fault" if s["fault"] else "respond"


def _after_respond(s: PipelineState) -> str:
    return "cache_store" if s["cacheable"] else END


def build_graph(nodes: Nodes, metrics: Metrics) -> Any:
    graph = StateGraph(PipelineState)
    for name in NODE_NAMES:
        graph.add_node(name, _traced(name, getattr(nodes, name), metrics))

    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", _after_guard, ["respond", "classify_question"])
    graph.add_conditional_edges(
        "classify_question", _after_classify, ["respond", "embed", "credit_score_lookup", "clarity"]
    )
    graph.add_conditional_edges(
        "credit_score_lookup", _after_lookup, ["respond", "embed", "budget"]
    )
    graph.add_edge("embed", "cache_lookup")
    graph.add_conditional_edges("cache_lookup", _after_cache_lookup, ["respond", "clarity"])
    graph.add_conditional_edges("clarity", _after_clarity, ["respond", "retrieve"])
    graph.add_edge("retrieve", "rerank")
    graph.add_conditional_edges("rerank", _after_rerank, ["respond", "budget"])
    graph.add_edge("budget", "route")
    graph.add_edge("route", "generate")
    graph.add_conditional_edges("generate", _after_model_call, ["fault", "quality_gate"])
    graph.add_conditional_edges("fault", _after_fault, ["degraded", "quality_gate"])
    graph.add_conditional_edges("quality_gate", _after_gate, ["respond", "cascade"])
    graph.add_conditional_edges("cascade", _after_cascade, ["fault", "respond"])
    graph.add_edge("degraded", "respond")
    graph.add_conditional_edges("respond", _after_respond, ["cache_store", END])
    graph.add_edge("cache_store", END)
    return graph.compile()
