"""Span attributes for the graph. Only ids, counts, scores and codes: never question text,
answer text, document text or customer identifiers."""

from collections.abc import Mapping
from typing import Any

from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

from nexus.guardrails.pii import find_pii
from nexus.orchestrator.state import PipelineState

Attrs = dict[str, Any]
_K = OpenInferenceSpanKindValues

NODE_KIND: dict[str, _K] = {
    "guard": _K.GUARDRAIL,
    "classify_question": _K.CHAIN,
    "credit_score_lookup": _K.TOOL,
    "embed": _K.EMBEDDING,
    "cache_lookup": _K.TOOL,
    "clarity": _K.CHAIN,
    "retrieve": _K.RETRIEVER,
    "rerank": _K.RERANKER,
    "budget": _K.CHAIN,
    "route": _K.CHAIN,
    "generate": _K.LLM,
    "quality_gate": _K.EVALUATOR,
    "cascade": _K.LLM,
    "fault": _K.LLM,
    "degraded": _K.CHAIN,
    "respond": _K.CHAIN,
    "cache_store": _K.TOOL,
}
ROOT_KIND = _K.CHAIN.value


def _retrieval(chunks: list[Any]) -> Attrs:
    attrs: Attrs = {
        "retrieval.doc_ids": [c.doc_id for c in chunks],
        "retrieval.scores": [round(c.rerank_score, 4) for c in chunks],
    }
    for i, c in enumerate(chunks):
        prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.{i}"
        attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_ID}"] = f"{c.doc_id} {c.clause_no}"
        attrs[f"{prefix}.{DocumentAttributes.DOCUMENT_SCORE}"] = round(c.rerank_score, 4)
    return attrs


def _usage(update: Mapping[str, Any]) -> Attrs:
    usage = update.get("usage")
    if not usage:
        return {}
    u = usage[-1]
    return {
        "model.name": u.model,
        "model.tier": u.tier,
        "tokens.in": u.tokens_in,
        "tokens.out": u.tokens_out,
        "cost.estimate_usd": round(u.cost_usd, 6),
        SpanAttributes.LLM_MODEL_NAME: u.model,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: u.tokens_in,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: u.tokens_out,
    }


def node_attributes(name: str, state: PipelineState, update: Mapping[str, Any]) -> Attrs:
    """Attributes for one node's span, from what the node returned."""
    attrs: Attrs = {SpanAttributes.OPENINFERENCE_SPAN_KIND: NODE_KIND[name].value}
    if name == "guard":
        attrs["guard.blocked"] = bool(update.get("refusal_reason"))
        attrs["guard.pii_redacted"] = bool(update.get("personal"))
    elif name == "classify_question":
        # Labels and codes only: never the customer id or the question.
        attrs["route.pipeline"] = update.get("pipeline", "policy")
        attrs["customer.mixed"] = bool(update.get("mixed"))
        attrs["customer.refused"] = bool(update.get("refusal_reason"))
    elif name == "credit_score_lookup":
        attrs["customer.lookup_ok"] = not update.get("customer_error")
        if update.get("customer_error"):
            attrs["customer.error_code"] = update["customer_error"]
    elif name == "cache_lookup":
        attrs["cache.hit"] = bool(update.get("cache_hit"))
    elif name == "clarity":
        attrs["clarity.asked"] = bool(update.get("follow_up"))
    elif name == "retrieve":
        attrs["retrieval.candidates"] = len(update.get("fused", ()))
    elif name == "rerank":
        attrs.update(_retrieval(update.get("chunks", [])))
        attrs["evidence.sufficient"] = not update.get("no_evidence", False)
    elif name == "budget":
        record = update["prompt"].record
        attrs["budget.prompt_tokens"] = record.prompt_tokens
        attrs["budget.kept"] = len(record.kept)
        attrs["budget.dropped"] = len(record.dropped)
        attrs["budget.history"] = record.history
    elif name == "route":
        attrs["route.tier"] = update["route"].tier
        attrs["route.reason"] = update["route"].reason
    elif name in ("generate", "cascade", "fault"):
        attrs.update(_usage(update))
        attrs["model.error"] = bool(update.get("fault"))
        if name == "fault":
            attrs["fallback.used"] = update.get("fault") is None  # a backup model answered
        if "gate" in update:
            attrs["gate.faithful"] = update["gate"].passed
    elif name == "quality_gate":
        attrs["gate.faithful"] = update["gate"].passed
        attrs["gate.reasons"] = len(update["gate"].reasons)
    elif name == "degraded":
        attrs["degraded.clauses"] = len(update.get("degraded_chunks", ()))
    elif name == "respond":
        attrs["answer.kind"] = state["kind"]
        attrs["citations.count"] = len(update.get("citations", ()))
    return attrs


def request_attributes(final: PipelineState) -> Attrs:
    """The summary on the request's parent span."""
    session = final["session_id"]
    usage = final.get("usage", [])
    attrs: Attrs = {
        "session.id": "[redacted]" if find_pii(session) else session,  # opaque, client-chosen
        "user.group": final["access_group"],
        "route.pipeline": final.get("pipeline", "policy"),
        "cache.hit": final["cache_hit"],
        "answer.kind": final["kind"],
        "fallback.used": "fault" in final["steps"],
        "tokens.in": sum(u.tokens_in for u in usage),
        "tokens.out": sum(u.tokens_out for u in usage),
        "cost.estimate_usd": round(sum(u.cost_usd for u in usage), 6),
    }
    if final.get("route"):
        attrs["route.tier"] = final["route"].tier
        attrs["route.reason"] = final["route"].reason
    if final.get("model"):
        attrs["model.name"] = final["model"]
    if final.get("attempts"):
        attrs["gate.faithful"] = final["attempts"][-1].gate.passed
    used = final["prompt"].chunks if final.get("prompt") else final.get("chunks")
    if used:
        attrs.update(_retrieval(list(used)))
    return attrs
