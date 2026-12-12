"""One method per graph node. Each returns only the state keys it changes."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

from nexus.cache.guarded import GuardedCache
from nexus.guardrails import run_input_guardrails
from nexus.guardrails.pipeline import REFUSALS
from nexus.ingestion.interfaces import Embedder
from nexus.ingestion.scope import MetadataFilter
from nexus.models.factory import ModelSet
from nexus.models.interface import LLM, Completion, ModelError
from nexus.observability.metrics import Metrics
from nexus.orchestrator.clarity import follow_up_for
from nexus.orchestrator.state import PipelineState
from nexus.orchestrator.usage import estimate_usage
from nexus.quality.cascade import HANDOFF_MESSAGE, Attempt
from nexus.quality.gate import QualityGate
from nexus.retrieval.models import RetrievedChunk
from nexus.retrieval.retriever import HybridRetriever
from nexus.routing.budget import ContextAssembler
from nexus.routing.router import RuleRouter
from nexus.settings import Settings

_CITATION = re.compile(r"\[([A-Z]{2}-\d{3}) (\d+(?:\.\d+)*)\]")

NO_EVIDENCE_TEXT = (
    "I couldn't find this in the policies available to you. If you expect a policy to cover it, "
    "check with the policy team or ask a colleague with wider access."
)
DEGRADED_INTRO = "I can't generate an answer right now. These are the most relevant policy clauses:"
NO_CONTEXT_ERROR = (
    "I can't answer right now: the answering models are unavailable and no policy clauses "
    "were found to show instead. Please try again shortly."
)


def today() -> str:
    return date.today().isoformat()


def cache_scope(s: PipelineState) -> str:
    """Cache entries are shared only between askers who would see the same documents: the same
    access group and the same state (a state-scoped policy can change the answer)."""
    return f"{s['access_group']}:{s.get('state') or 'national'}"


@dataclass(frozen=True)
class Deps:
    settings: Settings
    embedder: Embedder
    cache: GuardedCache
    retriever: HybridRetriever
    assembler: ContextAssembler
    router: RuleRouter
    models: ModelSet
    gate: QualityGate
    pii_action: str = "redact"
    metrics: Metrics = field(default_factory=Metrics)


def _link(chunk: RetrievedChunk) -> str:
    return f"policy://{chunk.doc_id}/v{chunk.chunk.version}#{chunk.clause_no}"


class Nodes:
    def __init__(self, deps: Deps) -> None:
        self.d = deps

    def _model(self, tier: str) -> LLM:
        return self.d.models.small if tier == "small" else self.d.models.strong

    def _call(self, tier: str, s: PipelineState) -> Completion:
        """One model call. Raises ModelError if the model fails."""
        prompt = s["prompt"]
        return self._model(tier).generate(
            prompt.system, prompt.user, self.d.assembler.answer_reserve
        )

    # ---- front of the pipeline -------------------------------------------------------------

    def guard(self, s: PipelineState) -> PipelineState:
        result = run_input_guardrails(
            s["question"],
            pii_action=self.d.pii_action,  # type: ignore[arg-type]
            access_group=s["access_group"],
        )
        update: PipelineState = {
            "text": result.text,
            "guardrails": result.outcomes,
            "personal": any(o.check == "pii" and o.action != "pass" for o in result.outcomes),
            "refusal_reason": result.reason,
        }
        if result.reason is not None:
            update.update(kind="refusal", answer=REFUSALS[result.reason], reason=result.reason)
        return update

    def embed(self, s: PipelineState) -> PipelineState:
        return {"vector": self.d.embedder.embed([s["text"]])[0]}

    def cache_lookup(self, s: PipelineState) -> PipelineState:
        if s["personal"]:  # the redacted text no longer shows it, so the flag decides
            self.d.metrics.record_cache_lookup("skipped")
            return {"cache_hit": False}
        hit = self.d.cache.lookup(s["text"], s["vector"], cache_scope(s))
        if hit is None:
            self.d.metrics.record_cache_lookup("miss")
            return {"cache_hit": False}
        self.d.metrics.record_cache_lookup("hit")
        return {"cache_hit": True, "kind": "answer", "answer": hit.answer, "reason": None}

    def clarity(self, s: PipelineState) -> PipelineState:
        follow_up = follow_up_for(s["text"], self.d.settings.sensitive_topics)
        if follow_up is None:
            return {"follow_up": None}
        return {
            "follow_up": follow_up,
            "kind": "clarification",
            "answer": follow_up,
            "reason": "unclear_product",
        }

    def retrieve(self, s: PipelineState) -> PipelineState:
        where = MetadataFilter(state=s.get("state"), as_of=self.d.settings.as_of_date or today())
        fused = self.d.retriever.search(s["text"], s["access_group"], s["vector"], where)
        return {"fused": fused}

    def rerank(self, s: PipelineState) -> PipelineState:
        chunks = self.d.retriever.rerank(s["text"], s["fused"])
        top = max((c.rerank_score for c in chunks), default=0.0)
        if top >= (self.d.settings.evidence_min_score or 0.0):
            return {"chunks": chunks, "no_evidence": False}
        # Nothing relevant enough. This is also what an access-restricted answer looks like to
        # the asker, because the restricted chunks were filtered out of retrieval. The reply
        # must not hint that anything was hidden, and no model runs, so nothing can be invented.
        self.d.metrics.record_no_evidence()
        return {
            "chunks": chunks,
            "no_evidence": True,
            "kind": "refusal",
            "answer": NO_EVIDENCE_TEXT,
            "reason": "no_evidence",
            "cacheable": False,
        }

    def budget(self, s: PipelineState) -> PipelineState:
        # BudgetError is not caught here: it reaches the gateway, which returns a clear 413.
        prompt = self.d.assembler.assemble(s["text"], s["chunks"], (), s["access_group"])
        return {"prompt": prompt}

    def route(self, s: PipelineState) -> PipelineState:
        route = self.d.router.route(s["text"], s["prompt"].chunks, s["access_group"])
        self.d.metrics.record_routed(route.tier)
        return {"route": route, "tried": [], "down": [], "fault": None}

    # ---- generation, gate, cascade, fault --------------------------------------------------

    def _attempt(self, tier: str, s: PipelineState) -> PipelineState:
        """Call one tier. On success returns the draft and its usage; on ModelError, the fault."""
        try:
            done = self._call(tier, s)
        except ModelError as exc:
            self.d.metrics.record_error("model_error")
            return {"down": [*s["down"], tier], "fault": f"{tier}: {exc}"}
        prompt = s["prompt"]
        usage = estimate_usage(
            tier,
            done.model,
            prompt.system,
            prompt.user,
            done.text,
            self.d.assembler.tokenizer,
            self.d.settings.price_per_1k_tokens,
        )
        self.d.metrics.record_usage(usage)
        return {
            "draft": done.text,
            "draft_model": done.model,
            "draft_tier": tier,
            "tried": [*s["tried"], tier],
            "fault": None,
            "usage": [usage],
        }

    def generate(self, s: PipelineState) -> PipelineState:
        return self._attempt(s["route"].tier, s)

    def fault(self, s: PipelineState) -> PipelineState:
        """Rung 4 of the fault ladder: try the model tier not yet used, else go degraded."""
        spare = [t for t in ("strong", "small") if t not in s["tried"] and t not in s["down"]]
        if not spare:
            return {"fault": s.get("fault") or "no backup model available"}
        return self._attempt(spare[0], s)

    def quality_gate(self, s: PipelineState) -> PipelineState:
        result = self.d.gate.check(s["draft"], s["prompt"].chunks)
        update: PipelineState = {
            "gate": result,
            "attempts": [Attempt(s["draft_model"], result)],
        }
        if result.passed:
            if s["route"].tier == "small" and s["draft_tier"] == "small":
                self.d.metrics.record_small_resolved()
            update.update(
                kind="answer", answer=s["draft"], reason=None, cacheable=not s["personal"]
            )
        return update

    def cascade(self, s: PipelineState) -> PipelineState:
        """The draft failed the gate: retry the same context with the strong model."""
        if "strong" in s["tried"]:  # the strong model already failed the gate
            return self._unverified(s)
        if "strong" in s["down"]:
            return {"fault": s.get("fault") or "strong: unavailable"}
        self.d.metrics.record_escalation()
        update = self._attempt("strong", s)
        if update["fault"]:
            return update
        result = self.d.gate.check(update["draft"], s["prompt"].chunks)
        update["gate"] = result
        update["attempts"] = [Attempt(update["draft_model"], result)]
        if result.passed:
            update.update(
                kind="answer", answer=update["draft"], reason=None, cacheable=not s["personal"]
            )
            return update
        update.update(self._unverified(s))
        return update

    def _unverified(self, s: PipelineState) -> PipelineState:
        """Both models failed the gate: refuse with a handoff. Never cached."""
        return {
            "kind": "refusal",
            "answer": f"{HANDOFF_MESSAGE} Correlation ID: {s['correlation_id']}.",
            "reason": "unverified_answer",
            "cacheable": False,
        }

    def degraded(self, s: PipelineState) -> PipelineState:
        """Rung 5: no generation; show the top retrieved clauses. Rung 6 if there are none."""
        chunks = s["prompt"].chunks
        if not chunks:
            return {"kind": "error", "answer": NO_CONTEXT_ERROR, "reason": "no_context"}
        lines = [f"- [{c.doc_id} {c.clause_no}] {c.chunk.text}" for c in chunks[:3]]
        return {
            "kind": "degraded",
            "answer": "\n".join([DEGRADED_INTRO, *lines]),
            "reason": "model_unavailable",
            "degraded_chunks": list(chunks[:3]),
            "cacheable": False,
        }

    # ---- end of the pipeline ---------------------------------------------------------------

    def respond(self, s: PipelineState) -> PipelineState:
        kind = s["kind"]
        chunks = s["prompt"].chunks if "prompt" in s else ()
        if kind == "answer" and not s.get("cache_hit"):
            citations = self._citations(s["answer"], chunks)
            model: str | None = s["draft_model"]
        elif kind == "answer":  # a cache hit: only the answer text is known
            citations = self._citations(s["answer"], ())
            model = None
        elif kind == "degraded":
            citations = [self._cite(c) for c in s["degraded_chunks"]]
            model = None
        else:
            citations, model = [], None
        return {"citations": citations, "model": model, "cacheable": s.get("cacheable", False)}

    def cache_store(self, s: PipelineState) -> PipelineState:
        cited = {c["doc_id"] for c in s["citations"] if c["doc_id"]}
        self.d.cache.store(
            s["text"],
            s["vector"],
            s["answer"],
            cache_scope(s),
            sorted(cited),  # nothing cited means nothing to invalidate on, so it is not stored
            kind=s["kind"],
        )
        return {}

    # ---- helpers ---------------------------------------------------------------------------

    @staticmethod
    def _cite(chunk: RetrievedChunk) -> dict[str, str | None]:
        return {"doc_id": chunk.doc_id, "clause_no": chunk.clause_no, "link": _link(chunk)}

    @staticmethod
    def _citations(answer: str, chunks: Sequence[RetrievedChunk]) -> list[dict[str, str | None]]:
        by_key = {(c.doc_id, c.clause_no): c for c in chunks}
        out: list[dict[str, str | None]] = []
        for doc_id, clause_no in dict.fromkeys(_CITATION.findall(answer)):
            chunk = by_key.get((doc_id, clause_no))
            out.append(
                {
                    "doc_id": doc_id,
                    "clause_no": clause_no,
                    "link": _link(chunk) if chunk else None,
                }
            )
        return out
