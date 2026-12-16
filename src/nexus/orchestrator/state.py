"""The typed state that flows through the graph."""

import operator
from typing import Annotated, Literal, TypedDict

from nexus.customer.models import CreditScore, DataKind, Pipeline
from nexus.guardrails.models import Outcome
from nexus.ingestion.interfaces import Vector
from nexus.orchestrator.usage import Usage
from nexus.quality.cascade import Attempt
from nexus.quality.gate import GateResult
from nexus.retrieval.models import Fused, RetrievedChunk
from nexus.routing.budget import AssembledPrompt
from nexus.routing.router import Route

Kind = Literal["answer", "refusal", "clarification", "degraded", "error"]


class PipelineState(TypedDict, total=False):
    # Inputs
    question: str
    session_id: str
    user_id: str
    access_group: str
    state: str | None  # the asker's state, for state-scoped policies; None: national only
    correlation_id: str
    customer_id: str | None  # sent with the request, or found in the question by classify_question

    # guard
    text: str  # the question after redaction; everything downstream uses this
    guardrails: tuple[Outcome, ...]
    personal: bool  # an identifier was redacted: the cache is skipped both ways
    refusal_reason: str | None

    # classify_question, credit_score_lookup: the customer-data path. Nothing here is ever put in a
    # span, a log line or the cache. `text` is masked from classify_question on.
    pipeline: Pipeline  # policy (the default) or customer
    mixed: bool  # a customer question that also needs policy clauses
    data_kind: DataKind
    mask_map: dict[str, str]  # placeholder -> original value
    customer_context: CreditScore | None
    customer_block: str  # the masked "Customer data" text in the prompt
    customer_error: str | None  # code of a failed lookup

    # embed, cache_lookup, clarity
    vector: Vector
    cache_hit: bool
    follow_up: str | None

    # retrieve, rerank, budget, route
    fused: list[Fused]
    chunks: list[RetrievedChunk]
    no_evidence: bool  # top rerank score below the evidence floor
    prompt: AssembledPrompt
    route: Route

    # generate, fault, quality_gate, cascade
    draft: str
    draft_model: str
    draft_tier: str
    tried: list[str]  # tiers that returned a draft
    down: list[str]  # tiers that raised ModelError
    fault: str | None
    gate: GateResult
    attempts: Annotated[list[Attempt], operator.add]
    usage: Annotated[list[Usage], operator.add]

    # Outcome, set by whichever node ends the request
    kind: Kind
    answer: str
    reason: str | None
    cacheable: bool
    degraded_chunks: list[RetrievedChunk]

    # respond
    citations: list[dict[str, str | None]]
    model: str | None
    steps: Annotated[list[str], operator.add]
