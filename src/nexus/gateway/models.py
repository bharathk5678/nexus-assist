"""Request and response bodies for /ask."""

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(pattern=r"^[A-Za-z0-9_.:-]{1,64}$")
    state: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")  # e.g. "NC"
    customer_id: str | None = Field(default=None, pattern=r"^CUST-\d{6}$")  # for customer data


class OutcomeOut(BaseModel):
    check: str
    action: str
    detail: str = ""


class CitationOut(BaseModel):
    doc_id: str
    clause_no: str
    link: str | None = None


class RouteOut(BaseModel):
    tier: str
    reason: str


class AskResponse(BaseModel):
    correlation_id: str
    kind: Literal["answer", "refusal", "clarification", "degraded", "error"]
    answer: str
    citations: list[CitationOut]
    route: RouteOut | None = None  # None when no model was routed (cache hit, refusal, ...)
    model: str | None = None  # the model whose answer was returned
    cache_hit: bool
    steps: list[str]  # graph nodes visited, in order
    reason: str | None = None  # why it is not a plain answer
    guardrails: list[OutcomeOut]
