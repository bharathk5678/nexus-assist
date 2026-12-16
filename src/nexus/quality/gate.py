"""Faithfulness gate: the answer may only state numbers and cite clauses that were retrieved."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from nexus.models.interface import NO_ANSWER_TEXT
from nexus.observability.tracing import step
from nexus.retrieval.models import RetrievedChunk

_BRACKET = re.compile(r"\[[^\]]*\]")
_CITATION = re.compile(r"^\[([A-Z]{2}-\d{3}) (\d+(?:\.\d+)*)\]$")
_DOC_ID = re.compile(r"\b[A-Z]{2}-\d{3}\b")
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: tuple[str, ...] = ()  # codes with ids and numbers only, never question text


class QualityGate(Protocol):
    def check(
        self, answer: str, chunks: Sequence[RetrievedChunk], extra_context: str = ""
    ) -> GateResult: ...


def _normalise(raw: str) -> str:
    """'750,000' and '750000' match; so do '1.25' and '1.250'."""
    return format(Decimal(raw.replace(",", "")).normalize(), "f")


def numbers_in(text: str) -> set[str]:
    return {_normalise(m) for m in _NUMBER.findall(text)}


class FaithfulnessGate:
    """Checks, in order: citations are well formed and point at retrieved clauses; every number
    (outside citations) appears in the retrieved text; the answer cites something unless it says
    it cannot answer. Number words ("twelve") are not checked."""

    def check(
        self, answer: str, chunks: Sequence[RetrievedChunk], extra_context: str = ""
    ) -> GateResult:
        """`extra_context` is a second trusted source, the customer data block: its numbers
        (the credit score, the date) are valid in the answer, and an answer that states one of
        them needs no policy citation."""
        with step("quality.gate", chunks=len(chunks)) as span:
            reasons = self._reasons(answer, chunks, extra_context)
            span.set_attribute("gate.passed", not reasons)
            span.set_attribute("gate.reasons", len(reasons))
            return GateResult(not reasons, tuple(reasons))

    def _reasons(
        self, answer: str, chunks: Sequence[RetrievedChunk], extra_context: str = ""
    ) -> list[str]:
        reasons: list[str] = []
        retrieved = {(c.doc_id, c.clause_no) for c in chunks}

        cited = 0
        for bracket in _BRACKET.findall(answer):
            match = _CITATION.match(bracket)
            if not match:
                reasons.append(f"malformed_citation:{bracket}")
            elif (match[1], match[2]) not in retrieved:
                reasons.append(f"citation_not_retrieved:{match[1]} {match[2]}")
            else:
                cited += 1

        context_numbers = numbers_in(" ".join(c.chunk.text for c in chunks))
        extra_numbers = numbers_in(extra_context)
        prose = _DOC_ID.sub(" ", _BRACKET.sub(" ", answer))
        stated = numbers_in(prose)
        for number in sorted(stated - context_numbers - extra_numbers):
            reasons.append(f"number_not_in_context:{number}")

        from_extra = bool(extra_numbers & stated)  # states a value from the customer data
        if cited == 0 and not from_extra and NO_ANSWER_TEXT not in answer and not reasons:
            reasons.append("no_citation")
        return reasons
