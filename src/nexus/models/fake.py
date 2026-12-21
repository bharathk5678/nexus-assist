"""Deterministic fake models. They answer by quoting clauses from the assembled context.

The user message layout comes from `routing.budget`: clause blocks of the form
`[DOC-ID 2.1] Section title\\nclause text`, then `Question: ...`.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from nexus.ingestion.text import tokenize
from nexus.models.interface import NO_ANSWER_TEXT, Completion

_BLOCK = re.compile(r"^\[([A-Z]{2}-\d{3}) (\d+(?:\.\d+)*)\][^\n]*\n(.*)$", re.DOTALL)
_CUSTOMER_LINE = re.compile(r"- Credit score for (\S+): (\d+) \(as of ([\d-]+)\)")
_STOP = frozenset({"a", "an", "the", "is", "are", "of", "to", "for", "and", "or", "in", "what"})

# A question with a second part ("... and how old ...", "... and does it cost ...").
DEFAULT_MULTI_PART_PATTERNS = (r"\b(?:and|also)\s+(?:what|how|does|do|can|is|are|when|why)\b",)


@dataclass(frozen=True)
class Clause:
    doc_id: str
    clause_no: str
    text: str


def parse_context(user: str) -> tuple[str, list[Clause]]:
    """Split the assembled user message into the question and the clause blocks."""
    head, _, question = user.rpartition("Question: ")
    clauses = []
    if "Policy clauses:\n" in head:
        body = head.split("Policy clauses:\n", 1)[1]
        for block in body.strip().split("\n\n"):
            match = _BLOCK.match(block.strip())
            if match:
                clauses.append(Clause(match[1], match[2], match[3].strip()))
    return question.strip(), clauses


def customer_sentence(user: str) -> str:
    """The sentence stating the looked-up score, or "" when the prompt has no customer data."""
    match = _CUSTOMER_LINE.search(user)
    if not match:
        return ""
    return f"The credit score on file for {match[1]} is {match[2]} (as of {match[3]})."


def _overlap(question: str, clause: Clause) -> float:
    q = {t for t in tokenize(question) if t not in _STOP}
    c = set(tokenize(clause.text))
    return len(q & c) / len(q) if q else 0.0


def best_clauses(question: str, clauses: Sequence[Clause], n: int) -> list[Clause]:
    """Top n by word overlap; ties keep context order (which is retrieval rank)."""
    ranked = sorted(enumerate(clauses), key=lambda p: (-_overlap(question, p[1]), p[0]))
    return [c for _, c in ranked[:n] if _overlap(question, c) > 0]


def _quote(clause: Clause) -> str:
    return f"{clause.text} [{clause.doc_id} {clause.clause_no}]"


class FakeStrongModel:
    """Quotes the two best-matching clauses, so both parts of a two-part question are covered."""

    name = "fake-strong"

    def generate(self, system: str, user: str, max_tokens: int) -> Completion:
        question, clauses = parse_context(user)
        best = best_clauses(question, clauses, 2)
        parts = [customer_sentence(user), *(_quote(c) for c in best)]
        text = " ".join(p for p in parts if p) or NO_ANSWER_TEXT
        return Completion(text, self.name)


class FakeSmallModel:
    """Quotes the best clause. On questions matching `wrong_patterns` it also states a number
    that is not in the context, so the quality gate and the cascade have something to catch."""

    name = "fake-small"

    def __init__(self, wrong_patterns: Sequence[str] = DEFAULT_MULTI_PART_PATTERNS) -> None:
        self._patterns = [re.compile(p, re.IGNORECASE) for p in wrong_patterns]

    def generate(self, system: str, user: str, max_tokens: int) -> Completion:
        question, clauses = parse_context(user)
        best = best_clauses(question, clauses, 1)
        known = customer_sentence(user)
        if not best:
            return Completion(known or NO_ANSWER_TEXT, self.name)
        text = f"{known} {_quote(best[0])}".strip()
        if any(p.search(question) for p in self._patterns):
            top = best[0]
            text += f" The second limit is {_absent_number(user)} [{top.doc_id} {top.clause_no}]."
        return Completion(text, self.name)


def _absent_number(context: str) -> int:
    n = 9973
    while str(n) in context:
        n += 1
    return n
