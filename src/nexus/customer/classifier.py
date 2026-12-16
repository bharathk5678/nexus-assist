"""Question router: does this question need one customer's data, the policy documents, or both?

Rules for now, behind `QuestionClassifier` so a trained classifier can replace them later.
"""

import re
from typing import Protocol

from nexus.customer.models import Classification

CUSTOMER_ID = re.compile(r"\bCUST-\d{6}\b", re.IGNORECASE)

# Phrases that point at one customer's own data.
_CUSTOMER_CUE = re.compile(
    r"\b(?:my\s+(?:balance|credit\s+score|payment|application|loan)|"
    r"(?:this|that)\s+(?:customer|client)|(?:this|that)\s+(?:borrower|applicant)'?s|"
    r"customer'?s|today'?s\s+(?:credit\s+)?score|current\s+(?:credit\s+)?score|score\s+today)",
    re.IGNORECASE,
)
# What the customer data is about. Only the credit score has a tool behind it.
_SCORE = re.compile(r"\b(?:credit\s+)?score\b|\bfico\b|\bcredit\s+rating\b", re.IGNORECASE)
_OTHER_DATA = re.compile(
    r"\b(?:balance|payment\s+status|payments?\s+(?:history|due)|application\s+status|"
    r"status\s+of\s+(?:my|the|this)\s+application|account\s+status|delinquen\w+)\b",
    re.IGNORECASE,
)
# Words that ask for a rule, not a fact about the customer.
_POLICY_CUE = re.compile(
    r"\b(?:qualif\w*|eligib\w*|minimum|maximum|requirements?|polic(?:y|ies)|allowed|permitted|"
    r"limits?|meets?|exception|conforming|jumbo|fha|heloc|usda|va|mortgage|auto|vehicle)\b",
    re.IGNORECASE,
)


class QuestionClassifier(Protocol):
    def classify(self, text: str, customer_id: str | None = None) -> Classification:
        """`customer_id` is the one sent with the request, if any."""
        ...


class RuleClassifier:
    """Customer when the question names a customer id or uses a customer phrase ("this
    customer's", "today's score"); policy otherwise. A question that is unclear but names no
    customer id stays on the policy path. The id is found here; whether it is present is the
    graph's concern (a customer question without one is routed to the clarity check)."""

    def classify(self, text: str, customer_id: str | None = None) -> Classification:
        found = CUSTOMER_ID.search(text)
        in_text = found.group(0).upper() if found else None
        about_customer = bool(in_text or customer_id or _CUSTOMER_CUE.search(text))
        if not about_customer:
            return Classification("policy")
        kind = (
            "unsupported"
            if _OTHER_DATA.search(text) and not _SCORE.search(text)
            else "credit_score"
        )
        asks_rule = bool(_POLICY_CUE.search(_without_customer_words(text)))
        return Classification("customer", mixed=asks_rule, kind=kind, customer_id=in_text)


def mentions_customer(text: str) -> bool:
    """A customer id or a customer phrase: such a question is on topic for the guardrails."""
    return bool(CUSTOMER_ID.search(text) or _CUSTOMER_CUE.search(text))


def _without_customer_words(text: str) -> str:
    """ "Customer's credit score" has no policy cue of its own: drop the customer id and phrases."""
    return _CUSTOMER_CUE.sub(" ", CUSTOMER_ID.sub(" ", text))
