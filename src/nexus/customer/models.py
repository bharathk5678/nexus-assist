"""Plain values for the customer path."""

from dataclasses import dataclass
from typing import Literal

Pipeline = Literal["policy", "customer"]
DataKind = Literal["credit_score", "unsupported"]

TOOL_NAME = "get_credit_score"
LOOKUP_FAILED_TEXT = (
    "I can't retrieve the credit score right now. Please check it in the credit system, or hand "
    "this to a senior loan officer, quoting the correlation ID."
)
NOT_PERMITTED_TEXT = "Your access group is not permitted to look up customer data."
UNSUPPORTED_TEXT = (
    "I can only look up a customer's credit score. For balances, payment status or application "
    "status, use the servicing system."
)


@dataclass(frozen=True)
class CreditScore:
    score: int
    as_of_date: str  # ISO date


@dataclass(frozen=True)
class Classification:
    pipeline: Pipeline
    mixed: bool = False  # also asks something the policy documents answer
    kind: DataKind = "credit_score"  # what customer data is wanted (customer pipeline only)
    customer_id: str | None = None  # found in the question text


class CustomerDataError(Exception):
    """A lookup failed. `code` is safe to log: no customer id, no score."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)
