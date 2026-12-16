"""In-process credit-score source for tests and evals: no network."""

from nexus.customer.data import AS_OF_DATE, CREDIT_SCORES
from nexus.customer.models import CreditScore, CustomerDataError


class FakeCreditScoreSource:
    """Serves the invented customers. Set `error` to make every lookup fail with that code."""

    def __init__(
        self,
        scores: dict[str, int] | None = None,
        as_of_date: str = AS_OF_DATE,
        error: str | None = None,
    ) -> None:
        self.scores = dict(CREDIT_SCORES if scores is None else scores)
        self.as_of_date = as_of_date
        self.error = error
        self.calls: list[str] = []

    def get_credit_score(self, customer_id: str) -> CreditScore:
        self.calls.append(customer_id)
        if self.error:
            raise CustomerDataError(self.error)
        if customer_id not in self.scores:
            raise CustomerDataError("tool_error")
        return CreditScore(self.scores[customer_id], self.as_of_date)
