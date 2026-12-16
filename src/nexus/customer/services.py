"""Everything the graph needs for the customer path, built from settings or passed in."""

from dataclasses import dataclass

from nexus.customer.audit import AuditLog, LoggingAuditLog
from nexus.customer.classifier import QuestionClassifier, RuleClassifier
from nexus.customer.fake import FakeCreditScoreSource
from nexus.customer.masking import Masker, PatternMasker
from nexus.customer.mcp_client import CircuitBreaker, CreditScoreSource, McpCreditScoreClient
from nexus.settings import Settings


@dataclass(frozen=True)
class CustomerServices:
    classifier: QuestionClassifier
    masker: Masker
    source: CreditScoreSource
    audit: AuditLog
    data_groups: frozenset[str]  # groups that may read customer data
    id_groups: frozenset[str]  # groups that see real customer ids in answers

    def may_read(self, group: str) -> bool:
        return group in self.data_groups

    def may_see_ids(self, group: str) -> bool:
        return group in self.id_groups


def make_customer_services(
    settings: Settings,
    *,
    source: CreditScoreSource | None = None,
    audit: AuditLog | None = None,
    classifier: QuestionClassifier | None = None,
    masker: Masker | None = None,
) -> CustomerServices:
    if source is None:
        if settings.credit_score_backend == "fake":
            source = FakeCreditScoreSource()
        else:
            source = McpCreditScoreClient(
                settings.credit_score_mcp_url,
                timeout_s=settings.credit_mcp_timeout_s,
                max_retries=settings.credit_mcp_max_retries,
                backoff_base_s=settings.credit_mcp_backoff_base_s,
                breaker=CircuitBreaker(
                    settings.credit_mcp_breaker_failures, settings.credit_mcp_breaker_reset_s
                ),
            )
    return CustomerServices(
        classifier=classifier or RuleClassifier(),
        masker=masker or PatternMasker(),
        source=source,
        audit=audit or LoggingAuditLog(),
        data_groups=frozenset(settings.customer_data_groups),
        id_groups=frozenset(settings.customer_id_visible_groups),
    )
