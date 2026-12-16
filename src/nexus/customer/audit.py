"""Customer-access audit trail: who asked for customer data, through which tool, and whether it
worked. Ids, group names and codes only: no customer id, no score, no question text."""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

log = logging.getLogger("nexus.audit")


@dataclass(frozen=True)
class AuditRecord:
    timestamp: str  # ISO 8601, UTC
    user_group: str
    tool_name: str
    success: bool
    correlation_id: str
    code: str  # ok, denied, timeout, upstream_5xx, circuit_open, ...


class AuditLog(Protocol):
    def record(
        self, user_group: str, tool_name: str, success: bool, correlation_id: str, code: str
    ) -> None: ...


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class LoggingAuditLog:
    """Writes one line per access to the `nexus.audit` logger."""

    def record(
        self, user_group: str, tool_name: str, success: bool, correlation_id: str, code: str
    ) -> None:
        log.info(
            "customer_access ts=%s group=%s tool=%s success=%s code=%s correlation_id=%s",
            _now(),
            user_group,
            tool_name,
            success,
            code,
            correlation_id,
        )


class InMemoryAuditLog:
    def __init__(self) -> None:
        self.records: list[AuditRecord] = []

    def record(
        self, user_group: str, tool_name: str, success: bool, correlation_id: str, code: str
    ) -> None:
        self.records.append(
            AuditRecord(_now(), user_group, tool_name, success, correlation_id, code)
        )
