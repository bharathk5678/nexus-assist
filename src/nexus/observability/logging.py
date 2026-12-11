"""Correlation ID for log lines: every record gets a `correlation_id` attribute."""

import logging
from contextvars import ContextVar

correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default="-")

LOG_FORMAT = "%(asctime)s %(levelname)s [%(correlation_id)s] %(name)s: %(message)s"
_installed = False


def install_correlation_logging() -> None:
    """Wrap the log record factory once, so all loggers (ours and libraries') carry the ID."""
    global _installed
    if _installed:
        return
    previous = logging.getLogRecordFactory()

    def factory(*args: object, **kwargs: object) -> logging.LogRecord:
        record = previous(*args, **kwargs)  # type: ignore[arg-type]
        record.correlation_id = correlation_id_var.get()
        return record

    logging.setLogRecordFactory(factory)
    _installed = True


def configure_logging(level: str) -> None:
    """For the running service: root handler with the correlation ID in the format."""
    install_correlation_logging()
    logging.basicConfig(level=level.upper(), format=LOG_FORMAT)
