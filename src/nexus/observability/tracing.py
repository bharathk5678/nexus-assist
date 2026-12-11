"""OpenTelemetry span helper. A no-op unless an SDK tracer provider is configured."""

from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span

from nexus.observability.logging import correlation_id_var

AttrValue = str | int | float | bool


@contextmanager
def step(name: str, **attributes: AttrValue) -> Iterator[Span]:
    """Run a pipeline step inside a span. Never put question or document text in attributes.

    Every span made here carries the request's `correlation_id` (when there is one), so a trace
    can be joined to the log lines and to the response header.
    """
    with trace.get_tracer("nexus").start_as_current_span(name) as span:
        correlation_id = correlation_id_var.get()
        if correlation_id != "-":
            span.set_attribute("correlation_id", correlation_id)
        for key, value in attributes.items():
            span.set_attribute(key, value)
        yield span
