"""Trace export (OTLP over HTTP) to Phoenix and/or the Datadog Agent, and the metrics client."""

import logging
from collections.abc import Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

from nexus.observability.stats import DogStatsdClient, NullStatsClient, StatsClient
from nexus.settings import Settings

log = logging.getLogger("nexus.observability")

PROJECT_NAME_KEY = "openinference.project.name"  # Phoenix groups traces by this resource attribute
SERVICE_VERSION = "0.1.0"


def default_exporters(settings: Settings) -> list[SpanExporter]:
    """One OTLP/HTTP exporter per enabled backend: Phoenix (NEXUS_OTEL_ENABLED) and/or the
    Datadog Agent (NEXUS_DATADOG_ENABLED). The spans are identical for both."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    exporters: list[SpanExporter] = []
    if settings.otel_enabled:
        exporters.append(OTLPSpanExporter(endpoint=settings.otel_endpoint))
    if settings.datadog_enabled:
        exporters.append(OTLPSpanExporter(endpoint=settings.datadog_otlp_endpoint))
    return exporters


def build_tracer_provider(
    settings: Settings, exporters: SpanExporter | Sequence[SpanExporter] | None = None
) -> TracerProvider:
    """A provider that batches every span to each exporter (default: those the flags enable)."""
    if exporters is None:
        exporters = default_exporters(settings)
    elif isinstance(exporters, SpanExporter):
        exporters = [exporters]
    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": settings.otel_service_name,
                "service.version": SERVICE_VERSION,
                "deployment.environment": settings.env,  # Datadog reads this as `env`
                PROJECT_NAME_KEY: settings.otel_service_name,
            }
        )
    )
    for exporter in exporters:
        provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


def configure_tracing(settings: Settings) -> TracerProvider | None:
    """Install the global tracer provider if any backend is enabled. Call once at startup."""
    if not (settings.otel_enabled or settings.datadog_enabled):
        return None
    provider = build_tracer_provider(settings)
    trace.set_tracer_provider(provider)
    return provider


def make_stats_client(settings: Settings) -> StatsClient:
    """DogStatsD when Datadog is enabled; otherwise a client that sends nothing."""
    if not settings.datadog_enabled:
        return NullStatsClient()
    try:
        return DogStatsdClient(
            settings.dogstatsd_host,
            settings.dogstatsd_port,
            {
                "service": settings.otel_service_name,
                "env": settings.env,
                "version": SERVICE_VERSION,
            },
        )
    except OSError:
        log.warning("cannot resolve DogStatsD host %r; metrics go to Prometheus only",
                    settings.dogstatsd_host)  # fmt: skip
        return NullStatsClient()
