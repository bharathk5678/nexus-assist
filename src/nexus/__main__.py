"""Entry point for `make run`: serve the gateway with uvicorn."""

import uvicorn

from nexus.observability.logging import configure_logging
from nexus.observability.setup import configure_tracing
from nexus.settings import get_settings


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    configure_tracing(settings)  # no-op unless NEXUS_OTEL_ENABLED=true
    uvicorn.run(
        "nexus.gateway.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_config=None,
        access_log=False,  # the gateway logs every request itself, with its correlation ID
    )


if __name__ == "__main__":
    main()
