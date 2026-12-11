"""DogStatsD client: custom metrics to the Datadog Agent over UDP.

Fire and forget: a metric that cannot be sent is dropped, never an error in a request. Tags must
come from small fixed sets (kind, tier, node, type): no user ids, session ids or question text.
"""

import logging
import socket
from collections.abc import Mapping
from typing import Protocol

log = logging.getLogger("nexus.stats")


class StatsClient(Protocol):
    def increment(
        self, name: str, value: float = 1, tags: Mapping[str, str] | None = None
    ) -> None: ...

    def gauge(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None: ...

    def histogram(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None: ...


class NullStatsClient:
    """The default: sends nothing."""

    def increment(self, name: str, value: float = 1, tags: Mapping[str, str] | None = None) -> None:
        pass

    def gauge(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None:
        pass

    def histogram(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None:
        pass


def _number(value: float) -> str:
    """Plain decimal text (no exponent), as short as possible."""
    return f"{value:.9f}".rstrip("0").rstrip(".") or "0"


def _clean(text: str) -> str:
    """Tag text may not contain the protocol's separators."""
    return "".join("_" if ch in ",|#:\n\r " else ch for ch in text)


class DogStatsdClient:
    """Datagram format: `name:value|type|#tag:value,tag:value` (c count, g gauge, h histogram)."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8125,
        global_tags: Mapping[str, str] | None = None,
    ) -> None:
        self._address = (socket.gethostbyname(host), port)  # resolve once, not per metric
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)
        self._global = dict(global_tags or {})

    def increment(self, name: str, value: float = 1, tags: Mapping[str, str] | None = None) -> None:
        self._send(name, value, "c", tags)

    def gauge(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None:
        self._send(name, value, "g", tags)

    def histogram(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None:
        self._send(name, value, "h", tags)

    def _send(self, name: str, value: float, kind: str, tags: Mapping[str, str] | None) -> None:
        merged = {**self._global, **(tags or {})}
        tag_text = ",".join(f"{_clean(k)}:{_clean(str(v))}" for k, v in merged.items())
        line = f"{name}:{_number(value)}|{kind}" + (f"|#{tag_text}" if tag_text else "")
        try:
            self._socket.sendto(line.encode(), self._address)
        except OSError:  # agent down, buffer full: drop the metric
            log.debug("dogstatsd send failed", exc_info=True)

    def close(self) -> None:
        self._socket.close()
