"""MCP client for the credit-score tool, over HTTP (streamable HTTP transport, JSON-RPC).

One lookup: initialize, notifications/initialized, then tools/call `get_credit_score`. Each
request has a deadline shared across the three, 5 seconds by default. A timeout or a 5xx is
retried with exponential backoff and full jitter; anything else (4xx, a tool error, a bad reply)
fails at once. A circuit breaker opens after several failed lookups in a row, so a dead server is
not hit on every question. Failures raise `CustomerDataError` with a code that is safe to log.
"""

import json
import random
import threading
import time
from collections.abc import Callable
from datetime import date
from typing import Any, Protocol

import httpx

from nexus.customer.models import TOOL_NAME, CreditScore, CustomerDataError

PROTOCOL_VERSION = "2025-06-18"
_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


class CreditScoreSource(Protocol):
    def get_credit_score(self, customer_id: str) -> CreditScore:
        """Raises CustomerDataError when the score cannot be retrieved."""
        ...


class CircuitBreaker:
    """Closed: calls pass. After `failures` failed lookups in a row it opens for `reset_s`
    seconds (calls fail at once). Then one probe goes through: success closes it, failure
    re-opens it."""

    def __init__(
        self, failures: int, reset_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit = failures
        self._reset_s = reset_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failed = 0
        self._opened_at: float | None = None
        self._probing = False

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            return "half_open" if self._clock() - self._opened_at >= self._reset_s else "open"

    def allow(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            if self._clock() - self._opened_at < self._reset_s or self._probing:
                return False
            self._probing = True  # one probe at a time
            return True

    def success(self) -> None:
        with self._lock:
            self._failed, self._opened_at, self._probing = 0, None, False

    def failure(self) -> None:
        with self._lock:
            self._failed += 1
            self._probing = False
            if self._failed >= self._limit or self._opened_at is not None:
                self._opened_at = self._clock()


class _Retryable(Exception):
    def __init__(self, code: str) -> None:
        self.code = code


class McpCreditScoreClient:
    def __init__(
        self,
        url: str,
        *,
        timeout_s: float = 5.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.2,
        breaker: CircuitBreaker | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[float, float], float] = random.uniform,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._url = url
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._backoff_base_s = backoff_base_s
        self._breaker = breaker or CircuitBreaker(5, 30.0)
        self._http = httpx.Client(transport=transport)
        self._sleep = sleep
        self._rng = rng
        self._clock = clock
        self._next_id = 0

    @property
    def breaker(self) -> CircuitBreaker:
        return self._breaker

    def get_credit_score(self, customer_id: str) -> CreditScore:
        if not self._breaker.allow():
            raise CustomerDataError("circuit_open")
        try:
            score = self._with_retries(customer_id)
        except CustomerDataError:
            self._breaker.failure()
            raise
        self._breaker.success()
        return score

    def _with_retries(self, customer_id: str) -> CreditScore:
        for attempt in range(self._max_retries + 1):
            try:
                return self._lookup(customer_id)
            except _Retryable as exc:
                if attempt == self._max_retries:
                    raise CustomerDataError(exc.code) from None
                # Full jitter: a random wait up to the exponential step.
                self._sleep(self._rng(0, self._backoff_base_s * 2**attempt))
        raise AssertionError("unreachable")  # pragma: no cover

    # ---- one attempt: three JSON-RPC requests under one deadline ---------------------------

    def _lookup(self, customer_id: str) -> CreditScore:
        deadline = self._clock() + self._timeout_s
        init = self._rpc(
            deadline,
            {},
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "nexus-assist", "version": "0.1.0"},
            },
        )
        headers = {}
        if init.session_id:
            headers["Mcp-Session-Id"] = init.session_id
        headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
        self._rpc(deadline, headers, "notifications/initialized", None, notify=True)
        reply = self._rpc(
            deadline,
            headers,
            "tools/call",
            {"name": TOOL_NAME, "arguments": {"customer_id": customer_id}},
        )
        return _parse_score(reply.body)

    def _rpc(
        self,
        deadline: float,
        extra: dict[str, str],
        method: str,
        params: dict[str, Any] | None,
        *,
        notify: bool = False,
    ) -> "_Reply":
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise _Retryable("timeout")
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        if not notify:
            self._next_id += 1
            payload["id"] = self._next_id
        try:
            response = self._http.post(
                self._url, json=payload, headers={**_HEADERS, **extra}, timeout=remaining
            )
        except httpx.TimeoutException:
            raise _Retryable("timeout") from None
        except httpx.HTTPError:
            raise CustomerDataError("connection_error") from None
        if response.status_code >= 500:
            raise _Retryable("upstream_5xx")
        if response.status_code >= 400:
            raise CustomerDataError(f"http_{response.status_code}")
        if notify:
            return _Reply({}, None)
        return _Reply(_decode(response), response.headers.get("mcp-session-id"))


class _Reply:
    def __init__(self, body: dict[str, Any], session_id: str | None) -> None:
        self.body = body
        self.session_id = session_id


def _decode(response: httpx.Response) -> dict[str, Any]:
    """The reply is JSON, or a server-sent event stream whose last `data:` line is the reply."""
    text = response.text
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        lines = [ln[5:].strip() for ln in text.splitlines() if ln.startswith("data:")]
        text = lines[-1] if lines else ""
    try:
        body = json.loads(text)
    except ValueError:
        raise CustomerDataError("bad_response") from None
    if not isinstance(body, dict):
        raise CustomerDataError("bad_response")
    return body


def _parse_score(body: dict[str, Any]) -> CreditScore:
    """Read the tool result. Anything unexpected is a failure: a score is never guessed."""
    result = body.get("result")
    if "error" in body or not isinstance(result, dict):
        raise CustomerDataError("rpc_error")
    if result.get("isError"):
        raise CustomerDataError("tool_error")
    data = result.get("structuredContent")
    if not isinstance(data, dict):
        try:
            data = json.loads(result["content"][0]["text"])
        except (KeyError, IndexError, TypeError, ValueError):
            raise CustomerDataError("bad_response") from None
    score, as_of = (
        data.get("score") if isinstance(data, dict) else None,
        (data.get("as_of_date") if isinstance(data, dict) else None),
    )
    if isinstance(score, bool) or not isinstance(score, int) or not 300 <= score <= 850:
        raise CustomerDataError("bad_response")
    try:
        date.fromisoformat(str(as_of))
    except ValueError:
        raise CustomerDataError("bad_response") from None
    return CreditScore(score, str(as_of))
