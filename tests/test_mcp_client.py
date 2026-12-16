"""The credit-score MCP client: protocol, retries, timeouts, circuit breaker. No network."""

import json

import httpx
import pytest

from nexus.customer.mcp_client import CircuitBreaker, McpCreditScoreClient
from nexus.customer.models import CustomerDataError
from tests.mcp_fakes import FakeMcpServer, ok, status, timeout, tool_reply

URL = "http://mcp.test/mcp"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(server: FakeMcpServer, **kw: object) -> tuple[McpCreditScoreClient, list[float]]:
    sleeps: list[float] = []
    kw.setdefault("sleep", sleeps.append)
    kw.setdefault("rng", lambda low, high: high)  # the longest wait, so bounds are visible
    return McpCreditScoreClient(URL, transport=server.transport(), **kw), sleeps  # type: ignore[arg-type]


def test_a_lookup_speaks_mcp_and_returns_the_score() -> None:
    server = FakeMcpServer()
    client, _ = make(server)
    score = client.get_credit_score("CUST-100001")
    assert (score.score, score.as_of_date) == (742, "2026-12-14")
    methods = [json.loads(r.content)["method"] for r in server.requests]
    assert methods == ["initialize", "notifications/initialized", "tools/call"]
    call = json.loads(server.requests[-1].content)["params"]
    assert call == {"name": "get_credit_score", "arguments": {"customer_id": "CUST-100001"}}


def test_a_server_sent_event_reply_is_read() -> None:
    def sse(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content)
        if rpc["method"] == "notifications/initialized":
            return httpx.Response(202)
        body = {"jsonrpc": "2.0", "id": rpc["id"], "result": {}}
        if rpc["method"] == "tools/call":
            body = tool_reply(rpc["id"], 700)
        return httpx.Response(
            200,
            text=f"event: message\ndata: {json.dumps(body)}\n\n",
            headers={"content-type": "text/event-stream"},
        )

    client = McpCreditScoreClient(URL, transport=httpx.MockTransport(sse))
    assert client.get_credit_score("CUST-100001").score == 700


def test_a_timeout_is_retried_with_backoff_and_jitter_then_succeeds() -> None:
    server = FakeMcpServer([timeout, timeout])
    client, sleeps = make(server, max_retries=2, backoff_base_s=0.2)
    assert client.get_credit_score("CUST-100001").score == 742
    assert server.tool_calls == 3
    assert sleeps == [0.2, 0.4]  # full jitter: up to base * 2**attempt (rng returns the cap)


def test_jitter_is_a_random_wait_below_the_cap() -> None:
    server = FakeMcpServer([status(503)])
    client, sleeps = make(server, backoff_base_s=0.5, rng=lambda low, high: high / 2)
    client.get_credit_score("CUST-100001")
    assert sleeps == [0.25]


def test_a_5xx_is_retried_and_retries_run_out() -> None:
    server = FakeMcpServer([status(502)] * 5)
    client, sleeps = make(server, max_retries=2)
    with pytest.raises(CustomerDataError) as err:
        client.get_credit_score("CUST-100001")
    assert err.value.code == "upstream_5xx"
    assert server.tool_calls == 3 and len(sleeps) == 2


def test_a_timeout_that_never_clears_fails_with_code_timeout() -> None:
    client, _ = make(FakeMcpServer([timeout] * 5), max_retries=1)
    with pytest.raises(CustomerDataError) as err:
        client.get_credit_score("CUST-100001")
    assert err.value.code == "timeout"


@pytest.mark.parametrize("code", [400, 401, 404, 429])
def test_a_4xx_is_not_retried(code: int) -> None:
    server = FakeMcpServer([status(code)])
    client, sleeps = make(server)
    with pytest.raises(CustomerDataError) as err:
        client.get_credit_score("CUST-100001")
    assert err.value.code == f"http_{code}"
    assert server.tool_calls == 1 and sleeps == []


def test_a_connection_error_is_not_retried() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    server = FakeMcpServer([refuse])
    client, sleeps = make(server)
    with pytest.raises(CustomerDataError) as err:
        client.get_credit_score("CUST-100001")
    assert err.value.code == "connection_error" and sleeps == []


def test_the_request_deadline_is_five_seconds_by_default() -> None:
    seen: list[float] = []

    def spy(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})

    client = McpCreditScoreClient(URL, transport=httpx.MockTransport(spy))
    with pytest.raises(CustomerDataError):
        client.get_credit_score("CUST-100001")
    assert 4.0 < seen[0] <= 5.0


@pytest.mark.parametrize(
    "reply",
    [
        {"jsonrpc": "2.0", "id": 3, "error": {"code": -1, "message": "x"}},
        {"jsonrpc": "2.0", "id": 3, "result": {"isError": True, "content": []}},
        tool_reply(3, 12),  # not a possible score
        tool_reply(3, 700, as_of="yesterday"),
        {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "nope"}]}},
    ],
)
def test_a_bad_or_error_reply_is_a_failure_never_a_guess(reply: dict[str, object]) -> None:
    def server(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content)
        if rpc["method"] == "notifications/initialized":
            return httpx.Response(202)
        if rpc["method"] == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc["id"], "result": {}})
        return httpx.Response(200, json=reply)

    client = McpCreditScoreClient(URL, transport=httpx.MockTransport(server))
    with pytest.raises(CustomerDataError):
        client.get_credit_score("CUST-100001")


# ---- circuit breaker -------------------------------------------------------------------------


def test_the_breaker_opens_after_repeated_failures_and_stops_calling() -> None:
    server = FakeMcpServer([status(500)] * 50)
    clock = Clock()
    client, _ = make(server, max_retries=0, breaker=CircuitBreaker(3, 30.0, clock))
    for _ in range(3):
        with pytest.raises(CustomerDataError):
            client.get_credit_score("CUST-100001")
    calls = server.tool_calls
    with pytest.raises(CustomerDataError) as err:
        client.get_credit_score("CUST-100001")
    assert err.value.code == "circuit_open" and server.tool_calls == calls
    assert client.breaker.state == "open"


def test_after_the_reset_time_one_probe_goes_through_and_success_closes_it() -> None:
    server = FakeMcpServer([status(500)] * 2)
    clock = Clock()
    client, _ = make(server, max_retries=0, breaker=CircuitBreaker(2, 30.0, clock))
    for _ in range(2):
        with pytest.raises(CustomerDataError):
            client.get_credit_score("CUST-100001")
    clock.now += 31
    assert client.breaker.state == "half_open"
    assert client.get_credit_score("CUST-100001").score == 742
    assert client.breaker.state == "closed"


def test_a_failed_probe_reopens_the_breaker() -> None:
    server = FakeMcpServer([status(500)] * 3)
    clock = Clock()
    client, _ = make(server, max_retries=0, breaker=CircuitBreaker(2, 30.0, clock))
    for _ in range(2):
        with pytest.raises(CustomerDataError):
            client.get_credit_score("CUST-100001")
    clock.now += 31
    with pytest.raises(CustomerDataError):
        client.get_credit_score("CUST-100001")  # the probe fails
    assert client.breaker.state == "open"


def test_a_success_resets_the_failure_count() -> None:
    server = FakeMcpServer([status(500), ok, status(500), ok])
    client, _ = make(server, max_retries=0, breaker=CircuitBreaker(2, 30.0, Clock()))
    for _ in range(2):
        with pytest.raises(CustomerDataError):
            client.get_credit_score("CUST-100001")
        client.get_credit_score("CUST-100001")
    assert client.breaker.state == "closed"
