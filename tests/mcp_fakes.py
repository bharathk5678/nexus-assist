"""A pretend MCP server as an httpx transport: no sockets, no network."""

import json
from collections.abc import Callable

import httpx

from nexus.customer.data import AS_OF_DATE, CREDIT_SCORES


def jsonrpc(request: httpx.Request) -> dict[str, object]:
    return json.loads(request.content)  # type: ignore[no-any-return]


def tool_reply(rpc_id: object, score: int, as_of: str = AS_OF_DATE) -> dict[str, object]:
    data = {"score": score, "as_of_date": as_of}
    return {
        "jsonrpc": "2.0",
        "id": rpc_id,
        "result": {
            "content": [{"type": "text", "text": json.dumps(data)}],
            "structuredContent": data,
            "isError": False,
        },
    }


class FakeMcpServer:
    """Answers initialize, notifications/initialized and tools/call. `faults` is a list of
    callables tried in order, one per tools/call: each returns an httpx.Response, raises, or
    returns None to let the call succeed."""

    def __init__(
        self, faults: list[Callable[[httpx.Request], httpx.Response | None]] | None = None
    ):
        self.faults = list(faults or [])
        self.requests: list[httpx.Request] = []
        self.tool_calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        rpc = jsonrpc(request)
        method = rpc["method"]
        if method == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc["id"], "result": {}})
        if method == "notifications/initialized":
            return httpx.Response(202)
        self.tool_calls += 1
        if self.faults:
            outcome = self.faults.pop(0)(request)
            if outcome is not None:
                return outcome
        customer_id = rpc["params"]["arguments"]["customer_id"]  # type: ignore[index]
        if customer_id not in CREDIT_SCORES:
            body = {"jsonrpc": "2.0", "id": rpc["id"], "result": {"content": [], "isError": True}}
            return httpx.Response(200, json=body)
        return httpx.Response(200, json=tool_reply(rpc["id"], CREDIT_SCORES[customer_id]))

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def status(code: int) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(code, text="x")


def timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


def ok(request: httpx.Request) -> httpx.Response | None:
    return None  # let the call succeed
