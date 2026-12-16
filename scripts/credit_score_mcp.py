"""A fake credit-score MCP server for local use. Invented customers and scores only.

    make credit-mcp            # serves http://127.0.0.1:8765/mcp (streamable HTTP)

One tool: get_credit_score(customer_id) -> {"score": int, "as_of_date": "YYYY-MM-DD"}.
It never logs customer ids or scores. Point the app at it with NEXUS_CREDIT_SCORE_MCP_URL.
"""

import argparse
from typing import Any

from mcp.server.fastmcp import FastMCP

from nexus.customer.data import AS_OF_DATE, CREDIT_SCORES


def build_server(host: str = "127.0.0.1", port: int = 8765) -> FastMCP:
    server = FastMCP("credit-scores", host=host, port=port, stateless_http=True, json_response=True)

    @server.tool()
    def get_credit_score(customer_id: str) -> dict[str, Any]:
        """Today's credit score for one customer."""
        score = CREDIT_SCORES.get(customer_id.strip().upper())
        if score is None:
            raise ValueError("unknown customer")
        return {"score": score, "as_of_date": AS_OF_DATE}

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    build_server(args.host, args.port).run(transport="streamable-http")


if __name__ == "__main__":
    main()
