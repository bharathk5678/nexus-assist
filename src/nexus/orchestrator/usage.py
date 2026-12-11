"""Token and cost estimates. Estimates only: the tokenizer is characters / 4 by default."""

from collections.abc import Mapping
from dataclasses import dataclass

from nexus.routing.tokenizer import Tokenizer


@dataclass(frozen=True)
class Usage:
    tier: str
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float


def estimate_usage(
    tier: str,
    model: str,
    system: str,
    user: str,
    answer: str,
    tokenizer: Tokenizer,
    prices: Mapping[str, Mapping[str, float]],
) -> Usage:
    """`prices` maps tier -> {"in": usd per 1k tokens, "out": usd per 1k tokens}."""
    tokens_in = tokenizer.count(f"{system}\n\n{user}")
    tokens_out = tokenizer.count(answer)
    price = prices.get(tier, {"in": 0.0, "out": 0.0})
    cost = (tokens_in * price["in"] + tokens_out * price["out"]) / 1000
    return Usage(tier, model, tokens_in, tokens_out, cost)
