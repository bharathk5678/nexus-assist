"""Per-user token bucket. In-memory now; a Redis version can implement the same Protocol."""

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    retry_after_s: int = 0  # whole seconds until a request would be allowed


class RateLimiter(Protocol):
    def acquire(self, key: str) -> RateDecision: ...


class TokenBucketLimiter:
    """Holds up to `capacity` tokens, refilled evenly over `period_s`. One token per request."""

    def __init__(
        self,
        capacity: int,
        period_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._capacity = float(capacity)
        self._rate = capacity / period_s
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_seen)
        self._lock = threading.Lock()

    def acquire(self, key: str) -> RateDecision:
        with self._lock:
            now = self._clock()
            tokens, last = self._buckets.get(key, (self._capacity, now))
            tokens = min(self._capacity, tokens + (now - last) * self._rate)
            if tokens >= 1:
                self._buckets[key] = (tokens - 1, now)
                return RateDecision(True)
            self._buckets[key] = (tokens, now)
            return RateDecision(False, max(1, math.ceil((1 - tokens) / self._rate)))
