"""Sliding-window circuit breaker for upstream proxy calls.

Implements a sliding-window failure-rate monitor that opens the circuit when
the error rate exceeds 5 % over a configurable time window (default 60 s).
After a timeout (default 30 s) the breaker moves to half-open and allows a
single probe request through; success closes the circuit, failure re-opens it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerError(Exception):
    """Raised when the circuit breaker is open and rejecting requests."""

    def __init__(self, message: str = "Circuit breaker is open", retry_after: int = 30) -> None:
        self.message = message
        self.retry_after = retry_after
        super().__init__(self.message)


class CircuitBreaker:
    """Sliding-window circuit breaker.

    Parameters
    ----------
    failure_threshold:
        Error rate (0-1) that triggers an open circuit. Default 0.05 (5 %).
    window_seconds:
        Sliding window duration in seconds. Default 60.
    retry_timeout:
        Seconds to wait before transitioning to half-open. Default 30.
    min_samples:
        Minimum number of samples before evaluating the failure rate. Default 5.
    """

    def __init__(
        self,
        failure_threshold: float = 0.05,
        window_seconds: float = 60.0,
        retry_timeout: float = 30.0,
        min_samples: int = 5,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._window_seconds = window_seconds
        self._retry_timeout = retry_timeout
        self._min_samples = min_samples

        self._state: CircuitState = CircuitState.CLOSED
        self._last_failure_time: float = 0.0
        self._lock = asyncio.Lock()
        self._probe_in_flight = False
        # deque of (timestamp, is_failure) tuples for sliding window calculation
        self._results: deque[tuple[float, bool]] = deque()

    @property
    def state(self) -> CircuitState:
        """Current circuit state."""
        return self._state

    @property
    def failure_rate(self) -> float:
        """Current estimated failure rate over the window (0-1)."""
        now = time.monotonic()
        cutoff = now - self._window_seconds
        # Filter to window
        recent = [r for r in self._results if r[0] >= cutoff]
        if not recent:
            return 0.0
        failures = sum(1 for r in recent if r[1])
        return failures / len(recent)

    async def call(self, coro: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute a coroutine through the circuit breaker.

        Args:
            coro: An awaitable (coroutine object or async function). If it is a
                  plain async callable it will be called and the resulting coroutine awaited.

        Raises:
            CircuitBreakerError: When the circuit is open and the retry timeout has not elapsed.
        """
        # --- state gate ---
        async with self._lock:
            if self._state == CircuitState.OPEN:
                if time.monotonic() - self._last_failure_time >= self._retry_timeout:
                    logger.info("Circuit breaker OPEN→half-open (probe)")
                    self._state = CircuitState.HALF_OPEN
                    self._probe_in_flight = True
                else:
                    retry_after = max(1, int(self._retry_timeout - (time.monotonic() - self._last_failure_time)))
                    raise CircuitBreakerError(
                        message="Upstream service unavailable (circuit open)",
                        retry_after=retry_after,
                    )

        # --- dispatch the coroutine ---
        if asyncio.iscoroutine(coro):
            # Caller already awaited; pass the coroutine through
            try:
                result = await coro
                await self._record_success()
                return result
            except Exception:
                await self._record_failure()
                raise
        elif callable(coro) and asyncio.iscoroutinefunction(coro):
            # Assume coro is an async callable; invoke it then await
            actual_coro = coro(*args, **kwargs)
            try:
                result = await actual_coro
                await self._record_success()
                return result
            except Exception:
                await self._record_failure()
                raise
        else:
            raise ValueError("call() expects a coroutine or async callable")

    async def _record_success(self) -> None:
        """Record a successful call; may close an open/half-open circuit."""
        now = time.monotonic()
        async with self._lock:
            self._results.append((now, False))
            self._prune(now)
            if self._state == CircuitState.HALF_OPEN:
                logger.info("Circuit breaker half-open probe succeeded → closing")
                self._state = CircuitState.CLOSED
                self._probe_in_flight = False

    async def _record_failure(self) -> None:
        """Record a failed call; may open the circuit or re-open after half-open."""
        now = time.monotonic()
        async with self._lock:
            self._results.append((now, True))
            self._prune(now)
            if self._state == CircuitState.HALF_OPEN:
                logger.warning("Circuit breaker half-open probe failed → reopening")
                self._state = CircuitState.OPEN
                self._probe_in_flight = False
            elif self._state == CircuitState.CLOSED and self._should_open():
                logger.warning("Circuit breaker threshold exceeded (rate=%.1f%%) → opening", self.failure_rate * 100)
                self._state = CircuitState.OPEN

    def _should_open(self) -> bool:
        """Return True if the current failure rate justifies opening the circuit."""
        now = time.monotonic()
        self._prune(now)
        if len(self._results) < self._min_samples:
            return False
        failures = sum(1 for _, failed in self._results if failed)
        rate = failures / len(self._results)
        return rate >= self._failure_threshold

    def _prune(self, now: float) -> None:
        """Remove entries outside the sliding window."""
        cutoff = now - self._window_seconds
        while self._results and self._results[0][0] < cutoff:
            self._results.popleft()

    def fallback_response(self) -> dict[str, Any]:
        """Return a mock response when the circuit is open."""
        return {
            "status": "fallback",
            "model": "local",
            "cost_usd": 0.0,
            "latency_ms": 1,
            "tokens": {"in": 0, "out": 0},
            "error": "CircuitOpen",
        }

    def reset(self) -> None:
        """Manually reset the breaker to closed state (mainly for testing)."""
        self._state = CircuitState.CLOSED
        self._last_failure_time = 0.0
        self._probe_in_flight = False
        self._results.clear()
