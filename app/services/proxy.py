"""Proxy service for forwarding requests to upstream Ollama API.

Uses httpx.AsyncClient for all HTTP operations with configurable retries
and exponential backoff. Integrates a sliding-window :class:`CircuitBreaker`
(via config flag) to protect against cascading failures when the upstream is unhealthy.
"""

from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urljoin
from typing import Any, Dict

import httpx

from app.core.circuit_breaker import CircuitBreaker, CircuitBreakerError, CircuitState

logger = logging.getLogger(__name__)


class ProxyError(Exception):
    """Raised when proxy forwarding fails after all retries."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class ProxyService:
    """Forwards chat completion requests to an upstream Ollama API endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11439/api",
        api_key: str = "",
        timeout: float = 60.0,
        max_retries: int = 2,
        circuit_breaker_enabled: bool = False,
    ) -> None:
        """Initialize proxy service for Ollama.

        Args:
            base_url: Ollama API base URL (e.g., "http://host:11439/api").
            api_key: API key for the upstream service (optional for Ollama).
            timeout: Request timeout in seconds.
            max_retries: Number of retry attempts.
            circuit_breaker_enabled: Whether to enable circuit breaker pattern.
        """
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._max_retries = max_retries
        self._circuit_breaker_enabled = circuit_breaker_enabled
        self._breaker: CircuitBreaker | None = (
            CircuitBreaker() if circuit_breaker_enabled else None
        )

    def _full_url(self) -> str:
        """Build the full URL for Ollama API requests.

        Handles different base URL formats:
        - Origin-only URLs (e.g., http://host:port) → appends /api/chat
        - Paths ending with /api → appends /api/chat
        - Paths already containing /api/chat → returns as-is
        """
        # Already has a valid Ollama API path segment
        if "/api/chat" in self._base_url or "/chat" in self._base_url:
            return self._base_url

        # Base ends with /api → use /api/chat
        if self._base_url.rstrip("/").endswith("/api"):
            return f"{self._base_url}/chat"

        # Origin-only URL (e.g., http://host:port) → append /api/chat
        return urljoin(self._base_url + "/", "api/chat")

    async def forward(
        self,
        payload: Dict[str, Any],
        stream: bool = False,
    ) -> Dict[str, Any]:
        """Forward a request to the Ollama API.

        Args:
            payload: Serialized request body.
            stream: Whether to stream the response (currently non-streaming only).

        Returns:
            dict with ``raw`` (JSON body) and ``status_code``.

        Raises:
            ProxyError: If all retries are exhausted.
            CircuitBreakerError: When the circuit is open.
        """
        # Check circuit breaker before dispatch
        if self._breaker and self._breaker.state == CircuitState.OPEN:
            return self._breaker.fallback_response()

        headers = {
            "Content-Type": "application/json",
        }
        # Add API key only if configured
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        last_exception: Exception | None = None

        for attempt in range(self._max_retries + 1):
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout),
                headers=headers,
            )
            try:
                full_url = self._full_url()
                response = await client.post(url=full_url, json=payload)

                # Retry on 429 and 5xx errors
                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt < self._max_retries:
                        delay = 1.0 * (2**attempt)
                        logger.warning(
                            "Attempt %d/%d got status %s; retrying in %.1fs.",
                            attempt + 1,
                            self._max_retries + 1,
                            response.status_code,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise ProxyError(
                        f"Upstream returned {response.status_code}: {response.text}",
                        status_code=response.status_code,
                    )

                response.raise_for_status()
                parsed = response.json() if response.text else {}
                return {
                    "raw": parsed,
                    "status_code": response.status_code,
                }

            except json.JSONDecodeError as exc:
                raise ProxyError(f"Invalid JSON from upstream response: {exc}")
            except httpx.HTTPStatusError as exc:
                last_exception = exc
            except httpx.RequestError as exc:
                last_exception = exc
            finally:
                await client.aclose()

            # Retry with exponential backoff
            if attempt < self._max_retries:
                delay = 1.0 * (2**attempt)
                logger.warning(
                    "Attempt %d/%d failed (%s); retrying in %.1fs.",
                    attempt + 1,
                    self._max_retries + 1,
                    type(last_exception).__name__,
                    delay,
                )
                await asyncio.sleep(delay)

        error_msg = (
            f"Proxy forwarding failed after {self._max_retries + 1} attempts: {last_exception}"
        )
        if self._breaker:
            await self._breaker.call(lambda: _fail(CircuitBreakerError(error_msg)))
        raise ProxyError(error_msg) from last_exception  # type: ignore[misc]

    async def start(self, base_url: str | None = None) -> None:
        """Initialize the proxy service with a base URL.

        Args:
            base_url: Upstream API base URL (full endpoint). Overrides __init__ value if provided.
        """
        if base_url is not None:
            self._base_url = base_url.rstrip("/")
        logger.info("ProxyService initialized with base_url=%s", self._base_url)

    async def stop(self) -> None:
        """Cleanup any persistent resources (no-op for Phase 1)."""
        await self.close()

    async def close(self) -> None:
        """Cleanup any persistent resources (no-op for Phase 1)."""
        pass


async def _fail(exc: Exception) -> None:
    """Helper to raise an exception (used by circuit breaker call wrapper)."""
    raise exc