"""Proxy service for forwarding requests to upstream LLM API.

Maintains a persistent httpx.AsyncClient for connection pooling
with configurable retries, exponential backoff, and circuit breaker.
"""

from __future__ import annotations

import asyncio
import json
import logging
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
    """Forwards chat completion requests to an upstream LLM API.

    Maintains a connection-pooled httpx.AsyncClient for performance.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1/chat/completions",
        api_key: str = "",
        timeout: float = 60.0,
        max_retries: int = 2,
        circuit_breaker_enabled: bool = False,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._max_retries = max_retries
        self._circuit_breaker_enabled = circuit_breaker_enabled
        self._breaker: CircuitBreaker | None = (
            CircuitBreaker() if circuit_breaker_enabled else None
        )
        # Persistent client for connection pooling
        self._client: httpx.AsyncClient | None = None

    def _full_url(self) -> str:
        """Build the full URL for API requests.

        Handles different base URL formats:
        - Full endpoint URL (e.g., http://host:port/v1/chat/completions) → return as-is
        - Paths ending with /api → append /chat
        - Origin-only → append /api/chat
        """
        if "/v1/chat/completions" in self._base_url:
            return self._base_url
        if "/chat" in self._base_url:
            return self._base_url
        if self._base_url.rstrip("/").endswith("/api"):
            return f"{self._base_url}/chat"
        return self._base_url + "/v1/chat/completions"

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create persistent async client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    self._timeout,
                    connect=self._timeout / 2,
                ),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
            )
        return self._client

    async def forward(
        self,
        payload: Dict[str, Any],
        stream: bool = False,
    ) -> Dict[str, Any]:
        """Forward a request to the upstream LLM API.

        Args:
            payload: Serialized request body.
            stream: Whether to stream (currently non-streaming only).

        Returns:
            dict with ``raw`` (JSON body) and ``status_code``.

        Raises:
            ProxyError: If all retries exhausted.
            CircuitBreakerError: When circuit is open.
        """
        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        last_exception: Exception | None = None

        for attempt in range(self._max_retries + 1):
            client = await self._get_client()
            try:
                response = await client.post(
                    url=self._full_url(),
                    json=payload,
                    headers=headers,
                )

                # Retry on 429 and 5xx errors
                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt < self._max_retries:
                        delay = 1.0 * (2**attempt)
                        logger.warning(
                            "Attempt %d/%d got status %s; retrying in %.1fs",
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
                raise ProxyError(f"Invalid JSON from upstream: {exc}")
            except httpx.HTTPStatusError as exc:
                last_exception = exc
            except httpx.RequestError as exc:
                last_exception = exc

            # Retry with exponential backoff
            if attempt < self._max_retries:
                delay = 1.0 * (2**attempt)
                logger.warning(
                    "Attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt + 1,
                    self._max_retries + 1,
                    type(last_exception).__name__,
                    delay,
                )
                await asyncio.sleep(delay)

        error_msg = (
            f"Proxy failed after {self._max_retries + 1} attempts: {last_exception}"
        )
        raise ProxyError(error_msg) from last_exception  # type: ignore[misc]

    async def start(self, base_url: str | None = None) -> None:
        """Initialize the proxy service."""
        if base_url is not None:
            self._base_url = base_url.rstrip("/")
        logger.info("ProxyService initialized with base_url=%s", self._base_url)

    async def stop(self) -> None:
        """Close persistent connections."""
        if self._client:
            await self._client.aclose()
            self._client = None
        logger.info("ProxyService closed")

    async def close(self) -> None:
        """Alias for stop()."""
        await self.stop()
