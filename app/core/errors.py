"""Custom exceptions for TokenSieve.

All exceptions inherit from ``TokenSieveError`` which carries retry policy
metadata and a machine-readable error code so clients can decide whether to
retry, back off, or abort.
"""

from __future__ import annotations


class TokenSieveError(Exception):
    """Base exception for all TokenSieve domain errors."""

    error_code: str = "UNKNOWN"
    retry_after: int = 0
    suggested_client_action: str = "Contact support."

    def __init__(self, message: str = "", **kwargs: object) -> None:
        super().__init__(message)
        self.message: str = message or self.__class__.__doc__ or str(self.error_code)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict for API responses."""
        return {
            "error": self.__class__.__name__,
            "error_code": self.error_code,
            "message": self.message,
            "retry_after": self.retry_after,
            "suggested_client_action": self.suggested_client_action,
        }


# ── Specific exceptions ─────────────────────────────────────────────────────

class CircuitOpenError(TokenSieveError):
    """Circuit breaker is open; downstream proxy is temporarily unavailable."""

    error_code: str = "CIRCUIT_OPEN"
    retry_after: int = 30
    suggested_client_action: str = (
        "Wait the specified retry_after seconds before resuming requests, "
        "or switch to a different model tier."
    )


class RateLimitExceeded(TokenSieveError):
    """Rate limit exceeded for the configured model or API key."""

    error_code: str = "RATE_LIMITED"
    retry_after: int = 60
    suggested_client_action: str = (
        "Back off according to retry_after, then retry. Consider reducing "
        "RPS or upgrading your API tier."
    )


class ContextOverflowError(TokenSieveError):
    """Request exceeds the maximum context length for the target model."""

    error_code: str = "CONTEXT_OVERFLOW"
    retry_after: int = 0
    suggested_client_action: str = (
        "Reduce the number or size of input messages. Use context compaction "
        "or truncation to fit within the token budget."
    )


class ProxyDownError(TokenSieveError):
    """Upstream proxy endpoint is unreachable or returned a fatal error."""

    error_code: str = "PROXY_DOWN"
    retry_after: int = 10
    suggested_client_action: str = (
        "Retry after the specified delay. If the error persists, check the "
        "upstream service status or contact support."
    )


class TokenizationError(TokenSieveError):
    """Token counting failed due to an unsupported model or encoding."""

    error_code: str = "TOKENIZATION_ERROR"
    retry_after: int = 0
    suggested_client_action: str = (
        "Verify the model name is supported. Consult the documentation for "
        "supported encodings."
    )


class CostExceededError(TokenSieveError):
    """Cost threshold exceeded for the configured budget."""

    error_code: str = "COST_EXCEEDED"
    retry_after: int = 0
    suggested_client_action: str = (
        "Reduce request size or switch to a lower-cost model tier. "
        "Adjust your cost thresholds if needed."
    )
