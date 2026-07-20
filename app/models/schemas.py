"""Pydantic models for TokenSieve API contracts.

Strict JSON schemas matching OpenAI v1 Chat Completions interface
with extended token tracking metadata.
"""

from __future__ import annotations

import enum
from typing import Any, Generic, Literal, TypeVar, cast

from pydantic import BaseModel, Field, field_validator


# ─── Enums ──────────────────────────────────────────────────────────────


class ModelTier(str, enum.Enum):
    """Pricing tier classification for LLM models."""

    LOCAL = "local"
    CHEAP = "cheap"
    PREMIUM = "premium"


class RequestStatus(str, enum.Enum):
    """HTTP response status envelope."""

    OK = "ok"
    ERROR = "error"


# ─── Request Models ─────────────────────────────────────────────────────


class ChatMessage(BaseModel):
    """A single message in a conversation turn.

    Matches OpenAI v1 ChatMessages schema subset used for tokenization.
    """

    role: Literal["system", "user", "assistant", "tool"] = Field(
        ..., description="Role of the message sender."
    )
    content: str | None = Field(
        None, description="Text content of the message."
    )
    name: str | None = Field(
        None, description="Optional name for the message sender."
    )

    @field_validator("content", mode="before")
    @classmethod
    def coerce_empty_to_none(cls, value: Any) -> str | None:
        """Convert empty strings to None for consistency."""
        if value == "":
            return None
        return value


class ToolCall(BaseModel):
    """Function call metadata within a message."""

    id: str = Field(..., description="Unique identifier for the tool call.")
    type: Literal["function"] = Field(default="function")
    function: dict[str, Any] = Field(
        ..., description="Function name and arguments."
    )


class CompletionRequest(BaseModel):
    """Upstream-compatible chat completion request.

    Mirrors OpenAI v1 /v1/chat/completions payload schema.
    """

    model: str = Field(
        ...,
        description="Target model identifier (e.g., gpt-4, claude-3-opus).",
    )
    messages: list[ChatMessage] = Field(
        ..., min_length=1, description="Ordered conversation history."
    )
    temperature: float | None = Field(
        1.0, ge=0.0, le=2.0, description="Sampling temperature."
    )
    max_tokens: int | None = Field(
        None, gt=0, description="Maximum tokens in the response."
    )
    stream: bool = Field(
        False, description="Enable streaming response mode."
    )
    top_p: float | None = Field(
        1.0, ge=0.0, le=1.0, description="Nucleus sampling probability."
    )
    frequency_penalty: float | None = Field(
        0.0, ge=-2.0, le=2.0, description="Frequency penalty score."
    )

    def get_model_tier(self) -> ModelTier:
        """Classify the model into a pricing tier based on name keywords."""
        lower_model = self.model.lower()
        if any(kw in lower_model for kw in ("local", "mock", "dummy")):
            return ModelTier.LOCAL
        if any(kw in lower_model for kw in ("gpt-3", "gpt-4o-mini", "claude-3-haiku")):
            return ModelTier.CHEAP
        return ModelTier.PREMIUM


# ─── Response Models ────────────────────────────────────────────────────


class UsageInfo(BaseModel):
    """Token usage breakdown for a completed request."""

    input: int = Field(..., ge=0, description="Input token count.")
    output: int = Field(..., ge=0, description="Output token count.")


class ResponseMessage(BaseModel):
    """Assistant response message in the completion payload."""

    role: Literal["assistant"] = "assistant"
    content: str | None = None
    finish_reason: Literal["stop", "length", "tool_calls"] | None = None


class CompletionChoice(BaseModel):
    """A single choice within a completion response."""

    index: int = Field(..., ge=0)
    message: ResponseMessage
    finish_reason: str | None = None


class TokenSavings(BaseModel):
    """Token savings metadata showing context optimization impact."""

    input_saved: int = Field(0, ge=0, description="Input tokens saved by pruning/compression.")
    output_saved: int = Field(0, ge=0, description="Output tokens saved by conciseness directive.")
    total_saved: int = Field(0, ge=0, description="Total tokens saved (input + output).")
    estimated_cost_saved_usd: float = Field(0.0, ge=0.0, description="Estimated cost savings in USD.")


class CompletionResponse(BaseModel):
    """Structured response envelope for /v1/chat/completions.

    Phase-1 envelope per spec:
      {"status","model","cost_usd","latency_ms","tokens":{"in","out"},"savings":{...},"error"}
    No ``choices`` field — choices are excluded so they do not leak into the
    JSON dump when ``model_dump(exclude_none=True)`` is called.
    """

    status: RequestStatus = RequestStatus.OK
    model: str
    cost_usd: float = Field(0.0, ge=0.0)
    latency_ms: int = Field(..., ge=0)
    tokens: UsageInfo
    savings: TokenSavings | None = None
    error: str | None = None

    @classmethod
    def from_error(cls, model: str, error: str, latency_ms: int) -> cls:
        """Construct an error envelope."""
        return cls(
            status=RequestStatus.ERROR,
            model=model,
            cost_usd=0.0,
            latency_ms=latency_ms,
            tokens=UsageInfo(input=0, output=0),
            error=error,
        )

    def with_savings(self, savings: TokenSavings) -> "CompletionResponse":
        """Attach savings metadata to the response."""
        self.savings = savings
        return self

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a clean dict excluding None fields."""
        return {
            k: v for k, v in self.model_dump().items() if v is not None or k != "error"
        }


# ─── Health / Diagnostics ───────────────────────────────────────────────


class HealthInfo(BaseModel):
    """Service health check payload."""

    status: Literal["healthy"] = "healthy"
    version: str
    uptime_seconds: float