"""Application configuration via environment variables.

Uses pydantic-settings for strongly-typed, validated configuration loading
from .env and OS environment.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings

# Resolve .env relative to project root (parent of app/core/)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ENV_PATH = _PROJECT_ROOT / ".env"
_ENV_FILE = str(_ENV_PATH) if _ENV_PATH.exists() else ".env"


class Settings(BaseSettings):
    """TokenSieve runtime configuration."""

    # ─── Proxy Target (Ollama) ───────────────────────────────────────
    upstream_api_base: str = Field(
        default="http://localhost:11439/api",
        validation_alias="UPSTREAM_API_URL",
        description="Ollama API base URL.",
    )

    tokenizer_name: str = Field(
        default="cl100k_base",
        validation_alias="TOKENIZER_NAME",
    )
    upstream_api_key: str = Field(
        default="",
        validation_alias="UPSTREAM_API_KEY",
        description="API key forwarded to the upstream provider.",
    )

    proxy_api_key: str = Field(
        default="",
        validation_alias="PROXY_API_KEY",
        description="Fallback API key for proxy forwarding (reads PROXY_API_KEY env var).",
    )

    def api_key(self) -> str:
        """Return the effective API key, falling back from upstream to proxy."""
        if self.upstream_api_key:
            return self.upstream_api_key
        if self.proxy_api_key:
            return self.proxy_api_key
        return ""

    # ─── Context Optimization ────────────────────────────────────────
    context_optimization_enabled: bool = Field(
        default=False,
        validation_alias="CONTEXT_OPTIMIZATION_ENABLED",
        description="Enable automatic token optimization (input dedup + output budget).",
    )
    context_token_threshold: int = Field(
        default=1,  # Any request above 1 token can benefit from optimization
        gt=0,
        validation_alias="CONTEXT_TOKEN_THRESHOLD",
        description="Minimum input tokens to trigger optimization.",
    )
    context_token_budget: int = Field(
        default=6_000,
        gt=0,
        validation_alias="CONTEXT_TOKEN_BUDGET",
        description="Target token budget after optimization.",
    )
    context_strategy: str = Field(
        default="balanced",
        validation_alias="CONTEXT_STRATEGY",
        description="Optimization strategy: balanced default.",
    )

    # ─── Context Pruning (legacy/deprecated) ──────────────────────────
    context_pruning_strategy: str = Field(
        default="balanced",
        validation_alias="CONTEXT_PRUNING_STRATEGY",
        description="Pruning strategy: aggressive, balanced, conservative.",
    )
    system_prompt_compression_ratio: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        validation_alias="SYSTEM_PROMPT_COMPRESSION_RATIO",
        description="Fraction of system prompt to preserve (0.0=all removed, 1.0=all kept).",
    )
    min_content_preservation_ratio: float = Field(
        default=0.85,
        gt=0.0,
        le=1.0,
        validation_alias="MIN_CONTENT_PRESERVATION",
        description="Minimum fraction of original message content to preserve.",
    )

    # ─── Conciseness Directive ──────────────────────────────────────
    conciseness_enabled: bool = Field(
        default=False,
        validation_alias="ENABLE_CONCISE_OUTPUT",
        description="Whether to inject conciseness directives into system messages.",
    )
    conciseness_level: str = Field(
        default="balanced",
        validation_alias="CONCISENESS_STRENGTH",
        description="Conciseness level: auto, aggressive, balanced, conservative.",
    )

    # ─── Defaults ────────────────────────────────────────────────────
    default_model: str = Field(
        default="llama3",
        description="Fallback model when none is specified in requests.",
    )
    max_context_tokens: int = Field(
        default=128_000,
        gt=0,
        description="Maximum allowed input token budget per request.",
    )
    cost_threshold_usd: float = Field(
        default=0.50,
        ge=0.0,
        description="Hard cap on acceptable cost_usd before rejecting a request.",
    )

    # ─── Proxy Tuning ────────────────────────────────────────────────
    proxy_timeout: float = Field(
        default=60.0,
        gt=0.0,
        description="Per-request HTTP timeout in seconds.",
    )
    proxy_max_retries: int = Field(
        default=2,
        ge=0,
        description="Maximum retry attempts with exponential backoff.",
    )

    # ─── Server ──────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0", validation_alias="TOKENSIEVE_HOST")
    port: int = Field(default=8000, ge=1, le=65535, validation_alias="TOKENSIEVE_PORT")
    app_version: str = Field(default="0.1.0", validation_alias="TOKENSIEVE_VERSION")

    model_config = {
        "env_file": _ENV_FILE,
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


def get_settings() -> Settings:
    """Retrieve or construct the application settings singleton."""
    return Settings()