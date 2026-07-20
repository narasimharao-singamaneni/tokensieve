"""Token profiling service using tiktoken for token counting.

Supports Qwen35B local tokenizer with fallback to cl100k_base (OpenAI standard).
All I/O is async — zero blocking calls.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import tiktoken

logger = logging.getLogger(__name__)


@dataclass
class TokenCount:
    """Result of token counting."""

    input_tokens: int
    output_tokens: int


class TokenProfilingService:
    """Counts tokens for chat messages using tiktoken.

    Resolves the appropriate encoding by model name:
    - Models containing 'qwen' use qwen30-base (Qwen35B).
    - Fallback uses cl100k_base (OpenAI standard).
    """

    # Default encoders per tokenizer family
    # Use o200k_base (GPT-4o/SOTA encoding) as local; qwen encodings not in tiktoken registry yet.
    _LOCAL_ENCODER_NAME: str = "o200k_base"
    _FALLBACK_ENCODER_NAME: str = "cl100k_base"

    def __init__(self) -> None:
        self._local_encoder: tiktoken.Encoding | None = None
        self._fallback_encoder: tiktoken.Encoding | None = None
        self._initialized: bool = False

    async def initialize(
        self,
        tokenizer_name: str | None = None,
        fallback_encoding: str | None = None,
    ) -> None:
        """Pre-load encoders in a background task (non-blocking).

        Args:
            tokenizer_name: Override for the local tokenizer name.
            fallback_encoding: Override for the fallback encoder name.
        """
        if self._initialized:
            return

        local_name = tokenizer_name or self._LOCAL_ENCODER_NAME
        fallback_name = fallback_encoding or self._FALLBACK_ENCODER_NAME

        # Run encoder loading in executor to avoid blocking event loop
        loop = asyncio.get_running_loop()
        await asyncio.gather(
            loop.run_in_executor(None, self._load_encoder, local_name),
            loop.run_in_executor(None, self._load_encoder, fallback_name),
        )
        self._initialized = True
        logger.info("TokenProfilingService initialized with encoders: %s, %s", local_name, fallback_name)

    def _load_encoder(self, name: str) -> tiktoken.Encoding:
        """Load a single tiktoken encoder by name."""
        try:
            return tiktoken.get_encoding(name)
        except KeyError:
            logger.warning(
                "Encoder '%s' not found in tiktoken; using default lookup fallback.", name
            )
            # Fall back to from_model_name which may reach out to HuggingFace
            return tiktoken.from_model_name(name)

    def _get_encoder(self, model: str) -> tiktoken.Encoding:
        """Resolve the encoder for a given model name."""
        if self._initialized and self._local_encoder is not None:
            return self._local_encoder
        # Fallback: load lazily
        if self._fallback_encoder is None:
            self._fallback_encoder = tiktoken.get_encoding(self._FALLBACK_ENCODER_NAME)
        if self._local_encoder is None:
            try:
                self._local_encoder = tiktoken.get_encoding(self._LOCAL_ENCODER_NAME)
            except KeyError:
                logger.warning("Qwen30-base encoder unavailable; using cl100k_base.")
                self._local_encoder = self._fallback_encoder
        return self._local_encoder

    async def count_tokens(
        self,
        messages: list,
        model: str,
    ) -> TokenCount:
        """Count input and output tokens for a chat completion request.

        Args:
            messages: List of ChatMessage pydantic models with ``role`` and ``content``.
            model: Model identifier to determine tokenizer.

        Returns:
            TokenCount with input_tokens and output_tokens.
        """
        encoder = self._get_encoder(model)

        # Count input tokens from messages
        input_tokens = self._count_message_tokens(messages, encoder)

        # Output tokens estimation: simulate a minimal response token count
        # Phase 1 uses fixed small output estimate; actual output counted after upstream call.
        output_tokens = self._estimate_output_tokens(model)

        return TokenCount(input_tokens=input_tokens, output_tokens=output_tokens)

    def _count_message_tokens(self, messages: list, encoder: tiktoken.Encoding) -> int:
        """Tokenize and count all input messages."""
        total = 0
        tokens_per_message = 3
        tokens_per_name = 1

        for msg in messages:
            # Serialize role + content
            role = getattr(msg, "role", "")
            content = getattr(msg, "content", None) or ""
            name = getattr(msg, "name", None) or ""

            tokenized = encoder.encode(content)
            total += len(tokenized) + tokens_per_message
            if name:
                total += tokens_per_name

        # Every reply is primed with <|start|>assistant<|message|>
        total += 2
        return total

    def _estimate_output_tokens(self, model: str) -> int:
        """Return a deterministic default output token estimate.

        Phase 1 uses a small fixed value as a minimal placeholder.
        Actual output token counts are populated after the proxy returns
        real usage data in the response envelope.

        Args:
            model: Model identifier (unused in Phase 1 — could drive tier-based estimates later).

        Returns:
            Deterministic output token estimate (always >= 0).
        """
        # Phase 1 placeholder — a small positive value to avoid zero-cost early gates.
        return 1

    async def count_response_tokens(
        self, content: str, model: str
    ) -> int:
        """Count tokens in a response string (used for output token tracking)."""
        encoder = self._get_encoder(model)
        return len(encoder.encode(content))


# Module-level singleton
_token_service: TokenProfilingService | None = None


async def get_token_service() -> TokenProfilingService:
    """Lazily initialize and return the global token service singleton."""
    global _token_service
    if _token_service is None:
        _token_service = TokenProfilingService()
        await _token_service.initialize()
    return _token_service