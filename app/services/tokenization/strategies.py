"""Concrete tokenization strategies for TokenSieve.

Provides:
- ``TiktokenStrategy`` – OpenAI / Groq encodings (cl100k_base, o200k_base, …)
- ``QwenStrategy`` – Qwen35B local tokenizer with fallback to cl100k_base
- ``FallbackStrategy`` – raw byte-length heuristic when all else fails
"""

from __future__ import annotations

import logging
import math
from typing import List

import tiktoken

from app.models.schemas import ChatMessage
from app.services.tokenization.base import BaseTokenizerStrategy

logger = logging.getLogger(__name__)


# ── TiktokenStrategy ────────────────────────────────────────────────────

class TiktokenStrategy(BaseTokenizerStrategy):
    """OpenAI and Groq specific tokenizer leveraging the Rust-backed tiktoken library."""

    def __init__(self, encoding_name: str = "cl100k_base", model: str | None = None) -> None:
        # Support both 'encoding_name' and 'model' parameter names for backwards compat
        if model is not None:
            self.encoder: tiktoken.Encoding = tiktoken.get_encoding(model)
            self._encoding_name: str = model
        else:
            self.encoder: tiktoken.Encoding = tiktoken.get_encoding(encoding_name)
            self._encoding_name: str = encoding_name

    def count_tokens(self, messages: list[ChatMessage]) -> int:
        """Calculate the total token count for *messages* using ``tiktoken``.

        Accounting convention mirrors ``tiktoken``'s own ``encode()`` framing:
        each message contributes 4 tokens of overhead plus its encoded
        content / role / name length in tokens.
        """
        num_tokens: int = 0
        for message in messages:
            num_tokens += 4  # Framing overhead per message
            if message.content:
                num_tokens += len(self.encoder.encode(message.content))
            if message.role:
                num_tokens += len(self.encoder.encode(message.role))
            if message.name:
                num_tokens += len(self.encoder.encode(message.name))
                num_tokens += -1  # Adjustment for explicit name boundaries
        num_tokens += 2  # Closure tokens indicating final assistant handoff
        return num_tokens

    def tokenize(self, text: str) -> list[int]:
        """Encode *text* into token ids using the underlying ``tiktoken`` encoder."""
        return self.encoder.encode(text)

    def __repr__(self) -> str:  # pragma: no cover
        return f"{self.__class__.__name__}(encoding={self._encoding_name!r})"


# ── QwenStrategy ─────────────────────────────────────────────────────────

class QwenStrategy(BaseTokenizerStrategy):
    """Qwen35B local tokenizer via ``tiktoken`` with cl100k_base fallback.

    If the user-configured Qwen model name is unknown we gracefully fall
    back to the standard ``cl100k_base`` encoding so that token counting
    never blocks a request.
    """

    # Mapping of known Qwen model aliases → tiktoken-compatible names
    _QWEN_TO_TIKTOKEN: dict[str, str] = {
        "qwen35b": "p50k_base",  # closest public match until real BPE is provided
        "qwen-72b": "p50k_base",
        "qwen-14b": "p50k_base",
    }

    def __init__(self, model_name: str = "qwen35b") -> None:
        self._model_name = model_name
        try:
            tik_name = self._QWEN_TO_TIKTOKEN.get(model_name, "cl100k_base")
            self.encoder: tiktoken.Encoding = tiktoken.get_encoding(tik_name)
            self._encoding_name: str = tik_name
        except Exception:
            logger.warning(
                "Qwen tokenizer unavailable for '%s'; falling back to cl100k_base",
                model_name,
            )
            self.encoder = tiktoken.get_encoding("cl100k_base")
            self._encoding_name = "cl100k_base (fallback)"

    def count_tokens(self, messages: list[ChatMessage]) -> int:
        """Delegate to ``tiktoken`` framing with Qwen-specific adjustments."""
        num_tokens: int = 0
        for message in messages:
            num_tokens += 4
            if message.content:
                num_tokens += len(self.encoder.encode(message.content))
            if message.role:
                num_tokens += len(self.encoder.encode(message.role))
            if message.name:
                num_tokens += len(self.encoder.encode(message.name))
                num_tokens += -1
        num_tokens += 2
        return num_tokens

    def tokenize(self, text: str) -> list[int]:
        """Encode *text* using Qwen (or fallback) encoder."""
        return self.encoder.encode(text)

    def __repr__(self) -> str:  # pragma: no cover
        return f"{self.__class__.__name__}(model={self._model_name!r})"


# ── FallbackStrategy ─────────────────────────────────────────────────────

class FallbackStrategy(BaseTokenizerStrategy):
    """Heuristic token estimator when no tokenizer library is available.

    Uses a crude character÷4 rule of thumb (≈ 1 token ≈ 4 chars for English).
    Intended as a last-resort safety net; accuracy is *not* guaranteed.
    """

    _CHARS_PER_TOKEN: float = 4.0

    def count_tokens(self, messages: list[ChatMessage]) -> int:
        """Estimate token count via character-length heuristic."""
        total_chars: int = sum(len(m.content or "") + len(m.role or "") for m in messages)
        # Add framing overhead (4 tokens × message count)
        return 4 * len(messages) + math.ceil(total_chars / self._CHARS_PER_TOKEN)

    def tokenize(self, text: str) -> list[int]:
        """Return an approximate token-id list via character chunking."""
        chunk_size: int = int(self._CHARS_PER_TOKEN)
        return [ord(text[i]) for i in range(0, min(len(text), 512), chunk_size)]  # truncate at 512 tokens

    def __repr__(self) -> str:  # pragma: no cover
        return f"{self.__class__.__name__}()"