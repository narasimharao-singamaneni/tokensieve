"""Input token optimization for TokenSieve.

Deduupes repeated words and merges overlapping user messages
to reduce input tokens before forwarding to the LLM.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.models.schemas import ChatMessage
from app.services.token_counter import TokenProfilingService

logger = logging.getLogger(__name__)


class InputOptimizer:
    """Optimize messages to reduce token count while preserving meaning.

    Two passes:
    1. Word deduplication: removes consecutive repeated words
    2. Sentence merging: merges sequential user messages with high word overlap

    All operations are async-compatible (non-blocking).
    """

    def __init__(
        self,
        overlap_threshold: float = 0.60,
        min_word_len: int = 1,
    ) -> None:
        self.overlap_threshold = overlap_threshold
        self.min_word_len = min_word_len

    async def optimize(
        self,
        messages: list[ChatMessage],
        token_service: TokenProfilingService,
        model: str,
    ) -> tuple[list[ChatMessage], int, int]:
        """Optimize messages and return (optimized, original_tokens, optimized_tokens).

        All counters use the same tokenizer as the rest of the pipeline for accuracy.
        """
        # Count original tokens
        original_count = await token_service.count_tokens(messages, model)
        original_tokens = original_count.input_tokens

        # Pass 1: word dedup
        deduped = self._deduplicate_words(messages)

        # Pass 2: merge overlapping consecutive user messages
        merged = self._merge_overlapping_user_messages(deduped)

        # Pass 3: whitespace cleanup
        cleaned = self._normalize_whitespace(merged)

        # Count optimized tokens
        optimized_count = await token_service.count_tokens(cleaned, model)
        optimized_tokens = optimized_count.input_tokens

        saved = max(0, original_tokens - optimized_tokens)
        logger.info(
            "InputOptimizer: %d → %d tokens (saved %d)",
            original_tokens,
            optimized_tokens,
            saved,
        )

        return cleaned, original_tokens, optimized_tokens

    def _deduplicate_words(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Remove consecutive repeated words in all message content.

        "hello hello how are are you" → "hello how are you"
        """
        result: list[ChatMessage] = []
        for msg in messages:
            if msg.content is None:
                result.append(msg)
                continue

            content = msg.content.strip()
            if not content:
                result.append(msg.model_copy(update={"content": None}))
                continue

            # Remove consecutive duplicate words (case-insensitive)
            words = content.split()
            deduped = []
            last_word: str | None = None
            for word in words:
                cleaned = word.lower().strip(",.!?;:")
                if cleaned != last_word or len(word) < self.min_word_len:
                    deduped.append(word)
                last_word = cleaned

            new_content = " ".join(deduped)
            result.append(msg.model_copy(update={"content": new_content or None}))

        return result

    def _merge_overlapping_user_messages(
        self,
        messages: list[ChatMessage],
    ) -> list[ChatMessage]:
        """Merge consecutive user messages with high word overlap.

        If 2+ sequential user messages share >overlap_threshold of their unique words,
        keep the longer (more detailed) one and drop the redundant.
        """
        if len(messages) < 2:
            return messages

        result: list[ChatMessage] = []
        i = 0

        while i < len(messages):
            msg = messages[i]

            # Only look for merges among consecutive user messages
            if msg.role == "user" and msg.content:
                consecutive_users: list[ChatMessage] = [msg]
                j = i + 1
                while j < len(messages) and messages[j].role == "user" and messages[j].content:
                    consecutive_users.append(messages[j])
                    j += 1

                if len(consecutive_users) > 1:
                    # Merge overlapping messages
                    merged = self._merge_user_group(consecutive_users)
                    result.extend(merged)
                    i = j
                    continue

            result.append(msg)
            i += 1

        return result

    def _merge_user_group(
        self,
        messages: list[ChatMessage],
    ) -> list[ChatMessage]:
        """Merge a group of consecutive user messages.
        
        Pairwise comparison: if two messages have high word overlap,
        keep the more detailed (longer) one.
        """
        if len(messages) == 1:
            return list(messages)

        keep_indices: set[int] = set(range(len(messages)))

        for a_idx in range(len(messages)):
            if a_idx not in keep_indices:
                continue
            for b_idx in range(a_idx + 1, len(messages)):
                if b_idx not in keep_indices:
                    continue

                overlap = self._word_overlap_ratio(
                    messages[a_idx].content or "",
                    messages[b_idx].content or "",
                )

                if overlap >= self.overlap_threshold:
                    # Keep the longer message
                    a_len = len(messages[a_idx].content or "")
                    b_len = len(messages[b_idx].content or "")
                    if a_len >= b_len:
                        keep_indices.discard(b_idx)
                    else:
                        keep_indices.discard(a_idx)

        return [messages[i] for i in range(len(messages)) if i in keep_indices]

    def _word_overlap_ratio(self, text_a: str, text_b: str) -> float:
        """Calculate word overlap between two texts.
        
        Returns intersection / smaller_set_size (Jaccard-like metric).
        """
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())

        if not words_a or not words_b:
            return 0.0

        intersection = words_a & words_b
        min_size = min(len(words_a), len(words_b))
        return len(intersection) / min_size if min_size > 0 else 0.0

    def _normalize_whitespace(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Collapse multiple spaces and trim content."""
        result: list[ChatMessage] = []
        for msg in messages:
            if msg.content is None:
                result.append(msg)
                continue

            content = re.sub(r"\s+", " ", msg.content).strip()
            result.append(msg.model_copy(update={"content": content or None}))

        return result
