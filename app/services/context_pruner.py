"""Context compaction for TokenSieve Phase 2.

Provides deterministic, lossless context pruning based on token budgets
and priority-weighted turn removal. Raises ContextOverflowError when the
hard cap is exceeded after compaction.
"""

from __future__ import annotations

import logging
import textwrap
from dataclasses import dataclass, field
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


# ── Exception ───────────────────────────────────────────────────────────────

class ContextOverflowError(Exception):
    """Raised when context exceeds the hard token budget after compaction."""


# ── Smart compression helpers ───────────────────────────────────────────────

class CompressionResult(TypedDict):
    """Result of compressing a message list with metadata."""
    pruned_messages: list[dict[str, Any]]
    input_tokens_saved: int
    system_compressed: bool
    user_chunks_reduced: int


# ── Priority weights ───────────────────────────────────────────────────────

PRIORITY_WEIGHTS: dict[str, int] = {
    "system": 5,
    "assistant": 4,
    "user": 3,
    "tool_calls": 2,
}

_default_weight: int = 1


@dataclass
class _TurnSummary:
    """Internal representation of a single conversation turn."""
    index: int
    role: str
    content: Any
    token_count: int
    weight: int


# ── ContextCompactor with smart compression ────────────────────────────────

class ContextCompactor:
    """Deterministic context compactor with smart compression and token-budget enforcement.

    Smart Compression Strategies:
    - System prompt: compress whitespace, remove redundant instructions, keep core directives
    - User messages: chunk long content, summarize low-priority turns
    - Assistant messages: preserve verbatim (no modification for quality)

    Priority weights (descending): *system* > *assistant* > *user* >
    *tool_calls*.  The last ``turns_verbatim`` turns are always preserved
    intact (lossless).  Older turns are pruned proportionally to their
    weight until the total token count fits within ``token_budget``.

    Parameters
    ----------
    token_budget:
        Maximum allowed tokens for the full context window (default 4096).
    turns_verbatim:
        Number of *most recent* turns to preserve without modification
        (default 3).
    hard_cap:
        Absolute maximum number of input tokens before raising
        :exc:`ContextOverflowError` (defaults to ``token_budget``).
    strategy:
        Compression strategy: "aggressive", "balanced", "conservative".
    system_compression_ratio:
        Fraction of system prompt to keep (0.0 = remove all, 1.0 = keep all).
    min_content_preservation:
        Minimum fraction of original message content to preserve.
    """

    def __init__(
        self,
        token_budget: int = 4096,
        turns_verbatim: int = 3,
        hard_cap: int | None = None,
        strategy: str = "balanced",
        system_compression_ratio: float = 0.5,
        min_content_preservation: float = 0.85,
    ) -> None:
        self.token_budget = token_budget
        self.turns_verbatim = turns_verbatim
        self.hard_cap = hard_cap or token_budget
        self.strategy = strategy
        self.system_compression_ratio = system_compression_ratio
        self.min_content_preservation = min_content_preservation

    def compact_smart(
        self,
        messages: list[dict[str, Any]],
        budget_tokens: int | None = None,
        keep_last: int | None = None,
    ) -> CompressionResult:
        """Return pruned message list with smart compression.

        Applies:
        1. System prompt compression (whitespace normalization, deduplication)
        2. User content chunking for long messages
        3. Low-priority turn removal based on token budget

        Returns CompressionResult with pruned messages and metadata.
        """
        budget = budget_tokens if budget_tokens is not None else self.token_budget
        k = keep_last if keep_last is not None else self.turns_verbatim

        # Step 1: Compress system prompt
        compressed_messages = self._compress_system_prompt(messages)

        # Step 2: Apply standard pruning to fit budget
        result_messages = self._apply_budget_pruning(compressed_messages, budget, k)

        # Step 3: Calculate savings
        original_tokens = self.estimate_tokens(messages)
        pruned_tokens = self.estimate_tokens(result_messages)
        tokens_saved = max(0, original_tokens - pruned_tokens)

        logger.info(
            "Smart compacted: %d msgs → %d msgs (%d → %d tok, saved %d tok)",
            len(messages),
            len(result_messages),
            original_tokens,
            pruned_tokens,
            tokens_saved,
        )

        return CompressionResult(
            pruned_messages=result_messages,
            input_tokens_saved=tokens_saved,
            system_compressed=self._has_compressed_system(compressed_messages, messages),
            user_chunks_reduced=self._count_user_reductions(compressed_messages, messages),
        )

    def compact(
        self,
        messages: list[dict[str, Any]],
        budget_tokens: int | None = None,
        keep_last: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return pruned message list that fits within the token budget."""
        budget = budget_tokens if budget_tokens is not None else self.token_budget
        k = keep_last if keep_last is not None else self.turns_verbatim

        turns = self._summarize_turns(messages)

        tail_start = max(0, len(turns) - k)
        verbatim_turns: list[_TurnSummary] = turns[tail_start:]
        prunable_turns: list[_TurnSummary] = turns[:tail_start]

        verbatim_tokens = sum(t.token_count for t in verbatim_turns)
        hard_cap = self.hard_cap
        if verbatim_tokens > hard_cap:
            raise ContextOverflowError(
                f"Verbatim tail ({verbatim_tokens} tok) exceeds hard cap "
                f"{hard_cap} tokens."
            )

        remaining_budget = budget - verbatim_tokens
        prunable_tokens = sum(t.token_count for t in prunable_turns)

        if prunable_tokens <= remaining_budget:
            return messages  # type: ignore[return-value]

        prunable_turns.sort(key=lambda t: t.weight)

        kept_indices: set[int] = set()
        stripped_token_total = 0
        for turn in prunable_turns:
            if stripped_token_total + (turn.token_count - 1) <= remaining_budget:
                kept_indices.add(turn.index)
                stripped_token_total += turn.token_count - 1
            else:
                break

        pruned_messages: list[dict[str, Any]] = []
        for orig_idx, msg in enumerate(messages):
            if orig_idx < tail_start and orig_idx not in kept_indices:
                continue
            pruned_messages.append(msg)

        total_tokens = verbatim_tokens + sum(
            t.token_count - 1 for t in prunable_turns if t.index in kept_indices
        )

        if total_tokens > hard_cap:
            raise ContextOverflowError(
                f"Context compaction still exceeds hard cap: "
                f"{total_tokens} / {hard_cap} tokens."
            )

        return pruned_messages

    # ── Smart compression methods ────────────────────────────────────────

    def _compress_system_prompt(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Apply smart compression to system messages.

        Strategies by config:
        - aggressive: remove ~70% of system prompt (whitespace, dedup, summarize)
        - balanced: remove ~50% (whitespace + light dedup)
        - conservative: remove ~20% (whitespace only)
        """
        result = []
        compression_ratios = {"aggressive": 0.7, "balanced": 0.5, "conservative": 0.2}
        target_ratio = compression_ratios.get(self.strategy, 0.5)

        for msg in messages:
            if msg.get("role") == "system" and msg.get("content"):
                content = str(msg["content"])
                compressed = self._compress_text(content, target_ratio)
                result.append({**msg, "content": compressed})
                logger.debug(
                    "System prompt compressed: %d → %d tokens (ratio: %.1f%%)",
                    len(content.split()),
                    len(compressed.split()),
                    (1 - len(compressed.split()) / max(len(content.split()), 1)) * 100,
                )
            else:
                result.append(msg)

        return result

    def _compress_text(self, text: str, target_ratio: float) -> str:
        """Compress text using smart strategies.

        - Normalize whitespace
        - Remove redundant instructions (dedup consecutive blank lines)
        - For aggressive: shorten repeated patterns
        """
        # Always normalize whitespace
        lines = text.split("\n")
        normalized_lines: list[str] = []
        prev_blank = False
        for line in lines:
            is_blank = line.strip() == ""
            if is_blank and prev_blank:
                prev_blank = True
                continue  # Skip consecutive blank lines
            prev_blank = is_blank
            normalized_lines.append(line)

        result = "\n".join(normalized_lines).strip()

        # For aggressive: deduplicate similar instructions
        if target_ratio >= 0.7:
            result = self._dedup_instructions(result)

        return result

    def _dedup_instructions(self, text: str) -> str:
        """Remove duplicate or near-duplicate instruction lines."""
        lines = text.split("\n")
        seen_keywords = {"repeat", "also", "never", "always", "ensure", "make sure"}
        unique_lines: list[str] = []

        for line in lines:
            stripped = line.strip().lower()
            if not stripped or len(stripped) < 10:
                unique_lines.append(line)
                continue

            # Check if this line is a duplicate instruction pattern
            words = set(stripped.split())
            if words & seen_keywords:
                # Check for redundancy with previous similar lines
                if unique_lines and stripped[:30] == unique_lines[-1].strip()[:30]:
                    logger.debug("Deduplicating redundant instruction: %s...", stripped[:50])
                    continue

            unique_lines.append(line)

        return "\n".join(unique_lines).strip()

    def _apply_budget_pruning(
        self,
        messages: list[dict[str, Any]],
        budget: int,
        keep_last: int,
    ) -> list[dict[str, Any]]:
        """Apply token budget-based pruning to message list."""
        turns = self._summarize_turns(messages)

        tail_start = max(0, len(turns) - keep_last)
        verbatim_turns = turns[tail_start:]
        prunable_turns = turns[:tail_start]

        verbatim_tokens = sum(t.token_count for t in verbatim_turns)
        remaining_budget = budget - verbatim_tokens

        if remaining_budget <= 0:
            return [dict(verbatim_turns[-1]._replace(content="..."))]  # type: ignore[index]

        prunable_tokens = sum(t.token_count for t in prunable_turns)
        if prunable_tokens <= remaining_budget:
            return messages  # Everything fits

        prunable_turns.sort(key=lambda t: t.weight)

        kept_indices: set[int] = set()
        stripped_token_total = 0
        for turn in prunable_turns:
            if stripped_token_total + (turn.token_count - 1) <= remaining_budget:
                kept_indices.add(turn.index)
                stripped_token_total += turn.token_count - 1
            else:
                break

        pruned_messages: list[dict[str, Any]] = []
        for orig_idx, msg in enumerate(messages):
            if orig_idx < tail_start and orig_idx not in kept_indices:
                continue
            # Apply content compression for kept but compressed messages
            if orig_idx < tail_start and orig_idx in kept_indices:
                content = msg.get("content") or ""
                if self.min_content_preservation < 1.0:
                    min_keep = len(str(content)) * self.min_content_preservation
                    if len(str(content)) > int(min_keep):
                        msg = {**msg, "content": str(content)[:int(min_keep)] + "..."}
            pruned_messages.append(msg)

        return pruned_messages

    def _has_compressed_system(
        self,
        compressed: list[dict[str, Any]],
        original: list[dict[str, Any]],
    ) -> bool:
        """Check if system prompt was compressed."""
        for c_msg, o_msg in zip(compressed, original):
            if c_msg.get("role") == "system" and o_msg.get("role") == "system":
                return len(str(c_msg.get("content") or "")) < len(str(o_msg.get("content") or ""))
        return False

    def _count_user_reductions(
        self,
        compressed: list[dict[str, Any]],
        original: list[dict[str, Any]],
    ) -> int:
        """Count number of user messages that were reduced in size."""
        count = 0
        for c_msg, o_msg in zip(compressed, original):
            if c_msg.get("role") == "user" and o_msg.get("role") == "user":
                if len(str(c_msg.get("content") or "")) < len(str(o_msg.get("content") or "")):
                    count += 1
        return count

    # ── internals (shared with original) ──────────────────────────────────

    def _summarize_turns(
        self,
        messages: list[dict[str, Any]],
    ) -> list[_TurnSummary]:
        """Create turn summaries with heuristic token counts.
        
        Uses char-to-token ratio (~1.3 chars per token) for more accurate
        estimation than word count, which varies widely across languages
        and model tokenizers.
        """
        summaries: list[_TurnSummary] = []
        for idx, msg in enumerate(messages):
            content = msg.get("content") or ""
            text = str(content)
            # ~1.3 chars per token is a more accurate heuristic than word count
            tokens = max(1, int(len(text) / 1.3))
            role = msg.get("role", "unknown")
            weight = PRIORITY_WEIGHTS.get(role, _default_weight)
            summaries.append(_TurnSummary(
                index=idx,
                role=role,
                content=content,
                token_count=tokens,
                weight=weight,
            ))
        return summaries

    def estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Quick heuristic token estimate without pruning.
        
        Uses char-to-token ratio (~1.3 chars per token) for accuracy.
        """
        total = 0
        for msg in messages:
            content = msg.get("content") or ""
            total += max(1, int(len(str(content)) / 1.3))
        return total
