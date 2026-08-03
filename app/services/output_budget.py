"""Output token budget control for TokenSieve.

Applies concise directives and dynamic max_tokens capping
to reduce expensive output tokens before the LLM generates.
"""

from __future__ import annotations

import logging
from typing import Any

from app.models.schemas import ChatMessage

logger = logging.getLogger(__name__)

# Keywords mapped to reasonable output token caps
_OUTPUT_CAP_KEYWORDS: list[tuple[str, int]] = [
    # Short responses: summary, TL;DR, brief questions
    ("summarize", 200),
    ("tl;dr", 150),
    ("brief", 150),
    ("short", 150),
    ("one sentence", 100),
    ("one line", 80),
    ("yes or no", 50),
    # Medium responses: explanations, descriptions
    ("explain", 500),
    ("describe", 500),
    ("define", 300),
    ("what is", 300),
    ("how does", 500),
    # Long responses: design, writing, code
    ("design", 1000),
    ("architect", 1000),
    ("write", 800),
    ("generate code", 1000),
    ("create a", 800),
]

# Concise directive text appended to system prompt
_CONCISE_DIRECTIVE = ". Be succinct."


class OutputBudget:
    """Controls output tokens via pre-generation directives and max_tokens capping.

    Strategy:
    1. Append a minimal conciseness directive to system prompt
    2. Estimate appropriate max_tokens based on request intent keywords
    3. Only cap if user didn't explicitly set max_tokens
    """

    def __init__(
        self,
        default_max_tokens: int | None = 500,
        enable_directive: bool = True,
    ) -> None:
        """
        Args:
            default_max_tokens: Cap for requests with no clear intent. None = no cap.
            enable_directive: Whether to append concise directive to system.
        """
        self.default_max_tokens = default_max_tokens
        self.enable_directive = enable_directive

    def apply(
        self,
        messages: list[ChatMessage],
        request_max_tokens: int | None = None,
    ) -> tuple[list[ChatMessage], int | None, str]:
        """Apply output budgets and return (messages, capped_max_tokens, directive_info).

        Args:
            messages: Original messages (may have been input-optimized).
            request_max_tokens: User's explicit max_tokens if set.

        Returns:
            - Messages with directive applied
            - Effective max_tokens cap (user's if set, estimated if not)
            - String describing what directive was applied
        """
        optimized = list(messages)
        directive_applied = "none"

        # 1. Apply conciseness directive
        if self.enable_directive and optimized:
            optimized, directive_applied = self._apply_directive(optimized)

        # 2. Estimate or set max_tokens cap
        effective_cap = self._estimate_max_tokens(
            optimized,
            request_max_tokens,
        )

        logger.info(
            "OutputBudget: directive=%s, max_tokens=%s",
            directive_applied,
            effective_cap,
        )

        return optimized, effective_cap, directive_applied

    def _apply_directive(
        self,
        messages: list[ChatMessage],
    ) -> tuple[list[ChatMessage], str]:
        """Append concise directive to system prompt or create one."""
        optimized = []

        # Find existing system message
        system_idx = None
        for i, msg in enumerate(messages):
            if msg.role == "system":
                system_idx = i
                break

        if system_idx is not None:
            # Append directive to existing system prompt
            sys_msg = messages[system_idx]
            new_content = (sys_msg.content or "") + _CONCISE_DIRECTIVE
            optimized_msg = sys_msg.model_copy(
                update={"content": new_content.strip()}
            )
            optimized.extend(messages[: system_idx + 1])
            optimized[-1] = optimized_msg
            optimized.extend(messages[system_idx + 1:])
            directive_applied = "appended"
        else:
            # Insert minimal system message with directive
            sys_msg = ChatMessage(role="system", content=_CONCISE_DIRECTIVE.strip())
            optimized.insert(0, sys_msg)
            for msg in messages:
                if msg.role != "system":
                    optimized.append(msg)
            directive_applied = "inserted"

        return optimized, directive_applied

    def _estimate_max_tokens(
        self,
        messages: list[ChatMessage],
        request_max_tokens: int | None,
    ) -> int | None:
        """Estimate max_tokens cap based on request intent.

        If user explicitly set max_tokens, respect it (but cap if over 10k).
        If user didn't set max_tokens, estimate from content keywords.
        """
        # If user explicitly set max_tokens, use it
        if request_max_tokens is not None:
            effective = request_max_tokens
            # Cap very high values to prevent runaway generation
            if effective > 10_000:
                effective = 5_000
            return effective

        # Estimate from request content
        estimated_cap = self._estimate_from_content(messages)

        if estimated_cap is not None:
            return estimated_cap

        # Default cap
        return self.default_max_tokens

    def _estimate_from_content(self, messages: list[ChatMessage]) -> int | None:
        """Scan the last user message for intent keywords and return estimated cap."""
        # Find the last user message (the actual request)
        last_user = None
        for msg in reversed(messages):
            if msg.role == "user" and msg.content:
                last_user = msg.content
                break

        if not last_user:
            return self.default_max_tokens

        content_lower = last_user.lower()

        # Check keywords (order matters — more specific first)
        for keyword, cap in _OUTPUT_CAP_KEYWORDS:
            if keyword in content_lower:
                return cap

        # No matching keywords — return default cap
        return self.default_max_tokens
