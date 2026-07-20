"""Tokenizer strategy registry with auto-discovery and hot-swap support.

Registers named strategies at startup, resolves by model prefix, and
exposes ``register()``, ``swap()``, and ``remove()`` for runtime mutation
without server restart.
"""

from __future__ import annotations

import logging
from typing import Any

from app.services.tokenization.base import BaseTokenizerStrategy
from app.services.tokenization.strategies import FallbackStrategy, TiktokenStrategy

logger = logging.getLogger(__name__)


class TokenizerRegistry:
    """Dynamically resolves and caches tokenization strategies based on model
    destination.

    The registry auto-discovers common models by mapping them to the most
    appropriate encoding name at instantiation time.

    Parameters
    ----------
    default_encoding:
        Fallback tiktoken encoding name when no specific mapping matches.
    """

    #: Built-in model → encoding mapping (subset of widely-used combos)
    _MODEL_ENCODING_MAP: dict[str, str] = {
        "gpt-4o": "o200k_base",
        "gpt-4-turbo": "cl100k_base",
        "gpt-4": "cl100k_base",
        "gpt-3.5-turbo": "cl100k_base",
        "llama3-70b-8192": "cl100k_base",
        "llama3-8b-8192": "cl100k_base",
        "qwen35b": "p50k_base",
    }

    def __init__(self, default_encoding: str = "cl100k_base") -> None:
        self._default_encoding = default_encoding
        self._strategies: dict[str, BaseTokenizerStrategy] = {}
        # Pre-populate from built-in mapping
        for model_prefix, encoding in self._MODEL_ENCODING_MAP.items():
            self._strategies[model_prefix] = TiktokenStrategy(encoding_name=encoding)
        logger.info(
            "TokenizerRegistry initialized with %d strategies (default=%s)",
            len(self._strategies),
            default_encoding,
        )

    # ── registration API ───────────────────────────────────────────────

    def register(self, name: str, strategy: BaseTokenizerStrategy) -> None:
        """Register or overwrite a strategy under *name*.

        Parameters
        ----------
        name:
            Unique key (e.g. model name or alias).
        strategy:
            Concrete :class:`BaseTokenizerStrategy` instance.
        """
        self._strategies[name] = strategy
        logger.info("Registered tokenizer strategy: %s", name)

    def swap(self, name: str, new_strategy: BaseTokenizerStrategy) -> BaseTokenizerStrategy:
        """Replace the existing strategy for *name* and return the old one.

        Raises
        ------
        KeyError
            If *name* is not currently registered.
        """
        if name not in self._strategies:
            raise KeyError(f"No registered strategy found for '{name}'.")
        old = self._strategies[name]
        self._strategies[name] = new_strategy
        logger.info("Swapped tokenizer strategy: %s (old=%s, new=%s)", name, type(old).__name__, type(new_strategy).__name__)
        return old

    def remove(self, name: str) -> BaseTokenizerStrategy:
        """Remove and return the strategy for *name*.

        Raises
        ------
        KeyError
            If *name* is not registered.
        """
        if name not in self._strategies:
            raise KeyError(f"No registered strategy found for '{name}'.")
        return self._strategies.pop(name)

    # ── resolution API ─────────────────────────────────────────────────

    def resolve(self, model_name: str) -> BaseTokenizerStrategy:
        """Resolve the best strategy for *model_name*.

        Resolution order
        ----------------
        1. Exact match in registry.
        2. Prefix match (``model_name.startswith(prefix)``).
        3. Fall back to a new :class:`TiktokenStrategy` built from
           ``_default_encoding``.
        """
        # 1 — exact
        if model_name in self._strategies:
            return self._strategies[model_name]

        # 2 — prefix match (longest prefix wins)
        best_prefix: str | None = None
        for prefix in self._strategies:
            if model_name.startswith(prefix):
                if best_prefix is None or len(prefix) > len(best_prefix):
                    best_prefix = prefix
        if best_prefix is not None:
            return self._strategies[best_prefix]

        # 3 — fallback
        logger.warning("No strategy matched '%s'; falling back to default (%s)", model_name, self._default_encoding)
        return TiktokenStrategy(encoding_name=self._default_encoding)

    def get_strategy(self, model_name: str) -> BaseTokenizerStrategy:
        """Alias for :meth:`resolve` (backward-compatible with Phase 1)."""
        return self.resolve(model_name)

    @property
    def registered_names(self) -> list[str]:
        """Return a sorted list of currently registered strategy names."""
        return sorted(self._strategies.keys())


# Global singleton shared across the application.
tokenizer_registry = TokenizerRegistry()
