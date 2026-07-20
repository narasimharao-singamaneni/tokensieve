"""Abstract base class for tokenizer strategies in TokenSieve.

Establishes the contract that all concrete tokenization strategies
must implement to be registered with the StrategyRegistry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.models.schemas import ChatMessage


class BaseTokenizerStrategy(ABC):
    """Abstract base class establishing the contract for all token-counting
    strategies inside TokenSieve.

    Every concrete strategy must implement:
    - ``count_tokens()`` — total token count for a list of messages.
    - ``tokenize()``   — return raw token ids (or id-like representation).
    """

    @abstractmethod
    def count_tokens(self, messages: list[ChatMessage]) -> int:
        """Return the total number of tokens for the given messages."""

    @abstractmethod
    def tokenize(self, text: str) -> list[int]:
        """Encode *text* into a list of integer token ids.

        Parameters
        ----------
        text:
            The raw string to encode.

        Returns
        -------
        list[int]
            Token ids in order.
        """
