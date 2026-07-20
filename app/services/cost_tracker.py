"""Cost calculation service for TokenSieve.

Deterministic pricing matrix mapping model tiers and token counts to USD.
All rates are mock/local for Phase 1 — easily swappable for production rates later.
"""

from __future__ import annotations

import logging

from app.models.schemas import ModelTier

logger = logging.getLogger(__name__)

# Pricing per 1M tokens (input, output) by tier — mock rates for Phase 1
PRICING_MATRIX: dict[str, tuple[float, float]] = {
    ModelTier.LOCAL.value: (0.0, 0.0),
    ModelTier.CHEAP.value: (0.25, 0.75),
    ModelTier.PREMIUM.value: (10.00, 30.00),
}


class CostCalculator:
    """Calculates request cost from token counts and model tier."""

    @staticmethod
    def calculate(
        input_tokens: int,
        output_tokens: int,
        model_tier: ModelTier | str,
    ) -> float:
        """Deterministically compute USD cost.

        Args:
            input_tokens: Number of input tokens.
            output_tokens: Number of output tokens.
            model_tier: Pricing tier classification.

        Returns:
            Cost in USD rounded to 6 decimal places.

        Raises:
            ValueError: If token counts are negative.
        """
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError(
                f"Token counts must be non-negative: got input={input_tokens}, output={output_tokens}"
            )

        tier_key = model_tier if isinstance(model_tier, str) else model_tier.value
        input_price_per_million, output_price_per_million = PRICING_MATRIX.get(
            tier_key, PRICING_MATRIX[ModelTier.PREMIUM.value]
        )

        # Deterministic float arithmetic
        cost = (input_tokens * input_price_per_million) / 1_000_000.0 + (
            output_tokens * output_price_per_million
        ) / 1_000_000.0

        # Round to 6 decimal places for currency precision
        return round(cost, 6)

    @staticmethod
    def map_tier(model: str) -> ModelTier:
        """Classify a model name into a pricing tier."""
        lower_model = model.lower()
        if any(kw in lower_model for kw in ("local", "mock", "dummy")):
            return ModelTier.LOCAL
        if any(kw in lower_model for kw in ("gpt-3", "gpt-4o-mini", "claude-3-haiku")):
            return ModelTier.CHEAP
        return ModelTier.PREMIUM

    @staticmethod
    async def calculate_async(
        input_tokens: int,
        output_tokens: int,
        model: str,
    ) -> float:
        """Async wrapper around calculate for uniform service calls."""
        tier = CostCalculator.map_tier(model)
        return CostCalculator.calculate(input_tokens, output_tokens, tier)


# Module-level singleton accessor
_calculator: CostCalculator | None = None


async def get_cost_calculator() -> CostCalculator:
    """Return the global CostCalculator singleton (just returns instance for Phase 1)."""
    global _calculator
    if _calculator is None:
        _calculator = CostCalculator()
    return _calculator