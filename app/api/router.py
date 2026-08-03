"""FastAPI router for TokenSieve's /v1/chat/completions endpoint.

Validates requests, optimizes input tokens, controls output budget,
forwards to upstream LLM, and returns enriched response with savings metadata.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Request
from starlette.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.models.schemas import (
    CompletionRequest,
    ModelTier,
)
from app.services.cost_tracker import CostCalculator
from app.services.input_optimizer import InputOptimizer
from app.services.output_budget import OutputBudget
from app.services.proxy import ProxyError, ProxyService
from app.services.token_counter import TokenProfilingService

logger = logging.getLogger(__name__)


def _json_log(level: str, event: str, **kwargs: object) -> None:
    """Emit structured JSON log entry."""
    payload = {"level": level, "event": event, **kwargs}
    getattr(logger, level)(json.dumps(payload))


def _make_error_response(
    *,
    status_code: int,
    model: str | None,
    latency_ms: int,
    input_tokens: int,
    error_msg: str,
    cost_usd: float = 0.0,
) -> JSONResponse:
    """Build a standardized error JSONResponse."""
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "model": model or "unknown",
            "cost_usd": cost_usd,
            "latency_ms": latency_ms,
            "tokens": {"input": input_tokens, "output": 0},
            "error": error_msg,
        },
    )


def _build_router() -> APIRouter:
    """Create and configure the main API router."""
    local_router = APIRouter()

    async def get_settings_dep(request: Request) -> Settings:
        """Dependency: extract settings from FastAPI app."""
        return request.app.state.settings  # type: ignore[attr-defined]

    @local_router.post("/v1/chat/completions", response_model=None)
    async def handle_chat_completions(
        body: CompletionRequest,
        request: Request,
        settings: Settings = Depends(get_settings_dep),
    ) -> JSONResponse:
        """Main endpoint: validate → optimize → budget → proxy → respond.

        Query param enable_optimization=true triggers input + output optimization.
        """
        request_id = str(uuid.uuid4())
        start_ns = time.perf_counter()

        _json_log("info", "request_start", request_id=request_id)

        # ── Resolve dependencies ──────────────────────────────────────
        token_service: TokenProfilingService = request.app.state.token_service  # type: ignore[attr-defined]
        proxy_service: ProxyService = request.app.state.proxy_service  # type: ignore[attr-defined]

        model = body.model or settings.default_model
        tier = CostCalculator.map_tier(model)

        # ── Optimization flag ──────────────────────────────────────────
        optimization_param = request.query_params.get("optimization")
        enable_optimization = settings.context_optimization_enabled
        if optimization_param is not None:
            enable_optimization = optimization_param.lower() not in ("false", "0", "")

        # ── Token count (original) ─────────────────────────────────────
        original_input_tokens = await token_service.count_tokens(body.messages, model)

        # ── Prepare messages for forwarding ────────────────────────────
        messages_to_forward = [m.model_copy() for m in body.messages]

        # Track optimization metadata
        input_tokens_before = original_input_tokens.input_tokens
        input_tokens_after = input_tokens_before
        directive_applied = "none"
        effective_max_tokens: int | None = body.max_tokens

        if enable_optimization:
            # 1. Input optimization: dedup words + merge overlapping messages
            input_optimizer = InputOptimizer(
                overlap_threshold=settings.min_content_preservation_ratio,
            )
            messages_to_forward, input_tokens_before, input_tokens_after = await input_optimizer.optimize(
                messages_to_forward,
                token_service,
                model,
            )

            logger.info(
                "Input tokens: %d → %d before directive (saved %d)",
                input_tokens_before,
                input_tokens_after,
                max(0, input_tokens_before - input_tokens_after),
            )

            # 2. Output budget: directive + max_tokens cap
            output_budget = OutputBudget(
                default_max_tokens=500,
                enable_directive=True,
            )
            messages_to_forward, effective_max_tokens, directive_applied = output_budget.apply(
                messages_to_forward,
                body.max_tokens,
            )

            # Override max_tokens in forwarded request if we set a cap
            if effective_max_tokens is not None and effective_max_tokens != body.max_tokens:
                logger.info(
                    "Output budget: max_tokens set to %d",
                    effective_max_tokens,
                )

        # ── Cost check (pre-forward) ───────────────────────────────────
        input_count = input_tokens_after if enable_optimization else input_tokens_before
        estimated_cost = CostCalculator.calculate(
            input_count, original_input_tokens.output_tokens, tier
        )
        if estimated_cost > settings.cost_threshold_usd:
            _json_log(
                "warn",
                "cost_threshold_exceeded",
                request_id=request_id,
                cost=estimated_cost,
                threshold=settings.cost_threshold_usd,
            )
            latency_ms = int((time.perf_counter() - start_ns) * 1000)
            return _make_error_response(
                status_code=429,
                model=model,
                latency_ms=latency_ms,
                input_tokens=input_count,
                error_msg=f"Estimated cost ${estimated_cost:.6f} exceeds threshold ${settings.cost_threshold_usd:.2f}",
                cost_usd=estimated_cost,
            )

        # ── Forward to upstream ─────────────────────────────────────────
        final_input_tokens = input_count
        final_output_tokens = original_input_tokens.output_tokens
        cost_usd = 0.0
        output_content = ""

        # Build payload
        forward_body = body.model_copy()
        forward_body.messages = messages_to_forward  # type: ignore[assignment]
        if effective_max_tokens is not None:
            forward_body.max_tokens = effective_max_tokens

        try:
            result = await proxy_service.forward(
                forward_body.model_dump(by_alias=True, exclude_none=True),
                stream=False,
            )

            raw_data = result["raw"] if isinstance(result, dict) else {}
            actual_output_tokens = 0
            actual_input_tokens = None

            if isinstance(raw_data, dict):
                # OpenAI v1/chat/completions format
                usage = raw_data.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    actual_output_tokens = usage.get("completion_tokens", 0)
                    actual_input_tokens = usage.get("prompt_tokens", input_count)
                    choices = raw_data.get("choices", [])
                    if choices:
                        message = choices[0].get("message", {})
                        output_content = message.get("content", "") or ""

                # Ollama /api/chat format
                if actual_output_tokens == 0:
                    actual_output_tokens = raw_data.get("eval_count", 0)
                    actual_input_tokens = raw_data.get("prompt_eval_count", actual_input_tokens)
                    msg = raw_data.get("message", {})
                    if isinstance(msg, dict):
                        output_content = msg.get("content", "") or ""

            # Fallback: count via tokenizer if no usage data
            if output_content and actual_output_tokens == 0:
                actual_output_tokens = await token_service.count_response_tokens(
                    output_content, model
                )

            final_input_tokens = actual_input_tokens if actual_input_tokens is not None else input_count
            final_output_tokens = actual_output_tokens if actual_output_tokens > 0 else original_input_tokens.output_tokens
            cost_usd = CostCalculator.calculate(final_input_tokens, final_output_tokens, tier)

        except ProxyError as exc:
            latency_ms = int((time.perf_counter() - start_ns) * 1000)
            _json_log("error", "proxy_error", request_id=request_id, error=exc.message)
            return _make_error_response(
                status_code=exc.status_code or 502,
                model=model,
                latency_ms=latency_ms,
                input_tokens=input_count,
                error_msg=f"proxy_error: {exc.message}",
            )

        # ── Build response ─────────────────────────────────────────────
        latency_ms = int((time.perf_counter() - start_ns) * 1000)

        _json_log(
            "info",
            "request_complete",
            request_id=request_id,
            input_tokens=final_input_tokens,
            output_tokens=final_output_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            model_tier=tier.value,
        )

        response_data: dict[str, Any] = {
            "id": f"chatcmpl-{request_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": output_content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": final_input_tokens,
                "completion_tokens": final_output_tokens,
                "total_tokens": final_input_tokens + final_output_tokens,
            },
            "optimization": {
                "enabled": enable_optimization,
                "input_tokens_original": input_tokens_before,
                "input_tokens_optimized": input_tokens_after,
                "input_tokens_saved": max(0, input_tokens_before - input_tokens_after),
                "output_tokens": final_output_tokens,
                "directive_applied": directive_applied,
                "max_tokens_capped": effective_max_tokens,
            },
        }

        return JSONResponse(status_code=200, content=response_data)

    return local_router


# Module-level accessor (mounted in main.py)
router = _build_router()
