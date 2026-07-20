"""FastAPI router for TokenSieve's /v1/chat/completions endpoint.

Validates incoming requests via Pydantic schemas, profiles tokens,
calculates costs, and forwards to upstream via ProxyService.
All logging is structured JSON with a request_id per call.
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
    UsageInfo,
)
from app.services.context_pruner import ContextCompactor, ContextOverflowError
from app.services.cost_tracker import CostCalculator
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


def _usage(in_t: int, out_t: int) -> UsageInfo:
    """Helper to build UsageInfo for responses."""
    return UsageInfo(input=in_t, output=out_t)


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
        """Main endpoint: validate → count → cost → proxy → respond."""
        request_id = str(uuid.uuid4())
        start_ns = time.perf_counter()

        _json_log("info", "request_start", request_id=request_id)

        # Resolve dependencies from FastAPI app state
        token_service: TokenProfilingService = request.app.state.token_service  # type: ignore[attr-defined]
        proxy_service: ProxyService = request.app.state.proxy_service  # type: ignore[attr-defined]

        model = body.model or settings.default_model
        tier = CostCalculator.map_tier(model)

        # Token counting (pre-forward)
        token_count = await token_service.count_tokens(body.messages, model)
        input_tokens = token_count.input_tokens
        output_estimate = token_count.output_tokens

        _json_log(
            "info",
            "token_counted",
            request_id=request_id,
            input_tokens=input_tokens,
            output_estimate=output_estimate,
            model_tier=tier.value,
        )

        # Context optimization & conciseness directive injection
        original_messages = list(body.messages)
        messages_to_forward = [m.model_copy() for m in body.messages]

        # Inject conciseness directive if enabled
        conciseness_effective = "disabled"
        if settings.conciseness_enabled and messages_to_forward:
            directive_map = {
                "auto": "(Be concise) You must keep your response under 100 words.",
                "aggressive": "(CRITICAL: Be as concise as possible. Minimum word count required. No filler.)",
                "balanced": "(Be concise) Keep your response brief and to the point.",
                "conservative": "(Try to be concise when possible)",
            }
            directive_text = directive_map.get(settings.conciseness_level, "")

            has_system = any(m.role == "system" for m in messages_to_forward)
            if has_system:
                for i, msg in enumerate(messages_to_forward):
                    if msg.role == "system":
                        current = msg.content or ""
                        messages_to_forward[i] = msg.model_copy(
                            update={"content": f"{directive_text} {current}".strip()}
                        )
                        break
            else:
                first_role = messages_to_forward[0].role if messages_to_forward else "user"
                messages_to_forward.insert(
                    0,
                    body.messages[0].model_copy(update={"role": "system", "content": directive_text}),
                )
            conciseness_effective = settings.conciseness_level

        # Apply context optimization if enabled
        pruned_count = 0
        tokens_saved = 0
        messages_pruned = False
        if settings.context_optimization_enabled and input_tokens > settings.context_token_threshold:
            compactor = ContextCompactor(
                token_budget=settings.context_token_budget,
                strategy=settings.context_strategy or "balanced",
            )
            msg_dicts = [m.model_dump(by_alias=True, exclude_none=True) for m in messages_to_forward]
            original_tokens = compactor.estimate_tokens(msg_dicts)
            try:
                pruned = compactor.compact(msg_dicts, budget_tokens=settings.context_token_budget)
                pruned_tokens = compactor.estimate_tokens(pruned)
                tokens_saved = max(0, original_tokens - pruned_tokens)

                if pruned and body.messages:
                    first_msg_type = type(body.messages[0])
                    messages_to_forward = [
                        first_msg_type.model_validate(p) for p in pruned
                    ]
                    messages_pruned = True
                pruned_count = len(msg_dicts) - len(pruned)
            except ContextOverflowError as exc:
                # Tail messages exceed budget — fall back to unpruned (no-op).
                logger.warning("Context overflow, skipping pruning: %s", exc)
                tokens_saved = 0
                pruned_count = 0

        # Cost check (pre-forward threshold gate)
        estimated_cost = CostCalculator.calculate(
            input_tokens, output_estimate, tier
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
                input_tokens=input_tokens,
                error_msg=f"Estimated cost ${estimated_cost:.6f} exceeds threshold ${settings.cost_threshold_usd:.2f}",
                cost_usd=estimated_cost,
            )

        # Forward to upstream (non-streaming)
        final_input_tokens = input_tokens
        final_output_tokens = output_estimate
        cost_usd = 0.0
        output_content = ""

        # Build payload for forwarding: use pruned messages if context optimization was applied
        forward_body = body.model_copy()
        if messages_pruned:
            forward_body.messages = messages_to_forward  # type: ignore[assignment]

        try:
            result = await proxy_service.forward(
                forward_body.model_dump(by_alias=True, exclude_none=True),
                stream=False,
            )

            raw_data = result["raw"] if isinstance(result, dict) else {}
            actual_output_tokens = 0
            actual_input_tokens = None

            if isinstance(raw_data, dict):
                # Try OpenAI v1/chat/completions format first
                usage = raw_data.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    actual_output_tokens = usage.get("completion_tokens", 0)
                    actual_input_tokens = usage.get("prompt_tokens", input_tokens)
                    choices = raw_data.get("choices", [])
                    if choices:
                        message = choices[0].get("message", {})
                        output_content = message.get("content", "") or ""

                # Fall back to Ollama /api/chat format
                if actual_output_tokens == 0:
                    actual_output_tokens = raw_data.get("eval_count", 0)
                    actual_input_tokens = raw_data.get("prompt_eval_count", actual_input_tokens)
                    msg = raw_data.get("message", {})
                    if isinstance(msg, dict):
                        output_content = msg.get("content", "") or ""

            # Count actual output tokens via tokenizer if we have content but no usage count
            if output_content and actual_output_tokens == 0:
                actual_output_tokens = await token_service.count_response_tokens(
                    output_content, model
                )

            final_input_tokens = actual_input_tokens if actual_input_tokens is not None else input_tokens
            final_output_tokens = actual_output_tokens if actual_output_tokens > 0 else output_estimate
            cost_usd = CostCalculator.calculate(final_input_tokens, final_output_tokens, tier)

        except ProxyError as exc:
            latency_ms = int((time.perf_counter() - start_ns) * 1000)
            _json_log("error", "proxy_error", request_id=request_id, error=exc.message)
            return _make_error_response(
                status_code=exc.status_code or 502,
                model=model,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                error_msg=f"proxy_error: {exc.message}",
            )

        # Build response envelope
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

        # Calculate pruned tokens for savings field
        # Count pruned messages locally using the same tokenizer for accurate comparison
        if messages_pruned:
            # Rebuild pruned message objects to count their tokens locally
            pruned_messages_for_counting = list(body.messages)
            compactor_local = ContextCompactor(
                token_budget=settings.context_token_budget,
                strategy=settings.context_strategy or "balanced",
            )
            msg_dicts_pruned = [m.model_dump(by_alias=True, exclude_none=True) for m in pruned_messages_for_counting]
            try:
                pruned_local = compactor_local.compact(msg_dicts_pruned, budget_tokens=settings.context_token_budget)
                post_prune_tokens = compactor_local.estimate_tokens(pruned_local) if pruned_local else len(msg_dicts_pruned)
            except ContextOverflowError:
                post_prune_tokens = input_tokens
        else:
            post_prune_tokens = input_tokens
        
        pre_prune_tokens = input_tokens  # always use the locally computed pre-prune count
        pruned_delta = max(0, pre_prune_tokens - post_prune_tokens)

        response_data = {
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
            "savings": {
                "input_tokens_before_prune": pre_prune_tokens,
                "input_tokens_after_prune": post_prune_tokens,
                "input_tokens_pruned": pruned_delta,
                "cost_usd": round(cost_usd, 6),
                "conciseness_applied": conciseness_effective != "disabled",
                "pruning_strategy": settings.context_strategy if settings.context_optimization_enabled else None,
            },
        }

        return JSONResponse(status_code=200, content=response_data)

    return local_router


# Module-level accessor (mounted in main.py)
router = _build_router()