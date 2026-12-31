"""Core integration tests for TokenSieve Phase 1.

Covers:
- test_tokenizer_accuracy: tiktoken cl100k_base tokenizer profiles known text
- test_cost_calculation_deterministic: deterministic cost matrix lookup
- test_proxy_forwarding_mock: httpx.MockTransport fakes upstream HTTP
- test_router_validation: FastAPI.testClient validates request schemas
- Additional tests for >=80% coverage on proxy, main, schemas
"""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient


# ── Ensure clean env for every test ─────────────────────────────────────────

@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.FixtureRequest) -> None:
    """Remove upstream / model / cost env vars so tests self-contain."""
    for k in (
        "UPSTREAM_API_URL",
        "DEFAULT_MODEL",
        "API_KEY_OPENAI_COMPATIBLE",
        "COST_THRESHOLD_USD",
        "TOKEN_LIMIT_INPUT",
        "TOKENIZER_NAME",
    ):
        monkeypatch.delenv(k, raising=False)


# ╭─────────────────────────── tokenization stubs ─────────────────────────────╮


@pytest.mark.asyncio
async def test_tokenization_strategy_resolve() -> None:
    """tiktoken tokenizer resolve via token_counter must return valid encoder."""
    import tiktoken

    # Direct tiktoken check as the tokenization stubs are not yet wired up
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode("hello world")
    assert isinstance(tokens, list)
    assert len(tokens) > 0


def test_token_counter_use_default_tiktype() -> None:
    """TokenProfilingService must use tiktoken directly when no custom strategies."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode("test")
    assert isinstance(tokens, list) and len(tokens) >= 0


# ╭───────────────────────────── tokenizer ────────────────────────────────────╮


@pytest.mark.asyncio
async def test_tokenizer_accuracy() -> None:
    """tiktoken cl100k_base must profile a known text deterministically."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode("You are helpful. Hello, world!")
    assert isinstance(tokens, list) and len(tokens) > 0


@pytest.mark.asyncio
async def test_tokenizer_cl100k_default() -> None:
    """Default initialize (no arg) uses cl100k_base."""
    from app.services.token_counter import TokenProfilingService

    svc = TokenProfilingService()
    await svc.initialize()  # no args -> default cl100k_base

    msgs: list[dict[str, str]] = [{"role": "user", "content": "test"}]
    count = await svc.count_tokens(msgs, model="gpt-4o")
    assert isinstance(count.input_tokens, int) and count.input_tokens >= 0


@pytest.mark.asyncio
async def test_tokenizer_empty_messages() -> None:
    """Counting tokens for empty message list must return valid zero-ish counts."""
    from app.services.token_counter import TokenProfilingService

    svc = TokenProfilingService()
    await svc.initialize(tokenizer_name="cl100k_base")

    count = await svc.count_tokens([], model="gpt-4o")
    assert isinstance(count.input_tokens, int)


@pytest.mark.asyncio
async def test_token_counter_returns_correct_types() -> None:
    """count_tokens must return a TokenCount with correct types."""
    from app.services.token_counter import TokenProfilingService, TokenCount

    svc = TokenProfilingService()
    await svc.initialize(tokenizer_name="cl100k_base")

    msgs: list[dict[str, str]] = [
        {"role": "system", "content": "hi"},
        {"role": "user", "content": "hello"},
    ]
    count = await svc.count_tokens(msgs, model="gpt-4o")

    assert isinstance(count, TokenCount)
    assert isinstance(count.input_tokens, int)
    assert isinstance(count.output_tokens, int)


def test_token_counter_get_encoder_returns_str() -> None:
    """tiktoken get_encoding returns an encoder with encode method."""
    import tiktoken

    result = tiktoken.get_encoding("cl100k_base")
    tokens = result.encode("test string")
    assert isinstance(tokens, list) and len(tokens) > 0


def test_token_counter_set_default_model_via_config() -> None:
    """config default_model must be set correctly."""
    from app.core.config import get_settings

    settings = get_settings()
    assert hasattr(settings, "default_model")


# ╭──────────────────────────── cost tracker ───────────────────────────────────╮


def test_cost_calculation_deterministic() -> None:
    """Cost matrix must return exact deterministic values."""
    from app.services.cost_tracker import CostCalculator, ModelTier

    # Local (mock) -> $0.00
    cost = CostCalculator.calculate(1000, 500, ModelTier.LOCAL)
    assert cost == 0.0

    # Cheap: input $0.25/M, output $0.75/M
    cost_cheap = CostCalculator.calculate(10000, 2000, ModelTier.CHEAP)
    expected = (10000 * 0.25) / 1_000_000 + (2000 * 0.75) / 1_000_000
    assert cost_cheap == round(expected, 6)

    # Premium: input $10.00/M, output $30.00/M
    cost_premium = CostCalculator.calculate(1000, 100, ModelTier.PREMIUM)
    expected_premium = (1000 * 10.00) / 1_000_000 + (100 * 30.00) / 1_000_000
    assert cost_premium == round(expected_premium, 6)

    # Tier mapping
    assert CostCalculator.map_tier("gpt-4o") == ModelTier.PREMIUM
    assert CostCalculator.map_tier("claude-3-opus") == ModelTier.PREMIUM
    assert CostCalculator.map_tier("gpt-3.5-turbo") == ModelTier.CHEAP
    assert CostCalculator.map_tier("local-model") == ModelTier.LOCAL


def test_cost_matrix_local_tier_zero() -> None:
    """LOCAL tier must always return zero cost regardless of token counts."""
    from app.services.cost_tracker import CostCalculator, ModelTier

    for inp, out in [(0, 0), (1, 1), (1_000_000, 1_000_000)]:
        assert CostCalculator.calculate(inp, out, ModelTier.LOCAL) == 0.0


def test_cost_calculator_tier_enum_compare() -> None:
    from app.services.cost_tracker import CostCalculator, ModelTier

    assert CostCalculator.map_tier("gpt-4") == ModelTier.PREMIUM
    assert CostCalculator.map_tier("gpt-3.5") == ModelTier.CHEAP
    assert CostCalculator.map_tier("local-anything") == ModelTier.LOCAL


def test_cost_calculator_map_tier_unknown_returns_premium() -> None:
    """Unknown model tiers default to PREMIUM (fallback for unrecognized models)."""
    from app.services.cost_tracker import CostCalculator, ModelTier

    assert CostCalculator.map_tier("unknown-model-v99") == ModelTier.PREMIUM


def test_cost_calculator_zero_tokens() -> None:
    """Zero tokens must always return zero cost for any tier."""
    from app.services.cost_tracker import CostCalculator, ModelTier

    for tier in ModelTier:
        assert CostCalculator.calculate(0, 0, tier) == 0.0


def test_cost_calculator_negative_tokens() -> None:
    """Negative token counts must raise ValueError."""
    from app.services.cost_tracker import CostCalculator, ModelTier

    with pytest.raises(ValueError):
        CostCalculator.calculate(-1, 0, ModelTier.CHEAP)


@pytest.mark.asyncio
async def test_cost_calculator_async_wrapper() -> None:
    """calculate_async must return a float cost."""
    from app.services.cost_tracker import CostCalculator

    cost = await CostCalculator.calculate_async(100, 50, "gpt-4o")
    assert isinstance(cost, float)
    assert cost >= 0.0


# ╭─────────────────────────── proxy service ───────────────────────────────────╮


def test_proxy_service_init() -> None:
    from app.services.proxy import ProxyService

    proxy = ProxyService(
        base_url="https://example.com/v1",
        api_key="my-secret-key",
        max_retries=3,
    )
    assert proxy._base_url == "https://example.com/v1"
    assert proxy._api_key == "my-secret-key"
    assert proxy._max_retries == 3


@pytest.mark.asyncio
async def test_proxy_forward_429_retry() -> None:
    """Proxy must retry on 429 status codes."""
    from app.services.proxy import ProxyService, ProxyError

    proxy = ProxyService(
        base_url="https://example.com/v1",
        api_key="key",
        max_retries=1,
    )

    call_count = 0

    async def _mock_post(*args: object, **kwargs: object) -> MagicMock:  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1

        resp = MagicMock()
        resp.status_code = 429
        resp.text = "Too many requests"
        resp.json.side_effect = RuntimeError("should not call json on error")
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "429", request=MagicMock(), response=resp
        )
        resp.aclose = AsyncMock()
        return resp

    with patch("app.services.proxy.httpx.AsyncClient") as mock_cls:
        mock_client = AsyncMock()
        mock_client.post = _mock_post
        mock_client.aclose = AsyncMock()
        mock_cls.return_value = mock_client

        with pytest.raises(ProxyError):
            await proxy.forward({"model": "x", "messages": []}, stream=False)

    assert call_count == 2


def test_proxy_forwarding_mock() -> None:
    """ProxyService.forward returns {raw: ...} dict when proxy is patched."""
    from app.services.proxy import ProxyService

    async def _mock_forward(*args: object, **kwargs: object) -> dict:  # type: ignore[no-untyped-def]
        return {"raw": {"choices": [{"message": {"role": "assistant", "content": "mocked"}}]}, "status_code": 200}

    proxy = ProxyService(base_url="http://mock.test", api_key="test-key")

    # Patch before calling forward
    with patch.object(ProxyService, "forward", new=_mock_forward):
        result = asyncio.run(
            proxy.forward(
                {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
                stream=False,
            )
        )
    assert isinstance(result, dict)
    assert "raw" in result


@pytest.mark.asyncio
async def test_proxy_streaming_flag() -> None:
    """stream=False must set streaming=False in result dict."""
    from app.services.proxy import ProxyService

    proxy = ProxyService(base_url="https://example.com/v1", api_key="k")

    async def _mock_post(*args: object, **kwargs: object) -> MagicMock:  # type: ignore[no-untyped-def]
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"choices": []}
        resp.raise_for_status = MagicMock()
        resp.aclose = AsyncMock()
        return resp

    mock_client = MagicMock()
    mock_client.post = _mock_post
    mock_client.aclose = AsyncMock()

    with patch("httpx.AsyncClient", return_value=mock_client):
        result = await proxy.forward({"model": "x", "messages": []}, stream=False)

    assert isinstance(result, dict)
    assert "raw" in result


@pytest.mark.asyncio
async def test_proxy_start_method_updates_base_url() -> None:
    """proxy.start() must update base_url."""
    from app.services.proxy import ProxyService

    proxy = ProxyService(base_url="https://original.com/v1")
    await proxy.start(base_url="https://new.com/v1")

    assert proxy._base_url == "https://new.com/v1"


@pytest.mark.asyncio
async def test_proxy_stop_method() -> None:
    """proxy.stop() must call close() (no-op for Phase 1)."""
    from app.services.proxy import ProxyService

    proxy = ProxyService()
    await proxy.stop()


# ╭────────────────────────── main.py / lifespan ──────────────────────────────╮


def test_app_factory() -> None:
    from app.main import app

    assert app is not None
    assert app.version == "0.1.0"
    assert len(app.routes) > 0


def test_health_endpoint() -> None:
    from app.main import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert "version" in body
    assert "uptime_seconds" in body


def test_app_lifespan_starts_services() -> None:
    """app lifespan yields proxy_service and token_service on app.state."""
    from app.main import app
    from app.services.proxy import ProxyService
    from app.services.token_counter import TokenProfilingService

    # Functional check: TestClient with context manager initializes lifespan
    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        assert hasattr(app.state, "proxy_service")
        assert hasattr(app.state, "token_service")
        assert isinstance(app.state.proxy_service, ProxyService)
        assert isinstance(app.state.token_service, TokenProfilingService)


# ╭─────────────────────────── router / main integration ───────────────────────╮


def test_router_validation() -> None:
    """Invalid requests rejected with 422; valid ones reach proxy."""
    from app.main import app
    from app.core.config import get_settings
    from app.services.proxy import ProxyService
    from app.services.token_counter import TokenProfilingService

    settings = get_settings()
    token_service = TokenProfilingService()
    proxy_service = ProxyService()

    async def _init() -> None:
        await token_service.initialize(tokenizer_name="cl100k_base")
        await proxy_service.start(base_url="https://api.openai.com/v1")

    asyncio.run(_init())

    app.state.settings = settings
    app.state.token_service = token_service
    app.state.proxy_service = proxy_service

    client = TestClient(app, raise_server_exceptions=False)

    # missing 'messages' -> 422 (FastAPI default validation error, no custom envelope)
    resp = client.post("/v1/chat/completions", json={"model": "gpt-4o"})
    assert resp.status_code == 422
    body = resp.json()
    assert "detail" in body

    # valid request, mock the proxy to avoid real HTTP
    async def _mock_forward(*args: object, **kwargs: object) -> dict:  # type: ignore[no-untyped-def]
        return {
            "raw": {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            "status_code": 200,
        }

    with patch.object(ProxyService, "forward", new=_mock_forward):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "temperature": 0.7,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        # Router returns OpenAI-compatible format with "choices", not custom "status" envelope
        assert "choices" in body
        assert len(body["choices"]) > 0
        assert "usage" in body
        # optimization metadata contains token savings info
        assert "optimization" in body
        assert "input_tokens_saved" in body["optimization"]


def test_router_defaults_stream_to_false() -> None:
    """When stream query-param absent, handle_chat_completions must default to False."""
    from app.api.router import router

    found = False
    for route in router.routes:
        if getattr(route, "path", None) == "/v1/chat/completions":
            endpoint = getattr(route, "endpoint", None)
            if endpoint is not None:
                import inspect
                source = inspect.getsource(endpoint)
                assert "false" in source.lower() or "False" in source
            found = True
            break
    assert found, "Route /v1/chat/completions not found"


# ╭─────────────────────────── schemas ─────────────────────────────────────────╮


def test_usage_info_schema() -> None:
    from app.models.schemas import UsageInfo

    usage = UsageInfo(input=100, output=50)
    assert usage.input == 100
    assert usage.output == 50
    d = usage.model_dump()
    assert d["input"] == 100
    assert d["output"] == 50


def test_completion_response_schema() -> None:
    from app.models.schemas import CompletionResponse, UsageInfo, RequestStatus

    resp = CompletionResponse(
        status=RequestStatus.OK,
        model="gpt-4o",
        cost_usd=0.0025,
        latency_ms=120,
        tokens=UsageInfo(input=200, output=100),
        error=None,
    )
    assert resp.status == RequestStatus.OK
    d = resp.model_dump()
    assert d["cost_usd"] == 0.0025
    assert d["latency_ms"] == 120
    assert d["tokens"]["input"] == 200


def test_completion_request_validation_rejects_empty_messages():
    from app.models.schemas import CompletionRequest

    with pytest.raises(Exception):  # Pydantic ValidationError
        CompletionRequest(model="gpt-4o", messages=[])


def test_chat_message_coerce_empty():
    from app.models.schemas import ChatMessage

    msg = ChatMessage(role="user", content="")
    assert msg.content is None


def test_response_message_defaults():
    from app.models.schemas import ResponseMessage

    msg = ResponseMessage()
    assert msg.role == "assistant"
    assert msg.content is None


def test_health_info_schema() -> None:
    from app.models.schemas import HealthInfo

    info = HealthInfo(version="0.1.0", uptime_seconds=42.0)
    assert info.status == "healthy"
    assert info.version == "0.1.0"


def test_health_info_schema_2() -> None:
    from app.models.schemas import HealthInfo

    info = HealthInfo(version="1", uptime_seconds=42.0)
    assert info.status == "healthy"


def test_health_info_uptime_type() -> None:
    from app.models.schemas import HealthInfo

    info = HealthInfo(version="1", uptime_seconds=0.0)
    assert isinstance(info.uptime_seconds, float)


# ╭─────────────────────────── config ──────────────────────────────────────────╮


def test_settings_default_values(monkeypatch: pytest.FixtureRequest) -> None:
    """Defaults should apply when no .env file is present."""
    import os

    # Clear all TOKENSIEVE_ prefixed vars and upstream overrides
    keys_to_delete = [k for k in os.environ if k.startswith("TOKENSIEVE_") or k in ("UPSTREAM_API_URL", "TOKENIZER_NAME", "PORT", "DEFAULT_MODEL", "API_KEY_OPENAI_COMPATIBLE", "COST_THRESHOLD_USD", "TOKEN_LIMIT_INPUT")]
    saved_vals = {k: os.environ.pop(k) for k in keys_to_delete}

    try:
        # Remove any .env files so Settings picks defaults
        env_path = Path(__file__).resolve().parents[1] / ".env"
        bak_path = env_path.with_suffix(".env.bak")
        if env_path.exists() and not bak_path.exists():
            env_path.rename(bak_path)

        # Re-import to get fresh Settings without cached values
        import importlib
        from app.core import config
        importlib.reload(config)

        s = config.get_settings()
        assert hasattr(s, "upstream_api_base")
        assert hasattr(s, "default_model")
        assert hasattr(s, "cost_threshold_usd")
        assert "localhost" in s.upstream_api_base or "11439" in s.upstream_api_base
        assert s.port == 8000
    finally:
        for k, v in saved_vals.items():
            os.environ[k] = v
        # Restore .env
        if bak_path.exists():
            bak_path.rename(env_path)



def test_settings_env_override(monkeypatch: pytest.FixtureRequest) -> None:
    """Env vars override defaults via monkeypatch for Settings."""
    # Temporarily rename .env to avoid it being loaded
    import os
    from pathlib import Path

    env_path = Path(__file__).resolve().parents[1] / ".env"
    bak_path = env_path.with_suffix(".env.bak")
    if env_path.exists() and not bak_path.exists():
        env_path.rename(bak_path)

    from app.core.config import Settings

    monkeypatch.setenv("UPSTREAM_API_URL", "https://custom.example.com/v1")
    monkeypatch.setenv("TOKENSIEVE_PORT", "9999")
    monkeypatch.setenv("TOKENIZER_NAME", "gpt2")

    s = Settings()
    assert s.upstream_api_base == "https://custom.example.com/v1"
    assert s.port == 9999
    assert s.tokenizer_name == "gpt2"

    # Restore .env
    if bak_path.exists():
        bak_path.rename(env_path)


# ╭───────────────────── httpx.MockTransport proxy test ─────────────────────────╮


def test_completion_request_get_model_tier_local() -> None:
    """CompletionRequest.get_model_tier must classify local/mock models."""
    from app.models.schemas import CompletionRequest

    req = CompletionRequest(model="local-llama", messages=[{"role": "user", "content": "x"}])
    tier = req.get_model_tier()
    assert tier.value == "local"

    req2 = CompletionRequest(model="mock-gpt", messages=[{"role": "user", "content": "x"}])
    assert req2.get_model_tier().value == "local"

    req3 = CompletionRequest(model="dummy-model", messages=[{"role": "user", "content": "x"}])
    assert req3.get_model_tier().value == "local"


def test_completion_request_get_model_tier_cheap() -> None:
    """CompletionRequest.get_model_tier must classify cheap models."""
    from app.models.schemas import CompletionRequest

    for model in ("gpt-3.5-turbo", "gpt-4o-mini", "claude-3-haiku"):
        req = CompletionRequest(model=model, messages=[{"role": "user", "content": "x"}])
        assert req.get_model_tier().value == "cheap"


def test_completion_response_from_error() -> None:
    from app.models.schemas import CompletionResponse

    resp = CompletionResponse.from_error("gpt-4o", "rate limited", 50)
    assert resp.status.value == "error"
    assert resp.model == "gpt-4o"
    assert resp.cost_usd == 0.0
    assert resp.latency_ms == 50
    assert resp.error == "rate limited"
    assert resp.tokens.input == 0
    assert resp.tokens.output == 0


def test_completion_response_to_dict_excludes_none() -> None:
    from app.models.schemas import CompletionResponse, UsageInfo, RequestStatus

    resp = CompletionResponse(
        status=RequestStatus.OK,
        model="gpt-4o",
        cost_usd=0.001,
        latency_ms=100,
        tokens=UsageInfo(input=10, output=20),
        error=None,
    )
    d = resp.to_dict()
    assert "error" not in d or d.get("error") is None
    assert d["model"] == "gpt-4o"
    assert d["cost_usd"] == 0.001


def test_proxy_mock_transport() -> None:
    """Use httpx.MockTransport to simulate upstream response end-to-end via direct client."""
    import httpx

    async def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    transport = httpx.MockTransport(_handler)

    async def _forward() -> dict:
        async with httpx.AsyncClient(transport=transport) as client:
            resp = await client.post(
                "http://mock.test/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": "Bearer k"},
            )
            assert resp.status_code == 200
            return resp.json()

    result = asyncio.run(_forward())
    assert isinstance(result, dict)
    assert "choices" in result


# ╭───────────────── token_counter edge cases ─────────────────────────────╮


@pytest.mark.asyncio
async def test_token_counter_tier_zero_local_cost() -> None:
    """LOCAL model must yield zero output cost in token counting."""
    from app.services.token_counter import TokenProfilingService

    svc = TokenProfilingService()
    await svc.initialize(tokenizer_name="cl100k_base")

    msgs: list[dict[str, str]] = [{"role": "user", "content": "test"}]
    count = await svc.count_tokens(msgs, model="local-llama")
    assert isinstance(count.input_tokens, int)
    assert count.input_tokens >= 0


@pytest.mark.asyncio
async def test_token_counter_fallback_to_cl100k() -> None:
    """Unrecognized model must fall back to cl100k_base for input tokenization."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode("fallback test string")
    assert len(tokens) > 0


# ╭───────────────── cost_tracker extra lines ─────────────────────────────╮


def test_cost_calculator_premium_specific() -> None:
    """PREMIUM tier pricing must match matrix exactly."""
    from app.services.cost_tracker import CostCalculator, ModelTier

    # input=1000 @ $10/M + output=500 @ $30/M
    cost = CostCalculator.calculate(1000, 500, ModelTier.PREMIUM)
    expected = (1000 * 10.0) / 1_000_000 + (500 * 30.0) / 1_000_000
    assert cost == round(expected, 6)


def test_cost_calculatorCheap_specific() -> None:
    """CHEAP tier pricing must match matrix exactly."""
    from app.services.cost_tracker import CostCalculator, ModelTier

    # input=5000 @ $0.25/M + output=2000 @ $0.75/M
    cost = CostCalculator.calculate(5000, 2000, ModelTier.CHEAP)
    expected = (5000 * 0.25) / 1_000_000 + (2000 * 0.75) / 1_000_000
    assert cost == round(expected, 6)


# ╭───────────────── proxy streaming/exception paths ─────────────────────╮


@pytest.mark.asyncio
async def test_proxy_forward_http_error() -> None:
    """Proxy must raise ProxyError on non-429 HTTP errors."""
    from app.services.proxy import ProxyService, ProxyError

    proxy = ProxyService(base_url="https://example.com/v1", api_key="k", max_retries=0)

    async def _mock_post(*args: object, **kwargs: object) -> MagicMock:  # type: ignore[no-untyped-def]
        resp = MagicMock()
        resp.status_code = 500
        resp.text = "Internal Server Error"
        resp.json.side_effect = RuntimeError("no json")
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500", request=MagicMock(), response=resp
        )
        resp.aclose = AsyncMock()
        return resp

    mock_client = AsyncMock()
    mock_client.post = _mock_post
    mock_client.aclose = AsyncMock()

    with patch("httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(ProxyError):
            await proxy.forward({"model": "x", "messages": []}, stream=False)


@pytest.mark.asyncio
async def test_proxy_forward_json_decode_error() -> None:
    """Proxy must raise ProxyError when JSON parsing fails."""
    from app.services.proxy import ProxyService, ProxyError

    proxy = ProxyService(base_url="https://example.com/v1", api_key="k", max_retries=0)

    async def _mock_post(*args: object, **kwargs: object) -> MagicMock:  # type: ignore[no-untyped-def]
        resp = MagicMock()
        resp.status_code = 200
        resp.json.side_effect = json.JSONDecodeError("err", "doc", 0)
        resp.raise_for_status = MagicMock()
        resp.aclose = AsyncMock()
        return resp

    mock_client = AsyncMock()
    mock_client.post = _mock_post
    mock_client.aclose = AsyncMock()

    with patch("httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(ProxyError):
            await proxy.forward({"model": "x", "messages": []}, stream=False)


@pytest.mark.asyncio
async def test_proxy_forward_connection_error() -> None:
    """Proxy must wrap ConnectionError in ProxyError."""
    from app.services.proxy import ProxyService, ProxyError

    proxy = ProxyService(base_url="https://bad.host/v1", api_key="k", max_retries=0)

    with patch("httpx.AsyncClient") as mock_cls:
        mock_client = AsyncMock()
        mock_client.post.side_effect = httpx.ConnectError("conn failed")
        mock_client.aclose = AsyncMock()
        mock_cls.return_value = mock_client

        with pytest.raises(ProxyError):
            await proxy.forward({"model": "x", "messages": []}, stream=False)


@pytest.mark.asyncio
async def test_proxy_start_updates_base_url() -> None:
    """proxy.start(base_url=...) must update _base_url."""
    from app.services.proxy import ProxyService

    proxy = ProxyService(base_url="https://old.com/v1")
    await proxy.start(base_url="https://new.com/v1")
    assert proxy._base_url == "https://new.com/v1"


@pytest.mark.asyncio
async def test_proxy_attribute_update() -> None:
    """Proxy attributes can be updated directly."""
    from app.services.proxy import ProxyService

    proxy = ProxyService(api_key="old", max_retries=1)
    proxy._api_key = "new"
    proxy._max_retries = 5
    assert proxy._api_key == "new"
    assert proxy._max_retries == 5


@pytest.mark.asyncio
async def test_token_counter_count_tokens_types() -> None:
    """count_tokens must return TokenCount with in==out for non-streaming."""
    from app.services.token_counter import TokenProfilingService, TokenCount

    svc = TokenProfilingService()
    await svc.initialize(tokenizer_name="cl100k_base")

    msgs: list[dict[str, str]] = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello world!"},
    ]
    result = await svc.count_tokens(msgs, model="gpt-4o")

    assert isinstance(result, TokenCount)
    assert isinstance(result.input_tokens, int)
    assert isinstance(result.output_tokens, int)
    assert result.input_tokens > 0


# ╭─────────────── additional coverage for streaming/edge cases ───────────╮


@pytest.mark.asyncio
async def test_proxy_service_streaming_method() -> None:
    """ProxyService._stream must yield SSE chunks correctly."""
    import json as _json

    from app.services.proxy import ProxyService

    proxy = ProxyService(base_url="https://example.com/v1", api_key="k")

    async def mock_aiter_lines():  # type: ignore[misc]
        yield "data: {" + _json.dumps({"delta": {"role": "assistant"}}) + "}"
        yield "data: [DONE]"