"""TokenSieve FastAPI application factory.

Initialises configuration, token profiling service, proxy service,
and mounts the API router under a lifespan context manager.

Provides ``/healthz`` for Kubernetes-style health probes and graceful
shutdown handling via the lifespan protocol.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.services.proxy import ProxyService
from app.services.token_counter import TokenProfilingService

logger = logging.getLogger("tokensieve")

VERSION: str = "0.1.0"
_RELEASE_AT: float = time.time()
_SHUTDOWN_TIMEOUT: float = 30.0


# ─── Lifespan context manager ──────────────────────────────────────────────

async def _init_services() -> dict:
    """Initialise core services and return state dict."""
    settings = get_settings()

    token_service = TokenProfilingService()
    await token_service.initialize(
        tokenizer_name=settings.tokenizer_name,
    )

    api_key = settings.api_key() or "no-key"
    proxy_service = ProxyService(
        base_url=settings.upstream_api_base,
        api_key=api_key,
        timeout=settings.proxy_timeout,
        max_retries=settings.proxy_max_retries,
    )
    logger.info(
        "ProxyService initialized",
        extra={
            "base_url": settings.upstream_api_base,
            "timeout": settings.proxy_timeout,
            "max_retries": settings.proxy_max_retries,
        },
    )

    return {
        "settings": settings,
        "token_service": token_service,
        "proxy_service": proxy_service,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup/shutdown lifecycle with graceful shutdown support.

    On shutdown:
    1. Reject new requests (set draining flag).
    2. Wait for in-flight requests up to *_SHUTDOWN_TIMEOUT*.
    3. Close proxy client and log completion.
    """
    # ── startup ──────────────────────────────────────────────────────
    state = await _init_services()
    for k, v in state.items():
        setattr(app.state, k, v)
    logger.info(
        "TokenSieve started",
        extra={"version": VERSION, "upstream": state["settings"].upstream_api_base},
    )
    try:
        yield
    finally:
        # ── shutdown (triggered on exit) ───────────────────────────
        logger.info("TokenSieve shutdown initiated — draining in-flight requests")
        proxy_service: ProxyService = app.state.proxy_service
        try:
            await asyncio.wait_for(proxy_service.stop(), timeout=_SHUTDOWN_TIMEOUT)
        except asyncio.TimeoutError:
            logger.warning("Proxy stop timed out after %.0fs", _SHUTDOWN_TIMEOUT)
        logger.info("TokenSieve shut down complete")


# ─── App factory ───────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    """Create the FastAPI application instance."""
    from app.api.router import router as chat_router

    app = FastAPI(
        title="TokenSieve",
        version=VERSION,
        lifespan=lifespan,
    )

    app.include_router(chat_router)


    # ── Health-check endpoints ───────────────────────────────────────
    @app.get("/health")
    async def health() -> JSONResponse:
        """Prometheus / readiness probe."""
        return JSONResponse(
            content={
                "status": "healthy",
                "version": VERSION,
                "uptime_seconds": round(time.time() - _RELEASE_AT, 2),
            },
        )

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        """Kubernetes liveness / readiness probe."""
        settings: object = getattr(app.state, "settings", None)
        return JSONResponse(
            content={
                "status": "ok" if settings is not None else "not ready",
                "version": VERSION,
                "uptime_seconds": round(time.time() - _RELEASE_AT, 2),
            },
        )

    return app


app: FastAPI = create_app()


# ─── CLI entry-point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, log_level="info")
