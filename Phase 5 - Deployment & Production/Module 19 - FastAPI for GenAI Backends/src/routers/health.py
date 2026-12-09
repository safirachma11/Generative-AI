# src/routers/health.py (Section 19.8)
import os
import time

from fastapi import APIRouter, Request

from src.models.responses import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    start_time = getattr(req.app.state, "start_time", time.time())
    uptime = round(time.time() - start_time, 1)

    checks: dict[str, str] = {}
    client = getattr(req.app.state, "openrouter", None)
    if client is None:
        checks["openrouter"] = "error: client not initialised"
    elif os.environ.get("OPENROUTER_API_KEY"):
        checks["openrouter"] = "ok"
    else:
        checks["openrouter"] = "degraded: OPENROUTER_API_KEY not set"

    return HealthResponse(
        status="ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s=uptime,
        version=os.environ.get("APP_VERSION", "1.0.0"),
        checks=checks,
    )


@router.get("/metrics")
async def metrics(req: Request) -> dict:
    """
    Basic metrics endpoint.
    For production use prometheus-fastapi-instrumentator.
    """
    start_time = getattr(req.app.state, "start_time", time.time())
    return {
        "uptime_seconds": round(time.time() - start_time, 1),
        "requests_total": getattr(req.app.state, "requests_total", 0),
        "requests_errored": getattr(req.app.state, "requests_errored", 0),
        "tokens_total": getattr(req.app.state, "tokens_total", 0),
    }
