# 19.8 Health and Metrics Endpoints
# Diterapkan di proyek modular pada: src/routers/health.py
from contextlib import asynccontextmanager
import os
import time
from typing import Any

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, Request
from pydantic import BaseModel

load_dotenv()
router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str
    checks: dict[str, str]


class MetricsResponse(BaseModel):
    uptime_seconds: float
    requests_total: int
    requests_errored: int
    tokens_total: int


def _get_start_time(req: Request) -> float:
    return float(getattr(req.app.state, "start_time", time.monotonic()))


def _get_int_metric(req: Request, attr_name: str, default: int = 0) -> int:
    value = getattr(req.app.state, attr_name, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    uptime = round(max(0.0, time.monotonic() - _get_start_time(req)), 2)

    checks: dict[str, str] = {}
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if api_key:
        checks["openrouter"] = "ok"
    else:
        checks["openrouter"] = "degraded: OPENROUTER_API_KEY not set"

    if hasattr(req.app.state, "chroma_client"):
        checks["vector_store"] = (
            "ok" if req.app.state.chroma_client is not None else "degraded: uninitialized"
        )

    all_ok = all(v == "ok" for v in checks.values())
    return HealthResponse(
        status="ok" if all_ok else "degraded",
        uptime_s=uptime,
        version=os.environ.get("APP_VERSION", "1.0.0").strip() or "1.0.0",
        checks=checks,
    )


@router.get("/metrics", response_model=MetricsResponse)
async def metrics(req: Request) -> MetricsResponse:
    """
    Basic metrics endpoint.
    For production use prometheus-fastapi-instrumentator.
    """
    uptime = round(max(0.0, time.monotonic() - _get_start_time(req)), 2)
    return MetricsResponse(
        uptime_seconds=uptime,
        requests_total=_get_int_metric(req, "requests_total", 0),
        requests_errored=_get_int_metric(req, "requests_errored", 0),
        tokens_total=_get_int_metric(req, "tokens_total", 0),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.start_time = time.monotonic()
    app.state.requests_total = _get_int_metric_env("INITIAL_REQUESTS_TOTAL", 0)
    app.state.requests_errored = _get_int_metric_env("INITIAL_REQUESTS_ERRORED", 0)
    app.state.tokens_total = _get_int_metric_env("INITIAL_TOKENS_TOTAL", 0)
    yield


def _get_int_metric_env(env_name: str, default: int = 0) -> int:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    # Contoh nilai awal metrik khusus saat menjalankan script ini secara mandiri
    os.environ.setdefault("INITIAL_REQUESTS_TOTAL", "10")
    os.environ.setdefault("INITIAL_REQUESTS_ERRORED", "0")
    os.environ.setdefault("INITIAL_TOKENS_TOTAL", "2450")

    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    with TestClient(app) as client:
        print("/health ->", client.get("/health").json())
        print("/metrics ->", client.get("/metrics").json())