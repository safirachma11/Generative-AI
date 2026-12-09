"""Exercise 3: Prometheus metrics tracking http_requests_total, http_request_duration_seconds, and llm_tokens_total."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
    from prometheus_fastapi_instrumentator import Instrumentator

    HAS_PROMETHEUS = True
except ImportError:
    HAS_PROMETHEUS = False

if HAS_PROMETHEUS:
    LLM_TOKENS_TOTAL = Counter(
        "llm_tokens_total",
        "Total LLM tokens consumed across endpoints",
        labelnames=["model", "token_type"],
    )
else:
    _FALLBACK_METRICS = {
        "http_requests_total": 0,
        "http_request_duration_seconds_sum": 0.0,
        "http_request_duration_seconds_count": 0,
        "llm_tokens_total": 0,
    }


class SimpleChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: str = Field(
        default=os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
        .removeprefix("openrouter/")
        .strip()
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.openrouter = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", "missing-key"),
    )
    yield
    await app.state.openrouter.close()


app = FastAPI(title="Prometheus Metrics API", lifespan=lifespan)

if HAS_PROMETHEUS:
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
else:

    @app.middleware("http")
    async def track_http_metrics(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        if request.url.path != "/metrics":
            _FALLBACK_METRICS["http_requests_total"] += 1
            _FALLBACK_METRICS["http_request_duration_seconds_count"] += 1
            _FALLBACK_METRICS["http_request_duration_seconds_sum"] += elapsed
        return response

    @app.get("/metrics")
    async def metrics_fallback() -> PlainTextResponse:
        lines = [
            "# HELP http_requests_total Total HTTP requests",
            "# TYPE http_requests_total counter",
            f"http_requests_total {_FALLBACK_METRICS['http_requests_total']}",
            "# HELP http_request_duration_seconds HTTP request duration in seconds",
            "# TYPE http_request_duration_seconds summary",
            f"http_request_duration_seconds_sum {_FALLBACK_METRICS['http_request_duration_seconds_sum']:.6f}",
            f"http_request_duration_seconds_count {_FALLBACK_METRICS['http_request_duration_seconds_count']}",
            "# HELP llm_tokens_total Total LLM tokens consumed",
            "# TYPE llm_tokens_total counter",
            f"llm_tokens_total {_FALLBACK_METRICS['llm_tokens_total']}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n")


@app.post("/v1/chat")
async def chat(body: SimpleChatRequest, req: Request) -> dict:
    resp = await req.app.state.openrouter.chat.completions.create(
        model=body.model,
        max_tokens=512,
        messages=[{"role": "user", "content": body.prompt}],
    )
    in_tok = resp.usage.prompt_tokens if resp.usage else 0
    out_tok = resp.usage.completion_tokens if resp.usage else 0
    if HAS_PROMETHEUS:
        LLM_TOKENS_TOTAL.labels(model=body.model, token_type="input").inc(in_tok)
        LLM_TOKENS_TOTAL.labels(model=body.model, token_type="output").inc(out_tok)
    else:
        _FALLBACK_METRICS["llm_tokens_total"] += in_tok + out_tok
    return {
        "response": resp.choices[0].message.content or "",
        "input_tokens": in_tok,
        "output_tokens": out_tok,
    }


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        res = client.get("/metrics")
        print("Status:", res.status_code)
        print(res.text[:300])
