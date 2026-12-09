# 19.3 Core Application
# Diterapkan di proyek modular pada: src/main.py
# Menjalankan standalone: uvicorn "19.3 Core Application:app" --reload --port 8000
from contextlib import asynccontextmanager
import logging
import os
import time

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI

load_dotenv()
log = logging.getLogger("ai_backend")


# ── Lifespan: startup and shutdown ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.openrouter = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", "missing-key"),
    )
    app.state.start_time = time.time()
    log.info("Application started")
    yield
    await app.state.openrouter.close()
    log.info("Application shut down cleanly")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="GenAI Backend API (19.3 Core)",
    version="1.0.0",
    description="Production API for LLM-powered features",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    return response


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled exception", exc_info=exc, extra={"path": request.url.path})
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


@app.get("/")
async def root(req: Request) -> dict:
    return {
        "message": "19.3 Core Application active",
        "uptime_s": round(time.time() - req.app.state.start_time, 2),
    }


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        res = client.get("/")
        print("Status:", res.status_code)
        print("X-Process-Time-Ms:", res.headers.get("X-Process-Time-Ms"))
        print("Body:", res.json())
