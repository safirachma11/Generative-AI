# src/main.py (Section 19.3)
# Run with: uvicorn src.main:app --reload --port 8000
from contextlib import asynccontextmanager
import logging
import os
import time

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI

from src.routers import chat, health, rag

load_dotenv()
log = logging.getLogger("ai_backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    api_key = os.environ.get("OPENROUTER_API_KEY", "missing-key")
    app.state.openrouter = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    app.state.start_time = time.time()
    app.state.requests_total = 0
    app.state.requests_errored = 0
    app.state.tokens_total = 0
    log.info("Application started")
    yield
    await app.state.openrouter.close()
    log.info("Application shut down cleanly")


app = FastAPI(
    title="GenAI Backend API",
    version="1.0.0",
    description="Production API for LLM-powered features",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    req_errored = getattr(request.app.state, "requests_errored", 0)
    request.app.state.requests_errored = req_errored + 1
    log.error("Unhandled exception", exc_info=exc, extra={"path": request.url.path})
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


app.include_router(chat.router, prefix="/v1", tags=["chat"])
app.include_router(rag.router, prefix="/v1", tags=["rag"])
app.include_router(health.router, tags=["ops"])
