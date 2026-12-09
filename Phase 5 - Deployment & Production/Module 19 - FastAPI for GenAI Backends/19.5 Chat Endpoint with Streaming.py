# 19.5 Chat Endpoint with Streaming
# Diterapkan di proyek modular pada: src/middleware/auth.py & src/routers/chat.py
# Menjalankan standalone: uvicorn "19.5 Chat Endpoint with Streaming:app" --reload --port 8000
from contextlib import asynccontextmanager
import json
import os
import time
from typing import AsyncGenerator, Literal, Optional

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()
router = APIRouter()


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    model: str = (
        os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
        .removeprefix("openrouter/")
        .strip()
    )
    temperature: float = 0.7
    max_tokens: int = 1024
    system_prompt: Optional[str] = None
    stream: bool = False


class ChatResponse(BaseModel):
    response: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


# ── Auth dependency ───────────────────────────────────────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    valid_keys = {k.strip() for k in os.environ.get("API_KEYS", "dev-key-123").split(",") if k.strip()}
    if api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key


# ── Non-streaming endpoint ────────────────────────────────────────────────────
@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    req: Request,
    api_key: str = Depends(verify_api_key),
) -> ChatResponse:
    start = time.perf_counter()
    client: Optional[AsyncOpenAI] = getattr(req.app.state, "openrouter", None)
    if client is None:
        raise HTTPException(status_code=500, detail="OpenRouter client is not initialized")

    api_messages = []
    if request.system_prompt:
        api_messages.append({"role": "system", "content": request.system_prompt})
    api_messages.extend({"role": m.role, "content": m.content} for m in request.messages)

    try:
        response = await client.chat.completions.create(
            model=request.model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            messages=api_messages,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream LLM error ({type(exc).__name__}): {exc}",
        ) from exc

    return ChatResponse(
        response=response.choices[0].message.content or "",
        model=request.model,
        input_tokens=response.usage.prompt_tokens if response.usage else 0,
        output_tokens=response.usage.completion_tokens if response.usage else 0,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


# ── Streaming endpoint (Server-Sent Events) ───────────────────────────────────
async def stream_chat_response(
    client: AsyncOpenAI,
    messages: list[dict],
    model: str,
    max_tokens: int,
    system_prompt: Optional[str],
) -> AsyncGenerator[str, None]:
    api_messages = []
    if system_prompt:
        api_messages.append({"role": "system", "content": system_prompt})
    api_messages.extend(messages)

    in_tok, out_tok = 0, 0
    try:
        stream = await client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=api_messages,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                event = json.dumps(
                    {"type": "token", "content": chunk.choices[0].delta.content}
                )
                yield f"data: {event}\n\n"
            if hasattr(chunk, "usage") and chunk.usage:
                in_tok = chunk.usage.prompt_tokens or 0
                out_tok = chunk.usage.completion_tokens or 0

        done_event = json.dumps(
            {"type": "done", "input_tokens": in_tok, "output_tokens": out_tok}
        )
        yield f"data: {done_event}\n\n"
    except Exception as e:
        error_event = json.dumps({"type": "error", "detail": f"{type(e).__name__}: {e}"})
        yield f"data: {error_event}\n\n"


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    req: Request,
    api_key: str = Depends(verify_api_key),
) -> StreamingResponse:
    client: Optional[AsyncOpenAI] = getattr(req.app.state, "openrouter", None)
    if client is None:
        raise HTTPException(status_code=500, detail="OpenRouter client is not initialized")

    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    return StreamingResponse(
        stream_chat_response(
            client=client,
            messages=api_messages,
            model=request.model,
            max_tokens=request.max_tokens,
            system_prompt=request.system_prompt,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Transfer-Encoding": "chunked",
        },
    )


@asynccontextmanager
async def lifespan(standalone_app: FastAPI):
    standalone_app.state.openrouter = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", "missing-key"),
    )
    try:
        yield
    finally:
        await standalone_app.state.openrouter.close()


app = FastAPI(title="Chat Router Standalone", lifespan=lifespan)
app.include_router(router, prefix="/v1")


if __name__ == "__main__":
    print(
        "Chat routes registered:",
        [r.path for r in app.routes if hasattr(r, "path")],
    )