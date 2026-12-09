# src/routers/chat.py (Section 19.5)
import json
import os
import time
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import StreamingResponse

from src.middleware.background import log_to_db
from src.middleware.rate_limit import rate_limit_dep
from src.models.requests import ChatRequest
from src.models.responses import ChatResponse

router = APIRouter()


def _resolve_model(model: str) -> str:
    if model in {"claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-5", "gpt-4o", "gpt-4o-mini"}:
        return (
            os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
            .removeprefix("openrouter/")
            .strip()
        )
    return model


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    req: Request,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(rate_limit_dep),
) -> ChatResponse:
    start = time.perf_counter()
    client = req.app.state.openrouter
    model_name = _resolve_model(request.model)

    api_messages = []
    if request.system_prompt:
        api_messages.append({"role": "system", "content": request.system_prompt})
    api_messages.extend({"role": m.role, "content": m.content} for m in request.messages)

    response = await client.chat.completions.create(
        model=model_name,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        messages=api_messages,
    )

    reply = response.choices[0].message.content or ""
    in_tokens = response.usage.prompt_tokens if response.usage else 0
    out_tokens = response.usage.completion_tokens if response.usage else 0
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    req.app.state.requests_total = getattr(req.app.state, "requests_total", 0) + 1
    req.app.state.tokens_total = getattr(req.app.state, "tokens_total", 0) + in_tokens + out_tokens

    background_tasks.add_task(
        log_to_db,
        request.session_id or "default",
        request.messages[-1].content,
        reply,
        in_tokens + out_tokens,
        latency_ms,
    )

    return ChatResponse(
        response=reply,
        session_id=request.session_id,
        model=request.model,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        latency_ms=latency_ms,
    )


async def stream_chat_response(
    client,
    messages: list[dict],
    model: str,
    max_tokens: int,
    temperature: float,
    system_prompt: Optional[str],
) -> AsyncGenerator[str, None]:
    """
    Yield SSE-formatted events.
    Format: "data: {json}\n\n"
    """
    api_messages = []
    if system_prompt:
        api_messages.append({"role": "system", "content": system_prompt})
    api_messages.extend(messages)

    in_tokens = 0
    out_tokens = 0
    try:
        stream = await client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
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
                in_tokens = chunk.usage.prompt_tokens or 0
                out_tokens = chunk.usage.completion_tokens or 0

        done_event = json.dumps(
            {
                "type": "done",
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
            }
        )
        yield f"data: {done_event}\n\n"
    except Exception as e:
        error_event = json.dumps({"type": "error", "detail": str(e)})
        yield f"data: {error_event}\n\n"


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> StreamingResponse:
    client = req.app.state.openrouter
    model_name = _resolve_model(request.model)
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]

    return StreamingResponse(
        stream_chat_response(
            client=client,
            messages=api_messages,
            model=model_name,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            system_prompt=request.system_prompt,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Transfer-Encoding": "chunked",
        },
    )
