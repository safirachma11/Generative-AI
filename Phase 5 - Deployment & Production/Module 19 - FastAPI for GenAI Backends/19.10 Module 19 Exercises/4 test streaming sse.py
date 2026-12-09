"""Exercise 4: Integration tests for /v1/chat/stream SSE using httpx.AsyncClient."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx

# Ensure Module 19 root is importable when running this script directly or via pytest
MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from src.main import app  # noqa: E402


async def _mock_stream(*args, **kwargs):
    async def _gen():
        for word in ["Hello", " ", "world!"]:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=word))],
                usage=None,
            )
        yield SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3),
        )

    return _gen()


async def run_streaming_sse_test() -> None:
    async with app.router.lifespan_context(app):
        app.state.openrouter.chat.completions.create = _mock_stream
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            events: list[dict] = []
            async with client.stream(
                "POST",
                "/v1/chat/stream",
                headers={"X-API-Key": "dev-key-123"},
                json={
                    "messages": [{"role": "user", "content": "Say hello"}],
                    "stream": True,
                },
            ) as response:
                assert response.status_code == 200
                assert response.headers["content-type"].startswith("text/event-stream")
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    assert line.startswith("data: "), f"Invalid SSE line: {line!r}"
                    events.append(json.loads(line[6:]))

            assert len(events) >= 2, "Expected token events plus a done event"
            done_event = events[-1]
            assert done_event["type"] == "done"
            total_tokens = done_event["input_tokens"] + done_event["output_tokens"]
            assert total_tokens > 0, f"Expected positive tokens, got {total_tokens}"
            print("SSE streaming test passed! Events:", events)


def test_chat_stream_sse():
    asyncio.run(run_streaming_sse_test())


if __name__ == "__main__":
    asyncio.run(run_streaming_sse_test())
