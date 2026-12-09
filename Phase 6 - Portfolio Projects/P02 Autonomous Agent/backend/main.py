import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator
from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

load_dotenv(_PROJECT_DIR / ".env")
load_dotenv(find_dotenv(usecwd=True))

from backend.agent import extract_final_answer, extract_tool_calls, make_agent


def get_agent_for_model(model: str):
    agents: dict[str, tuple] = app.state.agents
    if model not in agents:
        agents[model] = make_agent(model=model)
    return agents[model][0]


@asynccontextmanager
async def lifespan(app: FastAPI):
    default_model = "openai/gpt-4o-mini"
    app.state.agents = {default_model: make_agent(model=default_model)}
    app.state.agent, app.state.checkpointer = app.state.agents[default_model]
    app.state.start_time = time.time()
    yield


app = FastAPI(title="Autonomous Agent API (OpenRouter)", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    session_id: str = Field(default="default", max_length=128)
    model: str = Field(default="openai/gpt-4o-mini")


class QueryResponse(BaseModel):
    answer: str
    tool_calls: list[dict]
    iterations: int
    session_id: str
    latency_ms: float


@app.post("/agent/query", response_model=QueryResponse)
async def agent_query(req: QueryRequest):
    start = time.perf_counter()
    agent = get_agent_for_model(req.model)
    config = {"configurable": {"thread_id": req.session_id}}

    initial_state = {
        "messages": [{"role": "user", "content": req.query}],
        "iteration": 0,
        "session_id": req.session_id,
    }
    result = agent.invoke(initial_state, config=config)

    return QueryResponse(
        answer=extract_final_answer(result["messages"]),
        tool_calls=extract_tool_calls(result["messages"]),
        iterations=result["iteration"],
        session_id=req.session_id,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


async def run_agent_stream(query: str, session_id: str, model: str = "openai/gpt-4o-mini") -> AsyncGenerator[str, None]:
    agent = get_agent_for_model(model)
    config = {"configurable": {"thread_id": session_id}}

    initial_state = {
        "messages": [{"role": "user", "content": query}],
        "iteration": 0,
        "session_id": session_id,
    }

    try:
        async for event in agent.astream(initial_state, config=config, stream_mode="updates"):
            for node_name, node_output in event.items():
                if node_name == "llm":
                    messages = node_output.get("messages", [])
                    for msg in messages:
                        if msg.get("content"):
                            yield f"data: {json.dumps({'type': 'thinking', 'text': msg['content'][:200]})}\n\n"
                        for tc in msg.get("tool_calls", []):
                            raw_args = tc["function"]["arguments"] or "{}"
                            try:
                                parsed_input = json.loads(raw_args)
                            except json.JSONDecodeError:
                                parsed_input = {"raw": raw_args}
                            yield f"data: {json.dumps({'type': 'tool_call', 'tool': tc['function']['name'], 'input': parsed_input})}\n\n"

                elif node_name == "tools":
                    messages = node_output.get("messages", [])
                    for msg in messages:
                        yield f"data: {json.dumps({'type': 'tool_result', 'content': str(msg.get('content', ''))[:300]})}\n\n"

        final_state = agent.get_state(config)
        answer = extract_final_answer(final_state.values.get("messages", []))
        yield f"data: {json.dumps({'type': 'done', 'answer': answer})}\n\n"
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"


@app.post("/agent/query/stream")
async def agent_stream(req: QueryRequest) -> StreamingResponse:
    return StreamingResponse(
        run_agent_stream(req.query, req.session_id, req.model),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/agent/sessions/{session_id}/notes")
async def get_session_notes(session_id: str) -> dict:
    from backend.tools import get_notes
    return {"session_id": session_id, "notes": get_notes(session_id)}


@app.get("/health")
async def health():
    return {"status": "ok", "uptime_s": round(time.time() - app.state.start_time, 1)}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
