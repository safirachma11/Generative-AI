"""Exercise 2: SQLite-backed ConversationStore + GET /v1/sessions/{session_id}."""

from __future__ import annotations

import os
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()


class ConversationStore:
    """SQLite persistence for multi-turn chat and RAG session history."""

    def __init__(self, db_path: str = "data/sessions.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                endpoint TEXT NOT NULL DEFAULT 'chat',
                ts REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_ts ON session_messages (session_id, id)"
        )
        self._conn.commit()

    def add_message(
        self, session_id: str, role: str, content: str, endpoint: str = "chat"
    ) -> None:
        self._conn.execute(
            "INSERT INTO session_messages (session_id, role, content, endpoint, ts) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, endpoint, time.time()),
        )
        self._conn.commit()

    def get_history(self, session_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT role, content, endpoint, ts FROM session_messages "
            "WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [
            {"role": r[0], "content": r[1], "endpoint": r[2], "timestamp": r[3]}
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()


class SessionChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1)
    model: Optional[str] = None


class SessionMessageOut(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    endpoint: str
    timestamp: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = ConversationStore()
    app.state.openrouter = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", "missing-key"),
    )
    yield
    await app.state.openrouter.close()
    app.state.store.close()


app = FastAPI(title="Conversation Store API", lifespan=lifespan)


@app.post("/v1/chat")
async def chat_with_session(body: SessionChatRequest, req: Request) -> dict:
    store: ConversationStore = req.app.state.store
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in store.get_history(body.session_id)
    ]
    api_messages = history + [{"role": "user", "content": body.message}]
    model = body.model or (
        os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
        .removeprefix("openrouter/")
        .strip()
    )
    resp = await req.app.state.openrouter.chat.completions.create(
        model=model,
        max_tokens=1024,
        messages=api_messages,
    )
    reply = resp.choices[0].message.content or ""
    store.add_message(body.session_id, "user", body.message, endpoint="chat")
    store.add_message(body.session_id, "assistant", reply, endpoint="chat")
    return {"session_id": body.session_id, "response": reply}


@app.get("/v1/sessions/{session_id}")
async def get_session(session_id: str, req: Request) -> dict:
    messages = req.app.state.store.get_history(session_id)
    if not messages:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {
        "session_id": session_id,
        "message_count": len(messages),
        "messages": messages,
    }


if __name__ == "__main__":
    store = ConversationStore(":memory:")
    store.add_message("s1", "user", "What is FastAPI?")
    store.add_message("s1", "assistant", "FastAPI is a modern Python web framework.")
    print(store.get_history("s1"))
    store.close()
