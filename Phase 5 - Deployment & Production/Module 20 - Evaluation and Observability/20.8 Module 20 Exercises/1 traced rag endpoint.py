"""Exercise 1: FastAPI RAG endpoint integrated with Tracer spans logged as JSON."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        skip = {
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "name",
            "message",
            "taskName",
        }
        for k, v in record.__dict__.items():
            if k not in skip:
                payload[k] = v
        return json.dumps(payload)


def get_json_logger() -> logging.Logger:
    logger = logging.getLogger("traced_rag")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


log = get_json_logger()


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "span_name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
        }


class Tracer:
    def __init__(self) -> None:
        self._spans: list[Span] = []

    @contextmanager
    def span(
        self,
        name: str,
        trace_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        **attrs,
    ):
        tid = trace_id or str(uuid.uuid4())[:8]
        sp = Span(name=name, trace_id=tid, parent_id=parent_id, attributes=dict(attrs))
        try:
            yield sp
        except Exception as exc:
            sp.status = "error"
            sp.set("error.message", str(exc))
            raise
        finally:
            sp.end_time = time.perf_counter()
            self._spans.append(sp)
            log.info("Span completed", extra=sp.to_dict())

    def get_trace(self, trace_id: str) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self._spans if s.trace_id == trace_id]


tracer = Tracer()


class TracedRAGRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=20)
    top_n: int = Field(default=3, ge=1, le=10)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.openrouter = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", "missing-key"),
    )
    chroma = chromadb.Client()
    app.state.collection = chroma.get_or_create_collection(
        "traced_rag_docs", metadata={"hnsw:space": "cosine"}
    )
    yield
    await app.state.openrouter.close()


app = FastAPI(title="Traced RAG API", lifespan=lifespan)


def _keyword_rerank(query: str, docs: list[str], top_n: int) -> list[str]:
    q_terms = set(query.lower().split())
    scored = sorted(
        docs,
        key=lambda d: len(q_terms & set(d.lower().split())),
        reverse=True,
    )
    return scored[:top_n]


@app.post("/v1/rag/traced")
async def traced_rag_endpoint(body: TracedRAGRequest, req: Request) -> dict:
    tid = str(uuid.uuid4())[:8]
    client = req.app.state.openrouter
    collection = req.app.state.collection
    embed_model = os.environ.get(
        "OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free"
    ).strip()
    chat_model = (
        os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
        .removeprefix("openrouter/")
        .strip()
    )

    with tracer.span("rag_request", trace_id=tid, query=body.query[:80]) as root:
        with tracer.span("embedding", trace_id=tid, parent_id=root.span_id) as emb_sp:
            emb_resp = await client.embeddings.create(
                model=embed_model, input=[body.query]
            )
            q_vec = emb_resp.data[0].embedding
            emb_sp.set("dimensions", len(q_vec))

        with tracer.span("retrieval", trace_id=tid, parent_id=root.span_id) as ret_sp:
            if collection.count() == 0:
                docs = []
            else:
                res = collection.query(
                    query_embeddings=[q_vec],
                    n_results=min(body.k, collection.count()),
                    include=["documents"],
                )
                docs = res["documents"][0]
            ret_sp.set("candidates", len(docs))

        with tracer.span("reranking", trace_id=tid, parent_id=root.span_id) as rer_sp:
            reranked = _keyword_rerank(body.query, docs, body.top_n)
            rer_sp.set("selected", len(reranked))

        with tracer.span("generation", trace_id=tid, parent_id=root.span_id) as gen_sp:
            context = "\n\n".join(reranked) if reranked else "No context available."
            resp = await client.chat.completions.create(
                model=chat_model,
                max_tokens=512,
                messages=[
                    {"role": "system", "content": f"Answer from context:\n{context}"},
                    {"role": "user", "content": body.query},
                ],
            )
            answer = resp.choices[0].message.content or ""
            gen_sp.set("answer_chars", len(answer))

    return {
        "trace_id": tid,
        "answer": answer,
        "spans": tracer.get_trace(tid),
    }


if __name__ == "__main__":
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        app.state.openrouter.embeddings.create = AsyncMock(
            return_value=SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])])
        )
        app.state.openrouter.chat.completions.create = AsyncMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="RAG traced OK."))]
            )
        )
        app.state.collection.add(
            ids=["d1"],
            documents=["RAG retrieves documents before generating an answer."],
            embeddings=[[0.1, 0.2, 0.3]],
        )
        res = client.post("/v1/rag/traced", json={"query": "What is RAG?"})
        print("Status:", res.status_code)
        print("Span names:", [s["span_name"] for s in res.json()["spans"]])
