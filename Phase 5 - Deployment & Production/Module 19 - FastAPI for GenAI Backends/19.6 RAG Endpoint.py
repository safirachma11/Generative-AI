# 19.6 RAG Endpoint
# Diterapkan di proyek modular pada: src/routers/rag.py
from contextlib import asynccontextmanager
import os
import time
from typing import Any, Optional

import chromadb
from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.routing import APIRoute
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()
router = APIRouter()


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1)
    collection_name: str = Field(default="default", min_length=1)
    k: int = Field(default=5, ge=1, le=20)
    model: str = Field(
        default=os.environ.get(
            "OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free"
        )
        .removeprefix("openrouter/")
        .strip()
    )
    metadata_filter: Optional[dict[str, Any]] = None


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    chunks_used: int
    latency_ms: float


class DocumentItem(BaseModel):
    text: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IndexRequest(BaseModel):
    collection_name: str = Field(default="default", min_length=1)
    documents: list[DocumentItem] = Field(..., min_length=1)


def _get_openrouter_client(req: Request) -> AsyncOpenAI:
    client = getattr(req.app.state, "openrouter", None)
    if client is not None:
        return client

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="OPENROUTER_API_KEY is not configured.",
        )

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.environ.get(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ).strip(),
    )
    req.app.state.openrouter = client
    return client


def _ensure_chroma_state(req: Request) -> tuple[Any, dict[str, Any]]:
    if not hasattr(req.app.state, "chroma_client") or req.app.state.chroma_client is None:
        req.app.state.chroma_client = chromadb.Client()
    if (
        not hasattr(req.app.state, "chroma_collections")
        or req.app.state.chroma_collections is None
    ):
        req.app.state.chroma_collections = {}
    return req.app.state.chroma_client, req.app.state.chroma_collections


def _get_embed_model() -> str:
    return (
        os.environ.get(
            "OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free"
        )
        .removeprefix("openrouter/")
        .strip()
    )


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(request: RAGRequest, req: Request) -> RAGResponse:
    start = time.perf_counter()
    client = _get_openrouter_client(req)
    embed_model = _get_embed_model()

    _, collections = _ensure_chroma_state(req)
    collection = collections.get(request.collection_name)
    if collection is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' not found.",
        )

    if collection.count() == 0:
        return RAGResponse(
            answer="No documents indexed in this collection yet.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    emb_resp = await client.embeddings.create(model=embed_model, input=[request.query])
    if not emb_resp.data:
        raise HTTPException(status_code=502, detail="Failed to generate query embedding.")
    q_vector = emb_resp.data[0].embedding

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [q_vector],
        "n_results": min(request.k, collection.count()),
        "include": ["documents", "distances", "metadatas"],
    }
    if request.metadata_filter:
        query_kwargs["where"] = request.metadata_filter

    results = collection.query(**query_kwargs)
    raw_docs = results.get("documents") or [[]]
    raw_metas = results.get("metadatas") or [[]]
    raw_dists = results.get("distances") or [[]]

    chunks = raw_docs[0] if raw_docs else []
    metas = raw_metas[0] if raw_metas else [{} for _ in chunks]
    dists = raw_dists[0] if raw_dists else [0.0 for _ in chunks]

    if not chunks:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    normalized_metas = [m if isinstance(m, dict) else {} for m in metas]
    normalized_dists = [
        float(d) if d is not None else 0.0 for d in dists
    ]

    context = "\n\n---\n\n".join(
        f"\n{chunk}"
        for chunk, m in zip(chunks, normalized_metas)
    )

    chat_model = request.model.removeprefix("openrouter/").strip()
    response = await client.chat.completions.create(
        model=chat_model,
        max_tokens=1024,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using ONLY the provided context.\n"
                    "If the context is insufficient, say so clearly. Do not hallucinate."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {request.query}",
            },
        ],
    )

    sources = [
        {
            "text": chunk[:100],
            # Untuk cosine distance di rentang [0, 2], 1 - dist/2 memetakan ke [0, 1]
            "score": round(max(0.0, min(1.0, 1.0 - dist / 2.0)), 4),
            **meta,
        }
        for chunk, dist, meta in zip(chunks, normalized_dists, normalized_metas)
    ]

    answer = ""
    if response.choices and response.choices[0].message:
        answer = response.choices[0].message.content or ""

    return RAGResponse(
        answer=answer,
        sources=sources,
        chunks_used=len(chunks),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


@router.post("/rag/index")
async def index_documents(body: IndexRequest, req: Request) -> dict[str, Any]:
    """
    Index documents into a named collection.
    Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}
    """
    client = _get_openrouter_client(req)
    embed_model = _get_embed_model()
    chroma_client, collections = _ensure_chroma_state(req)

    collection_name = body.collection_name
    if collection_name not in collections:
        collections[collection_name] = chroma_client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )

    col = collections[collection_name]
    texts = [d.text for d in body.documents]
    metas = [d.metadata for d in body.documents]

    emb_resp = await client.embeddings.create(model=embed_model, input=texts)
    if not emb_resp.data:
        raise HTTPException(
            status_code=502, detail="Failed to generate document embeddings."
        )

    embeddings = [
        e.embedding for e in sorted(emb_resp.data, key=lambda x: x.index)
    ]

    col.add(
        ids=[
            f"{collection_name}_{i}_{abs(hash((i, t))) % 10**8}"
            for i, t in enumerate(texts)
        ],
        documents=texts,
        embeddings=embeddings,
        metadatas=metas,
    )
    return {
        "indexed": len(body.documents),
        "collection": collection_name,
        "total": col.count(),
    }


@asynccontextmanager
async def _lifespan(app: FastAPI):
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if api_key:
        app.state.openrouter = AsyncOpenAI(
            api_key=api_key,
            base_url=os.environ.get(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ).strip(),
        )
    app.state.chroma_client = chromadb.Client()
    app.state.chroma_collections = {}
    yield


if __name__ == "__main__":
    app = FastAPI(lifespan=_lifespan)
    app.include_router(router, prefix="/v1")
    routes = [r.path for r in app.routes if isinstance(r, APIRoute)]
    print("RAG routes registered:", routes)