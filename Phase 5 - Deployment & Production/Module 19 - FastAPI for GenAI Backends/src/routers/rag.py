# src/routers/rag.py (Section 19.6)
import os
import time

import chromadb
from fastapi import APIRouter, Depends, HTTPException, Request

from src.middleware.auth import verify_api_key
from src.models.requests import RAGRequest
from src.models.responses import RAGResponse

router = APIRouter()


def _get_embed_model() -> str:
    return os.environ.get(
        "OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free"
    ).strip()


def _get_chat_model(model: str) -> str:
    if model in {"claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-5", "gpt-4o", "gpt-4o-mini"}:
        return (
            os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
            .removeprefix("openrouter/")
            .strip()
        )
    return model


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(
    request: RAGRequest,
    req: Request,
    api_key: str = Depends(verify_api_key),
) -> RAGResponse:
    start = time.perf_counter()
    client = req.app.state.openrouter

    emb_resp = await client.embeddings.create(
        model=_get_embed_model(),
        input=[request.query],
    )
    q_vector = emb_resp.data[0].embedding

    collection = getattr(req.app.state, "chroma_collections", {}).get(
        request.collection_name
    )
    if collection is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' not found.",
        )

    if collection.count() == 0:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    query_kwargs: dict = {
        "query_embeddings": [q_vector],
        "n_results": min(request.k, collection.count()),
        "include": ["documents", "distances", "metadatas"],
    }
    if request.metadata_filter:
        query_kwargs["where"] = request.metadata_filter

    results = collection.query(**query_kwargs)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    if not chunks:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    context = "\n\n---\n\n".join(
        f"[Source: {m.get('source', 'unknown')}]\n{chunk}"
        for chunk, m in zip(chunks, metas)
    )

    response = await client.chat.completions.create(
        model=_get_chat_model(request.model),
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
        {"text": chunk[:100], "score": round(1 - dist / 2, 4), **meta}
        for chunk, dist, meta in zip(chunks, dists, metas)
    ]

    return RAGResponse(
        answer=response.choices[0].message.content or "",
        sources=sources,
        chunks_used=len(chunks),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


@router.post("/rag/index")
async def index_documents(
    req: Request,
    body: dict,
    api_key: str = Depends(verify_api_key),
) -> dict:
    """
    Index documents into a named collection.
    Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}
    """
    collection_name = body.get("collection_name", "default")
    documents = body.get("documents", [])
    if not documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    if not hasattr(req.app.state, "chroma_collections"):
        req.app.state.chroma_client = chromadb.Client()
        req.app.state.chroma_collections = {}

    if collection_name not in req.app.state.chroma_collections:
        req.app.state.chroma_collections[collection_name] = (
            req.app.state.chroma_client.get_or_create_collection(
                collection_name, metadata={"hnsw:space": "cosine"}
            )
        )

    col = req.app.state.chroma_collections[collection_name]
    client = req.app.state.openrouter

    texts = [d["text"] for d in documents]
    metas = [d.get("metadata", {}) for d in documents]

    emb_resp = await client.embeddings.create(model=_get_embed_model(), input=texts)
    embeddings = [e.embedding for e in sorted(emb_resp.data, key=lambda x: x.index)]

    col.add(
        ids=[f"{collection_name}_{i}_{abs(hash(t)) % 10**8}" for i, t in enumerate(texts)],
        documents=texts,
        embeddings=embeddings,
        metadatas=metas,
    )
    return {
        "indexed": len(documents),
        "collection": collection_name,
        "total": col.count(),
    }
