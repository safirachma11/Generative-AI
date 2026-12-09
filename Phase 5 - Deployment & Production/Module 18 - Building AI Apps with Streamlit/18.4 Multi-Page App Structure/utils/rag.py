# utils/rag.py
import chromadb
import streamlit as st

from utils.clients import get_embed_model, get_openrouter_client


@st.cache_resource
def get_collection():
    chroma_client = chromadb.Client()
    return chroma_client.get_or_create_collection(
        "multipage_rag_docs", metadata={"hnsw:space": "cosine"}
    )


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += size - overlap
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    client = get_openrouter_client()
    resp = client.embeddings.create(model=get_embed_model(), input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def index_document(text: str, filename: str, doc_id: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    collection = get_collection()
    embeddings = embed_texts(chunks)
    collection.add(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve_chunks(query: str, k: int = 4) -> list[str]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    q_emb = embed_texts([query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, collection.count()),
        include=["documents"],
    )
    return results["documents"][0]
