"""Exercise 4: RAG chat app with live sidebar usage analytics via st.metric."""

# Run with: streamlit run "4 rag analytics app.py"
from __future__ import annotations

import os
import re
import time
from collections.abc import Generator

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="RAG Chat + Analytics", page_icon="📈", layout="wide")
st.title("📈 RAG Chat with Usage Analytics")


@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


@st.cache_resource
def get_vector_store():
    chroma_client = chromadb.Client()
    return chroma_client.get_or_create_collection(
        "rag_analytics_docs", metadata={"hnsw:space": "cosine"}
    )


client = get_client()
collection = get_vector_store()

CHAT_MODEL = (
    os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
    .removeprefix("openrouter/")
    .strip()
)
EMBED_MODEL = os.environ.get(
    "OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free"
).strip()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:
    st.session_state.doc_counter = 0
if "local_docs" not in st.session_state:
    st.session_state.local_docs = []
if "analytics" not in st.session_state:
    st.session_state.analytics = {
        "total_queries": 0,
        "total_tokens": 0,
        "retrieval_latencies_ms": [],
    }


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    step = max(1, size - overlap)
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += step
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def _keyword_fallback_chunks(query: str, k: int = 4) -> list[str]:
    items = st.session_state.local_docs
    if not items:
        return []
    q_tokens = set(re.findall(r"\w+", query.lower()))
    if not q_tokens:
        return [item["chunk"] for item in items[:k]]

    scored = []
    for item in items:
        c_tokens = set(re.findall(r"\w+", item["chunk"].lower()))
        scored.append((len(q_tokens & c_tokens), item["chunk"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:k]]


def index_document(text: str, filename: str) -> tuple[int, bool]:
    chunks = chunk_text(text)
    if not chunks:
        return 0, True

    for ch in chunks:
        st.session_state.local_docs.append({"filename": filename, "chunk": ch})

    try:
        embeddings = embed(chunks)
        doc_id = f"doc_{st.session_state.doc_counter}"
        st.session_state.doc_counter += 1
        collection.add(
            ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
        )
        return len(chunks), True
    except Exception as exc:
        st.warning(
            f"Embedding API gagal ({type(exc).__name__}). "
            "Menggunakan penyimpanan chunk lokal sementara."
        )
        return len(chunks), False


def retrieve(query: str, k: int = 4) -> tuple[list[str], float]:
    started = time.perf_counter()
    if collection.count() > 0:
        try:
            q_emb = embed([query])[0]
            results = collection.query(
                query_embeddings=[q_emb],
                n_results=min(k, collection.count()),
                include=["documents"],
            )
            docs = results.get("documents", [[]])[0]
            latency_ms = (time.perf_counter() - started) * 1000
            if docs:
                return docs, latency_ms
        except Exception as exc:
            st.warning(
                f"Query embedding gagal ({type(exc).__name__}). "
                "Beralih ke pencocokan kata lokal."
            )

    fallback_docs = _keyword_fallback_chunks(query, k=k)
    latency_ms = (time.perf_counter() - started) * 1000
    return fallback_docs, latency_ms


def stream_and_track_tokens(
    stream, token_holder: dict[str, int]
) -> Generator[str, None, None]:
    chunks_count = 0
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            chunks_count += 1
            yield chunk.choices[0].delta.content
        if hasattr(chunk, "usage") and chunk.usage:
            token_holder["total"] = chunk.usage.total_tokens or (
                (chunk.usage.prompt_tokens or 0) + (chunk.usage.completion_tokens or 0)
            )
    if token_holder["total"] == 0:
        token_holder["total"] = chunks_count


with st.sidebar:
    st.header("Session Analytics")
    analytics = st.session_state.analytics
    latencies = analytics["retrieval_latencies_ms"]
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0

    m1, m2 = st.columns(2)
    m1.metric("Total Queries", analytics["total_queries"])
    m2.metric("Total Tokens", f"{analytics['total_tokens']:,}")
    st.metric("Avg Retrieval Latency", f"{avg_lat:.1f} ms")

    st.divider()
    st.header("Upload Documents")
    uploaded = st.file_uploader(
        "Upload .txt or .md files",
        type=["txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {file.name}..."):
                    text = file.read().decode("utf-8", errors="ignore")
                    n, ok_vec = index_document(text, file.name)
                    st.session_state.indexed_files.append(file.name)
                    if ok_vec:
                        st.success(f"{file.name}: {n} chunks indexed")
                    else:
                        st.info(f"{file.name}: {n} chunks siap (fallback lokal)")

    k = st.slider("Chunks to retrieve", 1, 8, 4)
    if st.button("Reset session"):
        st.session_state.messages = []
        st.session_state.indexed_files = []
        st.session_state.local_docs = []
        st.session_state.analytics = {
            "total_queries": 0,
            "total_tokens": 0,
            "retrieval_latencies_ms": [],
        }
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask about your documents..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    chunks, retrieval_ms = retrieve(user_input, k=k)
    st.session_state.analytics["total_queries"] += 1
    st.session_state.analytics["retrieval_latencies_ms"].append(retrieval_ms)

    context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."
    system = f"""Answer using ONLY the provided context. If missing, say so clearly.

Context:
{context}"""

    api_messages = [{"role": "system", "content": system}] + st.session_state.messages
    token_holder = {"total": 0}
    reply = ""

    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=CHAT_MODEL,
                max_tokens=1024,
                messages=api_messages,
                stream=True,
                stream_options={"include_usage": True},
            )
            reply = st.write_stream(stream_and_track_tokens(stream, token_holder)) or ""
        except Exception as exc:
            st.warning(
                f"Chat API bermasalah ({type(exc).__name__}). "
                "Menampilkan ringkasan dari konteks dokumen:"
            )

        if not reply.strip():
            if chunks:
                ringkasan = "\n\n".join(f"- {c.strip()}" for c in chunks)
                reply = (
                    "Model tidak mengembalikan teks balasan. Berikut potongan konteks "
                    f"relevan dari dokumen:\n\n{ringkasan}"
                )
            else:
                reply = (
                    "Model tidak mengembalikan teks balasan dan belum ada chunk "
                    "dokumen yang ditemukan."
                )
            st.markdown(reply)

    if token_holder["total"] == 0:
        token_holder["total"] = max(1, (len(system) + len(user_input) + len(reply)) // 4)
    st.session_state.analytics["total_tokens"] += token_holder["total"]
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()