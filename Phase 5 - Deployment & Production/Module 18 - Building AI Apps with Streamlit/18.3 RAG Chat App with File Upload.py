# 18.3 RAG Chat App with File Upload
# Run with: streamlit run "18.3 RAG Chat App with File Upload.py"
import os
import re
from collections.abc import Generator

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
st.title("Chat with Your Documents")


# ── Clients ───────────────────────────────────────────────────────────────────
@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


@st.cache_resource
def get_vector_store():
    chroma_client = chromadb.Client()
    return chroma_client.get_or_create_collection(
        "uploaded_docs", metadata={"hnsw:space": "cosine"}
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

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:
    st.session_state.doc_counter = 0
if "local_docs" not in st.session_state:
    st.session_state.local_docs = []  # fallback list of {"filename": str, "chunk": str}


# ── Helpers ───────────────────────────────────────────────────────────────────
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
    """Simple offline keyword overlap fallback when embedding API fails."""
    items = st.session_state.local_docs
    if not items:
        return []
    q_tokens = set(re.findall(r"\w+", query.lower()))
    if not q_tokens:
        return [item["chunk"] for item in items[:k]]

    scored = []
    for item in items:
        c_tokens = set(re.findall(r"\w+", item["chunk"].lower()))
        overlap_score = len(q_tokens & c_tokens)
        scored.append((overlap_score, item["chunk"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = [chunk for _, chunk in scored[:k]]
    return top if top else [item["chunk"] for item in items[:k]]


def index_document(text: str, filename: str) -> tuple[int, bool]:
    """Returns (chunk_count, used_vector_db)."""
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
            f"Embedding API gagal ({type(exc).__name__}: {exc}). "
            "Dokumen disimpan ke fallback teks lokal sementara."
        )
        return len(chunks), False


def retrieve(query: str, k: int = 4) -> list[str]:
    if collection.count() > 0:
        try:
            q_emb = embed([query])[0]
            results = collection.query(
                query_embeddings=[q_emb],
                n_results=min(k, collection.count()),
                include=["documents", "metadatas"],
            )
            docs = results.get("documents", [[]])[0]
            if docs:
                return docs
        except Exception as exc:
            st.warning(
                f"Query embedding gagal ({type(exc).__name__}: {exc}). "
                "Menggunakan fallback pencocokan kata lokal."
            )
    return _keyword_fallback_chunks(query, k=k)


def clear_all_data() -> None:
    st.session_state.messages = []
    st.session_state.indexed_files = []
    st.session_state.local_docs = []
    try:
        existing = collection.get()
        ids = existing.get("ids", [])
        if ids:
            collection.delete(ids=ids)
    except Exception:
        pass


def stream_text(stream) -> Generator[str, None, None]:
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


# ── Sidebar: file upload ──────────────────────────────────────────────────────
with st.sidebar:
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
                        st.info(f"{file.name}: {n} chunks siap (mode fallback lokal)")

    if st.session_state.indexed_files:
        st.subheader("Indexed files")
        for f in st.session_state.indexed_files:
            st.caption(f"✓ {f}")

    st.divider()
    k = st.slider("Chunks to retrieve", 1, 8, 4)
    show_src = st.checkbox("Show retrieved context", value=False)
    if st.button("Clear all"):
        clear_all_data()
        st.rerun()

# ── Main chat ─────────────────────────────────────────────────────────────────
col_chat, col_context = st.columns([3, 1]) if show_src else (st.container(), None)

with col_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask about your documents..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        chunks = retrieve(user_input, k=k)
        context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."

        if show_src and col_context is not None:
            with col_context:
                st.subheader("Retrieved context")
                if not chunks:
                    st.caption("No chunks retrieved.")
                for i, chunk in enumerate(chunks, 1):
                    with st.expander(f"Chunk {i}"):
                        st.caption(chunk[:300])

        system = f"""Answer the user's question using ONLY the context below.
If the context does not contain the answer, say so clearly.

Context:
{context}"""

        api_messages = [{"role": "system", "content": system}] + st.session_state.messages

        with st.chat_message("assistant"):
            try:
                stream = client.chat.completions.create(
                    model=CHAT_MODEL,
                    max_tokens=1024,
                    messages=api_messages,
                    stream=True,
                )
                reply = st.write_stream(stream_text(stream))
                if reply:
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                else:
                    st.warning(
                        "Model tidak mengembalikan teks (kemungkinan kuota model gratis habis atau kosong)."
                    )
            except Exception as exc:
                st.error(f"Gagal memanggil model chat ({type(exc).__name__}): {exc}")