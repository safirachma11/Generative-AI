# 18.5 Performance Patterns
# Run with: streamlit run "18.5 Performance Patterns.py"
import json
import time
from pathlib import Path

import chromadb
import streamlit as st

st.set_page_config(page_title="Performance Patterns", page_icon="⚡", layout="centered")
st.title("Streamlit Performance Patterns")


# @st.cache_resource: for objects that are NOT serialisable
# (API clients, DB connections, loaded models)
# Created once per server process, shared across all sessions
@st.cache_resource
def get_vector_store(persist_dir: str = "data/chroma_perf"):
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})


# @st.cache_data: for serialisable data (DataFrames, dicts, lists)
# Cached per unique set of arguments, per session
@st.cache_data(ttl=3600)  # expire after 1 hour
def load_benchmark_results(filepath: str) -> list[dict]:
    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


# Progress indicators for long operations
def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()
    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name} ({len(text)} chars)...")
        time.sleep(0.15)  # simulate indexing work
        progress.progress(
            (i + 1) / len(texts), text=f"Indexed {i + 1}/{len(texts)}"
        )
    progress.empty()
    status.empty()
    st.success(f"Indexed {len(texts)} documents.")


if __name__ == "__main__":
    store = get_vector_store()
    st.caption(f"Vector store ready. Current chunks: {store.count()}")

    if st.button("Run Progress Demo"):
        sample_texts = ["Chunk A content", "Chunk B content", "Chunk C content"]
        sample_files = ["doc_a.txt", "doc_b.txt", "doc_c.txt"]
        index_with_progress(sample_texts, sample_files)
