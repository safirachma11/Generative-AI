import os
import subprocess
import sys
import tempfile
from pathlib import Path
from dotenv import find_dotenv, load_dotenv
import streamlit as st

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

if __name__ == "__main__" and not st.runtime.exists():
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]])
    )

load_dotenv(_APP_DIR / ".env")
load_dotenv(find_dotenv(usecwd=True))

from src.citations import extract_cited_sources, format_sources_for_display
from src.generator import stream_answer
from src.indexer import ResearchIndex
from src.retriever import Retriever

st.set_page_config(
    page_title="AI Research Assistant (OpenRouter)",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource
def get_index() -> ResearchIndex:
    return ResearchIndex(persist_dir=str(_APP_DIR / "data" / "chroma_db"))


@st.cache_resource
def get_retriever(_index: ResearchIndex) -> Retriever:
    return Retriever(_index)


index = get_index()
retriever = get_retriever(index)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "source_filter" not in st.session_state:
    st.session_state.source_filter = []

with st.sidebar:
    st.title("🔬 Research Assistant")
    st.caption("Powered by OpenRouter · Upload documents & get cited answers.")

    st.subheader("Upload Documents")
    uploaded = st.file_uploader(
        "PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded:
        for file in uploaded:
            if not index.is_indexed(file.name):
                with st.spinner(f"Indexing {file.name}..."):
                    suffix = Path(file.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(file.read())
                        tmp_path = tmp.name
                    try:
                        n = index.add_file(tmp_path, source_name=file.name)
                        st.success(f"✓ {file.name}: {n} chunks indexed")
                    except Exception as e:
                        st.error(f"Failed to index {file.name}: {e}")
                    finally:
                        os.unlink(tmp_path)
            else:
                st.info(f"Already indexed: {file.name}")

    indexed_sources = index.indexed_sources()

    if indexed_sources:
        st.subheader("Indexed Documents")
        for src in indexed_sources:
            col1, col2 = st.columns([4, 1])
            col1.caption(f"📄 {src}")
            if col2.button("✕", key=f"del_{src}", help=f"Remove {src}"):
                n = index.remove_file(src)
                st.success(f"Removed {n} chunks for {src}")
                st.rerun()

        st.subheader("Filter Sources")
        st.session_state.source_filter = st.multiselect(
            "Search only these documents",
            options=indexed_sources,
            default=[],
        )

    st.divider()
    with st.expander("Settings"):
        model = st.selectbox(
            "OpenRouter Model",
            [
                "openai/gpt-4o-mini",
                "openrouter/free",
                "openai/gpt-4o",
                "anthropic/claude-sonnet-4.5",
                "google/gemini-2.5-flash",
                "meta-llama/llama-3.3-70b-instruct",
            ],
        )
        k = st.slider("Chunks to retrieve", 3, 10, 6)
        min_score = st.slider("Min relevance score", 0.1, 0.9, 0.25, step=0.05)
        show_chunks = st.checkbox("Show retrieved chunks", value=False)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.3, step=0.05)

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

st.title("AI Research Assistant")

if not indexed_sources:
    st.info("👈 Upload one or more documents in the sidebar to get started.")
else:
    st.caption(f"Searching across **{len(indexed_sources)}** document(s) · {index.total_chunks:,} total chunks")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask a research question...", disabled=not indexed_sources):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    source_filter = st.session_state.source_filter or None
    chunks = retriever.retrieve(question, k=k, source_filter=source_filter, min_score=min_score)

    if show_chunks:
        with st.expander(f"🔍 Retrieved {len(chunks)} chunk(s)"):
            for i, c in enumerate(chunks, 1):
                st.markdown(f"**[Source {i}]** `{c.source}` p.{c.page} · score {c.score:.3f}")
                st.caption(c.text[:300] + "...")
                st.divider()

    if not chunks:
        answer = "No relevant content found in the indexed documents for that question."
        with st.chat_message("assistant"):
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
    else:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[-6:]
            if m["role"] in ("user", "assistant")
        ]

        with st.chat_message("assistant"):
            full_text = st.write_stream(
                stream_answer(
                    question=question,
                    chunks=chunks,
                    history=history[:-1],
                    model=model,
                    temperature=temperature,
                )
            )
            cited = extract_cited_sources(full_text, chunks)
            src_text = format_sources_for_display(cited)
            if src_text:
                st.markdown(src_text)

        final_content = full_text + src_text
        st.session_state.messages.append({"role": "assistant", "content": final_content})
