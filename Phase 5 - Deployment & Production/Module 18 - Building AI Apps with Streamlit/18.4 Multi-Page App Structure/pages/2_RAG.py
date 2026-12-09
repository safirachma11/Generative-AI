# pages/2_RAG.py
import streamlit as st

from components.chat import init_session, render_messages
from components.sidebar import render_model_settings
from utils.clients import get_openrouter_client, stream_text
from utils.rag import index_document, retrieve_chunks

st.set_page_config(page_title="RAG", page_icon="📚", layout="wide")
st.title("📚 RAG Document Chat")

init_session("rag_messages")
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:
    st.session_state.doc_counter = 0

settings = render_model_settings("rag")
client = get_openrouter_client()

with st.sidebar:
    st.divider()
    st.subheader("Documents")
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
                    doc_id = f"doc_{st.session_state.doc_counter}"
                    st.session_state.doc_counter += 1
                    n = index_document(text, file.name, doc_id)
                    st.session_state.indexed_files.append(file.name)
                    st.success(f"{file.name}: {n} chunks indexed")

    k = st.slider("Chunks to retrieve", 1, 8, 4)

render_messages(st.session_state.rag_messages)

if user_input := st.chat_input("Ask about your documents..."):
    st.session_state.rag_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    chunks = retrieve_chunks(user_input, k=k)
    context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."
    system = f"""Answer using ONLY the provided context. If missing, say so clearly.

Context:
{context}"""

    api_messages = [{"role": "system", "content": system}] + st.session_state.rag_messages
    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=settings["model"],
            temperature=settings["temperature"],
            max_tokens=settings["max_tokens"],
            messages=api_messages,
            stream=True,
        )
        reply = st.write_stream(stream_text(stream))

    st.session_state.rag_messages.append({"role": "assistant", "content": reply})
