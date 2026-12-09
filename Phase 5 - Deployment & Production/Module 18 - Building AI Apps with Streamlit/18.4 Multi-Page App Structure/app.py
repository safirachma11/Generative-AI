# app.py
# Run with: streamlit run app.py
import streamlit as st

st.set_page_config(page_title="My AI App", page_icon="🚀", layout="wide")

st.title("🚀 Multi-Page GenAI Workspace")
st.markdown(
    """
Welcome to the modular Streamlit AI application structure from **Module 18.4**.

Use the sidebar navigation to switch between pages:
- **1 Chat**: General streaming assistant using shared `utils.clients` and `components`.
- **2 RAG**: Document upload, embedding, ChromaDB retrieval, and grounded Q&A.
- **3 Evaluation**: Quick prompt/response inspection and session overview.
"""
)

col1, col2, col3 = st.columns(3)
col1.metric("Chat Messages", len(st.session_state.get("chat_messages", [])))
col2.metric("RAG Messages", len(st.session_state.get("rag_messages", [])))
col3.metric("Indexed Files", len(st.session_state.get("indexed_files", [])))
