# pages/3_Evaluation.py
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")
st.title("📊 Session Evaluation Overview")

chat_msgs = st.session_state.get("chat_messages", [])
rag_msgs = st.session_state.get("rag_messages", [])

c1, c2 = st.columns(2)
c1.metric("Chat Turns", len(chat_msgs) // 2)
c2.metric("RAG Turns", len(rag_msgs) // 2)

all_rows = [
    {"page": "Chat", "role": m["role"], "chars": len(m["content"])}
    for m in chat_msgs
] + [
    {"page": "RAG", "role": m["role"], "chars": len(m["content"])}
    for m in rag_msgs
]

if all_rows:
    st.dataframe(pd.DataFrame(all_rows), use_container_width=True)
else:
    st.info("No messages recorded yet. Try chatting on the Chat or RAG page first.")
