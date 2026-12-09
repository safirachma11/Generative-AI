# pages/1_Chat.py
import streamlit as st

from components.chat import init_session, render_messages
from components.sidebar import render_model_settings
from utils.clients import get_openrouter_client, stream_text

st.set_page_config(page_title="Chat", page_icon="💬", layout="centered")
st.title("💬 AI Chat")

init_session("chat_messages")
settings = render_model_settings("chat")
client = get_openrouter_client()

with st.sidebar:
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=100,
    )
    if st.button("Clear chat"):
        st.session_state.chat_messages = []
        st.rerun()

render_messages(st.session_state.chat_messages)

if user_input := st.chat_input("Type a message..."):
    st.session_state.chat_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    api_messages = []
    if system_prompt.strip():
        api_messages.append({"role": "system", "content": system_prompt.strip()})
    api_messages.extend(st.session_state.chat_messages)

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=settings["model"],
            temperature=settings["temperature"],
            max_tokens=settings["max_tokens"],
            messages=api_messages,
            stream=True,
        )
        reply = st.write_stream(stream_text(stream))

    st.session_state.chat_messages.append({"role": "assistant", "content": reply})
