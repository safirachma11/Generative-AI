# components/chat.py
import streamlit as st


def render_messages(messages: list[dict]) -> None:
    """Render a message list in the chat UI."""
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def init_session(key: str = "messages") -> None:
    """Initialise session state for a chat page."""
    if key not in st.session_state:
        st.session_state[key] = []
