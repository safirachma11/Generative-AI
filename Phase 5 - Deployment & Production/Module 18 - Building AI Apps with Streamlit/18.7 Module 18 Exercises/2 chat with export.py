"""Exercise 2: Basic chat app with JSON conversation export."""

# Run with: streamlit run "2 chat with export.py"
from __future__ import annotations

import json
import os
import time
from collections.abc import Generator

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="AI Chat + Export", page_icon="💾", layout="centered")
st.title("💾 AI Chat with Conversation Export")


@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def stream_text(stream) -> Generator[str, None, None]:
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def serialise_conversation(messages: list[dict], model: str) -> str:
    payload = {
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "message_count": len(messages),
        "messages": messages,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


client = get_client()
default_model = (
    os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
    .removeprefix("openrouter/")
    .strip()
)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Settings")
    model = st.text_input("Model", value=default_model)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=90,
    )

    st.divider()
    st.header("Export")
    has_messages = len(st.session_state.messages) > 0
    export_json = serialise_conversation(st.session_state.messages, model.strip())
    st.download_button(
        label="⬇️ Download Conversation (.json)",
        data=export_json,
        file_name=f"chat_export_{time.strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        disabled=not has_messages,
        use_container_width=True,
    )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    api_messages = []
    if system_prompt.strip():
        api_messages.append({"role": "system", "content": system_prompt.strip()})
    api_messages.extend(st.session_state.messages)

    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=model.strip(),
                temperature=temperature,
                max_tokens=1024,
                messages=api_messages,
                stream=True,
            )
            reply = st.write_stream(stream_text(stream))
            if reply:
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.rerun()
            else:
                st.warning("Tidak ada balasan yang diterima dari model.")
        except Exception as exc:
            st.error(f"Gagal memanggil model ({type(exc).__name__}): {exc}")