# 18.2 Minimal Chat App
# Run with: streamlit run "18.2 Minimal Chat App.py"
import os
from collections.abc import Generator

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="centered")
st.title("AI Chat")


# ── Client (cached - created once per server process) ─────────────────────────
@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def stream_text(stream) -> Generator[str, None, None]:
    """Yield text deltas from an OpenAI-compatible chat completion stream."""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


client = get_client()
default_model = (
    os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
    .removeprefix("openrouter/")
    .strip()
)

# ── Session state initialisation ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": str, "content": str}

# ── Sidebar settings ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    model_options = list(
        dict.fromkeys(
            [
                default_model,
                "nvidia/nemotron-3.5-lightning:free",
                "openrouter/free",
            ]
        )
    )
    model = st.selectbox("Model", model_options)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    max_tokens = st.number_input(
        "Max tokens", min_value=64, max_value=4096, value=1024, step=64
    )
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=100,
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ── Render existing messages ──────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Handle new user input ─────────────────────────────────────────────────────
if user_input := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    api_messages = []
    if system_prompt.strip():
        api_messages.append({"role": "system", "content": system_prompt.strip()})
    api_messages.extend(st.session_state.messages)

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=model,
            max_tokens=int(max_tokens),
            temperature=temperature,
            messages=api_messages,
            stream=True,
        )
        response_text = st.write_stream(stream_text(stream))

    st.session_state.messages.append({"role": "assistant", "content": response_text})
