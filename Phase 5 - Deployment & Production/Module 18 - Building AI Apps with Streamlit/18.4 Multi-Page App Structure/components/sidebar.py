# components/sidebar.py
import streamlit as st

from utils.clients import get_chat_model


def render_model_settings(key_prefix: str = "global") -> dict:
    """Render shared sidebar settings and return selected parameters."""
    with st.sidebar:
        st.header("Model Settings")
        default_model = get_chat_model()
        options = list(dict.fromkeys([default_model, "openrouter/free"]))
        model = st.selectbox("Model", options, key=f"{key_prefix}_model")
        temperature = st.slider(
            "Temperature", 0.0, 1.0, 0.7, step=0.05, key=f"{key_prefix}_temp"
        )
        max_tokens = st.number_input(
            "Max tokens",
            min_value=64,
            max_value=4096,
            value=1024,
            step=64,
            key=f"{key_prefix}_max_tokens",
        )
    return {
        "model": model,
        "temperature": temperature,
        "max_tokens": int(max_tokens),
    }
