# utils/clients.py
import os
from collections.abc import Generator

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def _get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


@st.cache_resource
def get_openrouter_client() -> OpenAI:
    api_key = _get_secret("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY belum disetel di .streamlit/secrets.toml atau .env."
        )
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def get_chat_model() -> str:
    return (
        _get_secret("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
        .removeprefix("openrouter/")
        .strip()
    )


def get_embed_model() -> str:
    return _get_secret(
        "OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free"
    ).strip()


def stream_text(stream) -> Generator[str, None, None]:
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
