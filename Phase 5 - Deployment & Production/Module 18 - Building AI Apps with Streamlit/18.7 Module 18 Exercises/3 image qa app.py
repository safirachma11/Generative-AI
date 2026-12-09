"""Exercise 3: Image Q&A Streamlit app with base64 upload and streaming response."""

# Run with: streamlit run "3 image qa app.py"
from __future__ import annotations

import base64
import os
from collections.abc import Generator
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="Image Q&A", page_icon="🖼️", layout="wide")
st.title("🖼️ Image Q&A Assistant")


@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def encode_image_data_url(raw_bytes: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext == "jpg":
        ext = "jpeg"
    b64 = base64.standard_b64encode(raw_bytes).decode("utf-8")
    return f"data:image/{ext};base64,{b64}"


def stream_text(stream) -> Generator[str, None, None]:
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


client = get_client()

with st.sidebar:
    st.header("Vision Settings")
    vision_model = st.text_input(
        "Vision Model (OpenRouter)",
        value="nvidia/nemotron-nano-12b-v2-vl:free",
        help="Gunakan model vision di OpenRouter, misalnya nvidia/nemotron-nano-12b-v2-vl:free atau openai/gpt-4o.",
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, step=0.05)

uploaded_image = st.file_uploader(
    "Upload a PNG or JPG image",
    type=["png", "jpg", "jpeg"],
)

if uploaded_image is not None:
    col_img, col_qa = st.columns([1, 1])
    raw_bytes = uploaded_image.getvalue()
    with col_img:
        st.image(raw_bytes, caption=uploaded_image.name, use_container_width=True)

    with col_qa:
        question = st.text_area(
            "Ask a question about this image",
            value="Describe what you see in this image in detail.",
            height=100,
        )
        if st.button("Ask about image", disabled=not question.strip()):
            data_url = encode_image_data_url(raw_bytes, uploaded_image.name)
            stream = client.chat.completions.create(
                model=vision_model.strip(),
                temperature=temperature,
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question.strip()},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                stream=True,
            )
            st.subheader("Answer")
            st.write_stream(stream_text(stream))
else:
    st.info("Upload a PNG or JPG image above to ask questions about it.")
