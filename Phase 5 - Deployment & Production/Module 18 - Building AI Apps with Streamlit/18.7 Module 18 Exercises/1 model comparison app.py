"""Exercise 1: Model Comparison Streamlit app using asyncio.gather in a thread."""

# Run with: streamlit run "1 model comparison app.py"
from __future__ import annotations

import asyncio
import concurrent.futures
import os
import time
from dataclasses import dataclass

import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

st.set_page_config(page_title="Model Comparison", page_icon="⚖️", layout="wide")
st.title("⚖️ Side-by-Side Model Comparison")


@dataclass
class ModelResult:
    model: str
    content: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    error: str | None = None


def get_api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")
    return api_key


async def _call_model(
    api_key: str, model: str, prompt: str, temperature: float
) -> ModelResult:
    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    started = time.perf_counter()
    try:
        resp = await client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        usage = resp.usage
        p_tok = usage.prompt_tokens if usage else 0
        c_tok = usage.completion_tokens if usage else 0
        t_tok = usage.total_tokens if usage else (p_tok + c_tok)
        content = resp.choices[0].message.content or ""
        return ModelResult(model, content, latency_ms, p_tok, c_tok, t_tok)
    except Exception as exc:
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        return ModelResult(model, "", latency_ms, 0, 0, 0, error=str(exc))
    finally:
        await client.close()


async def _compare_async(
    api_key: str, models: list[str], prompt: str, temperature: float
) -> list[ModelResult]:
    return await asyncio.gather(
        *[_call_model(api_key, m, prompt, temperature) for m in models]
    )


def run_comparison_in_thread(
    api_key: str, model_a: str, model_b: str, prompt: str, temperature: float
) -> list[ModelResult]:
    """Run asyncio.gather inside a worker thread so Streamlit's loop never conflicts."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            asyncio.run,
            _compare_async(api_key, [model_a, model_b], prompt, temperature),
        )
        return future.result()


default_model = (
    os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
    .removeprefix("openrouter/")
    .strip()
)

with st.sidebar:
    st.header("Models")
    model_a = st.text_input("Model A", value=default_model)
    model_b = st.text_input("Model B", value="openrouter/free")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.5, step=0.05)

prompt = st.text_area(
    "Prompt to compare",
    placeholder="Explain the difference between RAG and fine-tuning in 3 bullets.",
    height=100,
)

if st.button("Compare Models", disabled=not prompt.strip()):
    api_key = get_api_key()
    with st.spinner("Calling both models concurrently..."):
        results = run_comparison_in_thread(
            api_key, model_a.strip(), model_b.strip(), prompt.strip(), temperature
        )

    col_a, col_b = st.columns(2)
    for col, res in zip((col_a, col_b), results):
        with col:
            st.subheader(res.model)
            m1, m2, m3 = st.columns(3)
            m1.metric("Latency", f"{res.latency_ms} ms")
            m2.metric("Input Tokens", res.prompt_tokens)
            m3.metric("Output Tokens", res.completion_tokens)
            st.divider()
            if res.error:
                st.error(res.error)
            else:
                st.markdown(res.content)
