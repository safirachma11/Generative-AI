import os
from pathlib import Path
from typing import Generator
from dotenv import find_dotenv, load_dotenv
from openai import OpenAI
from src.retriever import RetrievedChunk

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
load_dotenv(find_dotenv(usecwd=True))

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

SYSTEM_PROMPT = """You are a research assistant. Answer the user's question using ONLY
the provided source excerpts. Every factual claim must be followed by a citation in the
format [Source N] corresponding to the numbered sources below.

Rules:
- Only use information from the provided sources.
- If the sources don't contain the answer, say: "I don't have enough information to answer that from the provided documents."
- Never fabricate citations or facts.
- Be thorough but concise."""


def build_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source {i}] {chunk.source}"
        if chunk.page:
            header += f", page {chunk.page}"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)


def stream_answer(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict],
    model: str = "openai/gpt-4o-mini",
    max_tokens: int = 1536,
    temperature: float = 0.3,
) -> Generator[str, None, None]:
    """Stream the LLM answer token by token using OpenRouter."""
    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
    context = build_context(chunks)

    user_content = f"""Sources:
{context}

---

Question: {question}"""

    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + list(history)
        + [{"role": "user", "content": user_content}]
    )

    stream = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=messages,
        stream=True,
    )

    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
