"""Module 16 advanced RAG exercises.

Exercises 1-6 cover HyDE, self-query retrieval, RRF, hybrid search,
multi-hop retrieval, and RAG evaluation. Import this module for the helpers
or run it to see a dependency-free smoke test of the deterministic examples.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Exercise 1: reciprocal rank fusion with configurable ranks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RankedResult:
    id: str
    text: str
    score: float = 0.0


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RankedResult]],
    k: int = 60,
    top_n: int = 5,
) -> list[RankedResult]:
    if k < 1:
        raise ValueError("k must be greater than zero")
    if top_n < 1:
        raise ValueError("top_n must be greater than zero")

    scores: dict[str, float] = {}
    lookup: dict[str, RankedResult] = {}
    for ranking in ranked_lists:
        for rank, result in enumerate(ranking, start=1):
            scores[result.id] = scores.get(result.id, 0.0) + 1.0 / (k + rank)
            lookup[result.id] = result

    return [
        RankedResult(
            id=result_id,
            text=lookup[result_id].text,
            score=round(scores[result_id], 6),
        )
        for result_id in sorted(scores, key=scores.get, reverse=True)[:top_n]
    ]


# ---------------------------------------------------------------------------
# Exercise 2: hybrid dense/BM25-like weighted search using only stdlib
# ---------------------------------------------------------------------------
WORD_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [word.casefold() for word in WORD_PATTERN.findall(text)]


def normalized_overlap(query: str, document: str) -> float:
    """Small dependency-free sparse score for the exercise's smoke test."""
    query_terms = set(tokenize(query))
    document_terms = set(tokenize(document))
    if not query_terms:
        return 0.0
    return len(query_terms & document_terms) / len(query_terms)


def hybrid_search(
    documents: Sequence[dict[str, Any]],
    dense_scores: Sequence[float],
    query: str,
    alpha: float = 0.5,
    top_n: int = 3,
) -> list[RankedResult]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if len(documents) != len(dense_scores):
        raise ValueError("documents and dense_scores must have the same length")

    sparse_scores = [
        normalized_overlap(query, str(document.get("text", "")))
        for document in documents
    ]
    ranked = []
    for document, dense_score, sparse_score in zip(documents, dense_scores, sparse_scores):
        combined = alpha * float(dense_score) + (1.0 - alpha) * sparse_score
        ranked.append(
            RankedResult(
                id=str(document.get("id", "")),
                text=str(document.get("text", "")),
                score=round(combined, 6),
            )
        )
    return sorted(ranked, key=lambda result: result.score, reverse=True)[:top_n]


# ---------------------------------------------------------------------------
# Exercise 3: OpenRouter-backed HyDE and self-query helpers
# ---------------------------------------------------------------------------
def openrouter_chat_client() -> Any:
    """Create the OpenRouter-compatible client shared with earlier modules."""
    try:
        from dotenv import load_dotenv
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Module 16 requires 'openai', 'python-dotenv', 'numpy', 'pydantic', "
            "and 'rank-bm25'."
        ) from exc

    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def generate_hypothetical_document(query: str) -> str:
    client = openrouter_chat_client()
    model = os.environ.get("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini")
    response = client.chat.completions.create(
        model=model,
        max_tokens=300,
        messages=[
            {"role": "system", "content": "Write a short factual passage that directly answers the question."},
            {"role": "user", "content": query},
        ],
    )
    return response.choices[0].message.content


def parse_self_query(query: str, metadata_fields: dict[str, str]) -> dict[str, Any]:
    client = openrouter_chat_client()
    model = os.environ.get("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini")
    fields = "\n".join(f"- {name}: {description}" for name, description in metadata_fields.items())
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Parse the query into {semantic_query, filters, explanation}. "
                    "Each filter is {field, operator, value}. Available fields:\n"
                    + fields
                ),
            },
            {"role": "user", "content": query},
        ],
    )
    return json.loads(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Exercise 4: multi-hop follow-up extraction
# ---------------------------------------------------------------------------
def extract_follow_up_queries(
    question: str,
    context: str,
    answer_so_far: str = "[not generated]",
) -> dict[str, Any]:
    client = openrouter_chat_client()
    model = os.environ.get("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini")
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Determine whether more information is needed. Return JSON: "
                    '{"needs_more": true|false, "follow_up_queries": ["..."]}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\nContext:\n{context}\n"
                    f"Partial answer: {answer_so_far}"
                ),
            },
        ],
    )
    return json.loads(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Exercise 5: simple retrieval quality metrics
# ---------------------------------------------------------------------------
def precision_at_k(relevant_ids: set[str], retrieved_ids: Sequence[str], k: int = 3) -> float:
    if k < 1:
        raise ValueError("k must be greater than zero")
    hits = sum(document_id in relevant_ids for document_id in retrieved_ids[:k])
    return hits / k


def reciprocal_rank(relevant_ids: set[str], retrieved_ids: Sequence[str]) -> float:
    for rank, document_id in enumerate(retrieved_ids, start=1):
        if document_id in relevant_ids:
            return 1.0 / rank
    return 0.0


if __name__ == "__main__":
    bm25 = [
        RankedResult("d3", "BM25 is a keyword retrieval algorithm", 0.91),
        RankedResult("d1", "RAG combines retrieval and generation", 0.78),
        RankedResult("d5", "Hybrid search blends search methods", 0.65),
    ]
    dense = [
        RankedResult("d1", "RAG combines retrieval and generation", 0.95),
        RankedResult("d5", "Hybrid search blends search methods", 0.88),
        RankedResult("d4", "Chunking splits documents", 0.72),
    ]
    print("RRF smoke test:", reciprocal_rank_fusion([bm25, dense], top_n=3))

    docs = [
        {"id": "d1", "text": "RAG retrieval generation"},
        {"id": "d2", "text": "vector database embeddings"},
    ]
    print("Hybrid smoke test:", hybrid_search(docs, [0.8, 0.4], "RAG retrieval", top_n=2))
    print("Precision@3 smoke test:", precision_at_k({"d1", "d5"}, ["d1", "d2", "d5"], k=3))
