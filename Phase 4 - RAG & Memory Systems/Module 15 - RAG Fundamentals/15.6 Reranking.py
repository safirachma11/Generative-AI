import json
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv
from openai import APIStatusError, OpenAI

load_dotenv()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict = field(default_factory=dict)


class RAGRetriever:
    """Contoh retriever sederhana untuk mengambil kandidat chunk."""

    def __init__(self, chunks: list[RetrievedChunk]):
        self.chunks = chunks

    def retrieve(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        return self.chunks[:k]


def _extract_scores(raw_text: str | None, expected_len: int) -> list[float] | None:
    """Mengekstrak list angka skor dari respons JSON LLM secara aman."""
    if not raw_text:
        return None

    data = json.loads(raw_text)

    if isinstance(data, list):
        scores = data
    elif isinstance(data, dict):
        # Cari value pertama yang berbentuk list (misal {"scores": [...]})
        list_values = [v for v in data.values() if isinstance(v, list)]
        if not list_values:
            return None
        scores = list_values[0]
    else:
        return None

    parsed = [float(s) for s in scores]
    if len(parsed) != expected_len:
        return None

    return parsed


def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 -> rerank -> return top-3.
    """
    if not chunks or top_k <= 0:
        return []

    candidate_texts = "\n\n".join(
        f"[Candidate {i + 1}]\n{chunk.text}"
        for i, chunk in enumerate(chunks)
    )

    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON array of integers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: [score1, score2, ...]"""

    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            max_tokens=256,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content if response.choices else None
        scores = _extract_scores(content, expected_len=len(chunks))
        if scores is None:
            return sorted(chunks, key=lambda c: c.score, reverse=True)[:top_k]
    except APIStatusError as e:
        if e.status_code == 402:
            print(
                "Reranking LLM tidak dijalankan: kredit/saldo OpenRouter tidak cukup. "
                "Menampilkan kandidat berdasarkan skor retrieval awal sebagai fallback."
            )
        return sorted(chunks, key=lambda c: c.score, reverse=True)[:top_k]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return sorted(chunks, key=lambda c: c.score, reverse=True)[:top_k]

    scored = list(zip(chunks, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    reranked: list[RetrievedChunk] = []
    for chunk, llm_score in scored[:top_k]:
        # Batasi rentang skor ke 0-10 lalu normalisasi ke [0.0, 1.0]
        clamped_score = max(0.0, min(10.0, llm_score))
        chunk.score = clamped_score / 10.0
        reranked.append(chunk)

    return reranked


def retrieve_and_rerank(
    query: str,
    retriever: RAGRetriever,
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


if __name__ == "__main__":
    sample_chunks = [
        RetrievedChunk(
            "Reranking scores retrieved documents for query relevance.",
            "guide",
            0,
            0.72,
        ),
        RetrievedChunk(
            "Chunking splits long documents into smaller pieces.",
            "guide",
            1,
            0.81,
        ),
        RetrievedChunk(
            "Two-stage retrieval fetches more candidates before reranking.",
            "guide",
            2,
            0.65,
        ),
    ]

    query = "Why use reranking in RAG?"
    retriever = RAGRetriever(sample_chunks)

    print(f"Query: {query}")
    print("\nKandidat sebelum reranking:")
    for i, item in enumerate(sample_chunks, start=1):
        print(f"  {i}. [initial_score={item.score:.2f}] ({item.doc_id}, chunk {item.chunk_index}) {item.text}")

    results = retrieve_and_rerank(query, retriever, first_pass_k=3, final_k=2)

    print("\nHasil setelah reranking:")
    for rank, item in enumerate(results, start=1):
        print(f"  {rank}. [score={item.score:.2f}] ({item.doc_id}, chunk {item.chunk_index}) {item.text}")