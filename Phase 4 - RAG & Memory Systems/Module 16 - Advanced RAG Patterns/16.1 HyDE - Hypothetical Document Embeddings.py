from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

# Konsisten dengan pola OpenRouter di Phase 2 dan Phase 3.
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict[str, Any]


class RAGRetriever:
    """Wrapper ringan di atas koleksi ChromaDB untuk kebutuhan retrieval."""

    def __init__(
        self,
        collection: Any,
        persist_dir: str | None = None,
        collection_name: str = "hyde_demo",
    ) -> None:
        if collection is not None:
            self._collection = collection
        else:
            client = chromadb.PersistentClient(path=persist_dir or "./chroma_db")
            self._collection = client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )


def embed_texts(
    texts: list[str],
    model: str | None = None,
) -> list[list[float]]:
    """Embed texts with the same OpenRouter client used by Module 16."""
    response = openrouter_client.embeddings.create(
        model=model or os.environ.get("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        input=texts,
    )
    return [
        item.embedding
        for item in sorted(response.data, key=lambda result: result.index)
    ]


def generate_hypothetical_document(
    query: str,
    model: str | None = None,
) -> str:
    """
    Ask the LLM via OpenRouter to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": (
                    "Write a short, factual passage (3-5 sentences) that would directly answer "
                    "the given question. Write as if you are the ideal document that should be "
                    "retrieved. Be specific and informative. Do not say 'this passage' - just "
                    "write the content."
                ),
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    content = response.choices[0].message.content
    return (content or "").strip()


def hyde_retrieve(
    query: str,
    retriever: RAGRetriever,
    k: int = 5,
    use_both: bool = True,
) -> list[RetrievedChunk]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    count = retriever._collection.count()
    if count == 0:
        return []

    n_results = min(k, count)

    # 1. Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:120]}...\n")

    # 2. Embed hypothesis (and query if needed)
    h_embedding = embed_texts([hypothesis])[0]
    q_embedding = embed_texts([query])[0] if use_both else None

    # 3. Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding],
        n_results=n_results,
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        safe_meta = meta or {}
        chunk_id = f"{safe_meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=str(safe_meta.get("doc_id", "")),
                    chunk_index=int(safe_meta.get("chunk_index", 0)),
                    score=round(1.0 - float(dist) / 2.0, 4),
                    metadata=safe_meta,
                )
            )

    if use_both and q_embedding is not None:
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding],
            n_results=n_results,
            include=["documents", "distances", "metadatas"],
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            safe_meta = meta or {}
            chunk_id = f"{safe_meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        doc_id=str(safe_meta.get("doc_id", "")),
                        chunk_index=int(safe_meta.get("chunk_index", 0)),
                        score=round(1.0 - float(dist) / 2.0, 4),
                        metadata=safe_meta,
                    )
                )

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


if __name__ == "__main__":
    # Menggunakan koleksi persisten agar data tersimpan dan siap dites ulang
    rag_retriever = RAGRetriever(
        collection=None,
        persist_dir="./hyde_db",
        collection_name="hyde_demo",
    )

    if rag_retriever._collection.count() == 0:
        sample_docs = [
            (
                "HyDE (Hypothetical Document Embeddings) menghasilkan dokumen jawaban hipotetis "
                "terlebih dahulu dari pertanyaan pengguna, lalu mengubahnya menjadi embedding "
                "untuk mencari potongan dokumen nyata yang paling mirip secara semantik."
            ),
            (
                "Vector database menyimpan vektor embedding beserta metadata dokumen dan "
                "mengambil chunk relevan berdasarkan metrik jarak atau kemiripan vektor."
            ),
            (
                "Reciprocal Rank Fusion (RRF) menggabungkan beberapa peringkat hasil pencarian "
                "tanpa perlu menyamakan skala skor mentah antar kueri."
            ),
        ]
        rag_retriever._collection.add(
            ids=["doc_hyde_0", "doc_vec_0", "doc_rrf_0"],
            documents=sample_docs,
            embeddings=embed_texts(sample_docs),
            metadatas=[
                {"doc_id": "hyde_intro", "chunk_index": 0},
                {"doc_id": "vector_db", "chunk_index": 0},
                {"doc_id": "rrf_overview", "chunk_index": 0},
            ],
        )

    sample_query = "Bagaimana cara kerja HyDE saat melakukan retrieval?"
    retrieved = hyde_retrieve(
        query=sample_query,
        retriever=rag_retriever,
        k=3,
        use_both=True,
    )

    print("Hasil Retrieval HyDE:")
    for rank, item in enumerate(retrieved, start=1):
        print(f"{rank}. [{item.doc_id} | chunk {item.chunk_index}] score={item.score}")
        print(f"   {item.text}")