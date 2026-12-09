from __future__ import annotations

import json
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


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    response = openrouter_client.embeddings.create(
        model=model or os.environ.get("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        input=texts,
    )
    return [
        item.embedding
        for item in sorted(response.data, key=lambda result: result.index)
    ]


class RAGRetriever:
    """Retriever berbasis ChromaDB untuk mendukung multi-hop RAG."""

    def __init__(
        self,
        collection: Any = None,
        persist_dir: str = "./multihop_db",
        collection_name: str = "multihop_demo",
        embedding_model: str | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        if collection is not None:
            self._collection = collection
        else:
            client = chromadb.PersistentClient(path=persist_dir)
            self._collection = client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        count = self._collection.count()
        if count == 0:
            return []

        q_vec = embed_texts([query], model=self.embedding_model)[0]
        res = self._collection.query(
            query_embeddings=[q_vec],
            n_results=min(k, count),
            include=["documents", "distances", "metadatas"],
        )

        chunks: list[RetrievedChunk] = []
        for text, dist, meta in zip(
            res["documents"][0],
            res["distances"][0],
            res["metadatas"][0],
        ):
            safe_meta = meta or {}
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=str(safe_meta.get("doc_id", "")),
                    chunk_index=int(safe_meta.get("chunk_index", 0)),
                    score=round(1.0 - float(dist) / 2.0, 4),
                    metadata=safe_meta,
                )
            )
        return chunks


def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
    model: str | None = None,
) -> dict:
    """
    After a first retrieval round, ask the LLM via OpenRouter if additional queries
    are needed to fully answer the question.
    """
    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.
Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )
    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        return {"needs_more": False, "follow_up_queries": []}
    return json.loads(raw)


def multi_hop_rag(
    question: str,
    retriever: RAGRetriever,
    max_hops: int = 3,
    k_per_hop: int = 3,
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.
    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)
        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break

        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],
            answer_so_far="[not yet generated]",
        )
        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break
        next_query = check["follow_up_queries"][0]
        queries_used.append(next_query)
        print(f" Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


if __name__ == "__main__":
    rag_retriever = RAGRetriever(
        persist_dir="./multihop_db",
        collection_name="multihop_demo",
    )

    if rag_retriever._collection.count() == 0:
        sample_docs = [
            (
                "Multi-hop RAG melakukan beberapa putaran retrieval secara iteratif ketika "
                "konteks awal belum menjawab seluruh bagian pertanyaan."
            ),
            (
                "Pada putaran lanjutan, LLM mengevaluasi konteks yang sudah ditemukan dan "
                "menghasilkan follow-up query untuk mencari informasi tambahan yang masih kurang."
            ),
            (
                "Chunk yang sudah ditemukan digabungkan tanpa duplikasi berdasarkan ID dokumen "
                "dan indeks chunk sebelum diteruskan ke tahap generasi jawaban akhir."
            ),
        ]
        rag_retriever._collection.add(
            ids=["doc_mh_0", "doc_fu_0", "doc_dedup_0"],
            documents=sample_docs,
            embeddings=embed_texts(sample_docs),
            metadatas=[
                {"doc_id": "multihop_intro", "chunk_index": 0},
                {"doc_id": "followup_queries", "chunk_index": 0},
                {"doc_id": "chunk_merging", "chunk_index": 0},
            ],
        )

    question = "Bagaimana multi-hop RAG menentukan follow-up query dan menggabungkan chunk?"
    outcome = multi_hop_rag(question=question, retriever=rag_retriever, max_hops=3, k_per_hop=2)

    print(f"\nTotal hops: {outcome['hops']}")
    print("Queries used:", outcome["queries_used"])
    print(f"Total unique chunks collected: {len(outcome['chunks'])}")
    for idx, ch in enumerate(outcome["chunks"], start=1):
        print(f"  {idx}. [{ch.doc_id} | chunk {ch.chunk_index} | score={ch.score}] {ch.text}")