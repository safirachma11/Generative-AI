from dataclasses import dataclass
import os
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")

client_or = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)


def embed_texts(
    texts: list[str],
    model: str = "openai/text-embedding-3-small",
) -> list[list[float]]:
    response = client_or.embeddings.create(model=model, input=texts)
    return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    """Retrieves relevant chunks from a ChromaDB collection. Supports semantic search and metadata pre-filtering."""

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        total = self._collection.count()
        if total == 0:
            return []

        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, total),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        chunks: list[RetrievedChunk] = []

        if results.get("documents") and results["documents"][0]:
            for text, dist, meta in zip(
                results["documents"][0],
                results["distances"][0],
                results["metadatas"][0],
            ):
                # ChromaDB cosine distance: 0 = identical, 2 = opposite
                # Convert to similarity score in [0, 1]
                similarity = 1 - (dist / 2)
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        doc_id=meta.get("doc_id", ""),
                        chunk_index=meta.get("chunk_index", 0),
                        score=round(similarity, 4),
                        metadata=meta,
                    )
                )

        return sorted(chunks, key=lambda c: c.score, reverse=True)


if __name__ == "__main__":
    chroma_client = chromadb.PersistentClient(path="./chroma_db_15_4")
    collection = chroma_client.get_or_create_collection(
        name="rag_retrieval_openrouter",
        metadata={"hnsw:space": "cosine"},
    )

    docs = [
        (
            "doc_rag_0",
            "Retrieval-Augmented Generation menggabungkan pencarian dokumen dengan generasi teks.",
            {"doc_id": "doc_rag", "chunk_index": 0},
        ),
        (
            "doc_rag_1",
            "Embedding mengubah teks menjadi vektor numerik untuk pencarian semantik.",
            {"doc_id": "doc_rag", "chunk_index": 1},
        ),
    ]

    existing = set(collection.get(ids=[d[0] for d in docs])["ids"])
    missing = [d for d in docs if d[0] not in existing]
    if missing:
        texts_to_embed = [d[1] for d in missing]
        collection.add(
            ids=[d[0] for d in missing],
            documents=texts_to_embed,
            embeddings=embed_texts(texts_to_embed),
            metadatas=[d[2] for d in missing],
        )

    query = "Apa itu Retrieval-Augmented Generation?"
    retriever = RAGRetriever(collection)
    hits = retriever.retrieve(query, k=2)

    print(f"Query: {query}\n")
    for hit in hits:
        print(f"Score: {hit.score:.4f}")
        print(f"Dokumen: {hit.doc_id}, chunk: {hit.chunk_index}")
        print(f"{hit.text}\n")