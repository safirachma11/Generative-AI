import os
from dataclasses import dataclass, field
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

openai_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float = 0.0
    metadata: dict = field(default_factory=dict)


def fixed_char_chunk(text: str, doc_id: str, chunk_size: int = 200) -> list[Chunk]:
    return [
        Chunk(text[i : i + chunk_size], doc_id, idx, 0.7)
        for idx, i in enumerate(range(0, len(text), chunk_size))
    ]


def sentence_chunk(text: str, doc_id: str) -> list[Chunk]:
    parts = [s.strip() for s in text.split(".") if s.strip()]
    return [Chunk(s, doc_id, idx, 0.7) for idx, s in enumerate(parts)]


def recursive_split(text: str, doc_id: str, chunk_size: int = 200) -> list[Chunk]:
    return fixed_char_chunk(text, doc_id, chunk_size=chunk_size)


class RAGPromptBuilder:
    def build(self, query: str, chunks: list[Chunk]) -> tuple[str, str]:
        system = (
            "You are a helpful assistant. Answer using ONLY the provided context. "
            'If the context is insufficient, say "I don\'t have enough information to answer that."'
        )
        context = "\n\n".join(
            f"[Source {i+1}: {c.doc_id}, chunk {c.chunk_index}]\n{c.text}"
            for i, c in enumerate(chunks)
        )
        user = f"Context:\n{context}\n---\nQuestion: {query}"
        return system, user


class DummyIndexer:
    def __init__(self):
        self.chunks: list[Chunk] = []

    def index_chunks(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)


class DummyRetriever:
    def __init__(self, indexer: DummyIndexer):
        self.indexer = indexer

    def retrieve(self, query: str, k: int = 3, metadata_filter: dict | None = None) -> list[Chunk]:
        return self.indexer.chunks[:k]


def retrieve_and_rerank(
    query: str,
    retriever: DummyRetriever,
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[Chunk]:
    candidates = retriever.retrieve(query, k=first_pass_k)
    return sorted(candidates, key=lambda c: c.score, reverse=True)[:final_k]


class RAGPipeline:
    """Complete RAG pipeline: index -> retrieve -> rerank -> generate."""

    def __init__(
        self,
        indexer: DummyIndexer,
        retriever: DummyRetriever,
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "openai/gpt-4o-mini",
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        system, user = self.prompt_builder.build(question, chunks)

        response = openai_client.chat.completions.create(
            model=model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "doc_id": c.doc_id,
                    "chunk_index": c.chunk_index,
                    "text": c.text,
                    "score": c.score,
                }
                for c in chunks
            ],
            "chunks_used": len(chunks),
        }


if __name__ == "__main__":
    indexer = DummyIndexer()
    retriever = DummyRetriever(indexer)
    pipeline = RAGPipeline(
        indexer=indexer,
        retriever=retriever,
        use_reranking=False,
        final_k=2,
    )

    pipeline.add_documents(
        texts=[
            "RAG combines document retrieval with text generation. "
            "It helps ground model responses in external sources."
        ],
        doc_ids=["rag_overview"],
        strategy="sentence",
    )

    output = pipeline.query("What does RAG combine?")
    print("Question:", output["question"])
    print("Chunks used:", output["chunks_used"])
    print("Answer:", output["answer"])
    print("Sources:", output["sources"])