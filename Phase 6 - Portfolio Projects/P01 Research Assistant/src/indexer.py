import os
from pathlib import Path
import chromadb
from dotenv import find_dotenv, load_dotenv
from openai import OpenAI
from src.ingestion import ingest_file

_PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(_PROJECT_DIR / ".env")
load_dotenv(find_dotenv(usecwd=True))

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
EMBED_MODEL = "openai/text-embedding-3-small"
CHROMA_DIR = str(_PROJECT_DIR / "data" / "chroma_db")


def get_openrouter_client() -> OpenAI:
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
    )


def embed_texts(texts: list[str], client: OpenAI) -> list[list[float]]:
    """Embed in batches of 100 via OpenRouter."""
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        embeddings.extend(e.embedding for e in sorted(resp.data, key=lambda x: x.index))
    return embeddings


class ResearchIndex:
    """Manages a persistent ChromaDB collection for the research assistant."""

    def __init__(self, persist_dir: str = CHROMA_DIR):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._chroma.get_or_create_collection(
            name="research_docs",
            metadata={"hnsw:space": "cosine"},
        )
        self._embed_client = get_openrouter_client()

    def indexed_sources(self) -> list[str]:
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        return sorted({m["source"] for m in results["metadatas"]})

    def is_indexed(self, filename: str) -> bool:
        return filename in self.indexed_sources()

    def add_file(
        self,
        path: str,
        chunk_size: int = 800,
        overlap: int = 100,
        source_name: str | None = None,
    ) -> int:
        chunks = ingest_file(
            path,
            chunk_size=chunk_size,
            overlap=overlap,
            source_name=source_name,
        )
        if not chunks:
            return 0

        existing_ids = set(self._collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c.doc_id not in existing_ids]
        if not new_chunks:
            return 0

        texts = [c.text for c in new_chunks]
        embeddings = embed_texts(texts, self._embed_client)
        ids = [c.doc_id for c in new_chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page or 0,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(new_chunks)

    def remove_file(self, filename: str) -> int:
        results = self._collection.get(
            where={"source": {"$eq": filename}},
            include=[],
        )
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
        return len(results["ids"])

    @property
    def total_chunks(self) -> int:
        return self._collection.count()
