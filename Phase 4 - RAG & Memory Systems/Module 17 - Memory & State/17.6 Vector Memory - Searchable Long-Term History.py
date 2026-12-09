from __future__ import annotations

import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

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

DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    target_model = model or os.environ.get("OPENROUTER_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    resp = openrouter_client.embeddings.create(
        model=target_model,
        input=texts,
    )
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


class VectorMemory:
    """
    Stores all conversation turns as embeddings.
    At query time, retrieves only the most semantically relevant past turns.
    Scales to thousands of turns without cost proportional to history length.
    """

    def __init__(
        self,
        session_id: str,
        persist_dir: str | None = None,
    ):
        self.session_id = session_id
        target_dir = persist_dir or str(Path(tempfile.gettempdir()) / "vector_memory")
        self._client = chromadb.PersistentClient(path=target_dir)
        self._collection = self._client.get_or_create_collection(
            name=f"memory_{session_id.replace('-', '_')}",
            metadata={"hnsw:space": "cosine"},
        )

    def add_turn(self, role: str, content: str) -> None:
        """Embed and store a single message turn."""
        embedding = embed([content])[0]
        self._collection.add(
            ids=[str(uuid.uuid4())],
            documents=[content],
            embeddings=[embedding],
            metadatas=[
                {
                    "role": role,
                    "session": self.session_id,
                    "timestamp": time.time(),
                }
            ],
        )

    def add_turns_batch(self, turns: list[tuple[str, str]]) -> None:
        """Embed and store multiple turns in one embedding request."""
        if not turns:
            return
        contents = [content for _, content in turns]
        embeddings = embed(contents)
        now = time.time()
        self._collection.add(
            ids=[str(uuid.uuid4()) for _ in turns],
            documents=contents,
            embeddings=embeddings,
            metadatas=[
                {
                    "role": role,
                    "session": self.session_id,
                    "timestamp": now + idx * 0.001,
                }
                for idx, (role, _) in enumerate(turns)
            ],
        )

    def recall(
        self,
        query: str,
        k: int = 5,
        role_filter: Optional[str] = None,
    ) -> list[dict]:
        """Return the k most relevant past turns for a query."""
        total = self._collection.count()
        if total == 0:
            return []

        q_embedding = embed([query])[0]
        kwargs: dict[str, Any] = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if role_filter:
            kwargs["where"] = {"role": role_filter}

        results = self._collection.query(**kwargs)
        docs = results.get("documents") or [[]]
        metas = results.get("metadatas") or [[]]
        dists = results.get("distances") or [[]]

        return [
            {
                "content": doc,
                "role": (meta or {}).get("role", ""),
                "timestamp": (meta or {}).get("timestamp", 0.0),
                "relevance": round(1.0 - float(dist) / 2.0, 4),
            }
            for doc, meta, dist in zip(docs[0], metas[0], dists[0])
        ]

    def get_relevant_context(self, current_query: str, k: int = 4) -> str:
        """Format recalled memories as a context string for the LLM."""
        memories = self.recall(current_query, k=k)
        if not memories:
            return ""
        memories.sort(key=lambda m: m["timestamp"])
        lines = ["Relevant conversation history:"]
        for m in memories:
            lines.append(f"{str(m['role']).upper()}: {str(m['content'])[:120]}")
        return "\n".join(lines)

    @property
    def size(self) -> int:
        return self._collection.count()

    def close(self) -> None:
        self._collection = None
        self._client = None


if __name__ == "__main__":
    test_dir = str(Path(tempfile.gettempdir()) / "vec_memory_test")
    shutil.rmtree(test_dir, ignore_errors=True)

    vm = VectorMemory("session_test_001", persist_dir=test_dir)
    turns = [
        ("user", "I'm building a RAG system. What vector database should I use?"),
        ("assistant", "For development, start with ChromaDB. For production, consider Pinecone or Weaviate."),
        ("user", "What embedding model do you recommend?"),
        ("assistant", "text-embedding-3-small from OpenAI is a great balance of quality and cost."),
        ("user", "How should I chunk my documents?"),
        ("assistant", "Use RecursiveCharacterTextSplitter with chunk_size=512 and overlap=64 for most cases."),
        ("user", "What LLM should I use for generation?"),
        ("assistant", "Claude Sonnet 4.5 or GPT-4o are both excellent for RAG generation tasks."),
        ("user", "I'm worried about hallucination."),
        ("assistant", "Add a faithfulness score check after generation using LLM-as-judge."),
    ]

    try:
        for role, content in turns:
            vm.add_turn(role, content)
            time.sleep(0.15)

        print(f"Stored {vm.size} turns\n")
        new_query = "Remind me what you said about vector databases?"
        context = vm.get_relevant_context(new_query, k=3)
        print(context)
    except Exception as exc:
        print(f"Terjadi error ({type(exc).__name__}): {exc}")
    finally:
        vm.close()
        del vm
        shutil.rmtree(test_dir, ignore_errors=True)