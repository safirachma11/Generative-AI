"""Module 17 memory & state exercises (17.8).

Exercises 1-4 cover:
1. HybridMemory (WindowMemory + semantic/VectorMemory recall, top-3 + dedup)
2. Automatic entity extraction in a conversation loop
3. search_history(query: str) -> list[dict] using Python cosine similarity
4. MemoryManager for multi-user routing, history capping, and JSON export

Run this file directly to execute a dependency-free offline smoke test
with clear step-by-step output.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

_MODULE_DIR = Path(__file__).resolve().parent


def _load_symbol(filename: str, symbol: str) -> Any:
    path = _MODULE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required module file not found: {path}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, symbol)


WindowMemory = _load_symbol("17.2 Window Memory.py", "WindowMemory")
PersistentSession = _load_symbol(
    "17.5 Cross-Session Persistence with SQLite.py", "PersistentSession"
)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


# ---------------------------------------------------------------------------
# Exercise 1: HybridMemory (WindowMemory + semantic/VectorMemory recall)
# ---------------------------------------------------------------------------
class HybridMemory:
    """Combines recent WindowMemory with long-term semantic recall."""

    def __init__(
        self,
        max_turns: int = 4,
        embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        vector_memory: Any = None,
    ):
        self.window = WindowMemory(max_turns=max_turns)
        self._embed_fn = embed_fn
        self._vector_memory = vector_memory
        self._archive: list[dict[str, Any]] = []

    def add(self, role: str, content: str) -> None:
        self.window.add(role, content)
        if self._vector_memory is not None and hasattr(self._vector_memory, "add_turn"):
            self._vector_memory.add_turn(role, content)
        embedding = self._embed_fn([content])[0] if self._embed_fn else []
        self._archive.append(
            {
                "role": role,
                "content": content,
                "timestamp": time.time(),
                "embedding": embedding,
            }
        )

    def recall_relevant(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        if self._vector_memory is not None and hasattr(self._vector_memory, "recall"):
            recalled = self._vector_memory.recall(query, k=k)
            return [
                {
                    "role": item.get("role", ""),
                    "content": item.get("content", ""),
                    "relevance": item.get("relevance", 0.0),
                }
                for item in recalled[:k]
            ]

        if not self._archive or not self._embed_fn:
            return []

        q_emb = self._embed_fn([query])[0]
        scored = [
            (_cosine_similarity(q_emb, item["embedding"]), item)
            for item in self._archive
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {
                "role": item["role"],
                "content": item["content"],
                "relevance": round(score, 4),
            }
            for score, item in scored[:k]
        ]

    def build_messages(
        self,
        current_query: str,
        system_prompt: str = "You are a helpful AI assistant.",
        k: int = 3,
    ) -> list[dict[str, str]]:
        recent = self.window.get_messages()
        recent_keys = {(m["role"], m["content"]) for m in recent}

        deduped: list[dict[str, Any]] = []
        seen_keys = set(recent_keys)
        for item in self.recall_relevant(current_query, k=k):
            key = (item["role"], item["content"])
            if key not in seen_keys:
                seen_keys.add(key)
                deduped.append(item)

        effective_system = system_prompt
        if deduped:
            history_lines = "\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in deduped
            )
            effective_system += f"\n\nRelevant earlier context:\n{history_lines}"

        return [{"role": "system", "content": effective_system}, *recent]


# ---------------------------------------------------------------------------
# Exercise 2: Automatic entity extraction in conversation loop
# ---------------------------------------------------------------------------
def run_entity_aware_turn(
    user_message: str,
    assistant_reply: str,
    entity_memory: Any,
    base_system_prompt: str = "You are a helpful AI assistant.",
) -> str:
    """Extract entities after an exchange and inject context into next prompt."""
    exchange = f"USER: {user_message}\nASSISTANT: {assistant_reply}"
    entity_memory.extract_and_update(exchange, role="exchange")
    entity_context = entity_memory.get_relevant_context(exchange)
    if not entity_context:
        return base_system_prompt
    return f"{base_system_prompt}\n\n{entity_context}"


# ---------------------------------------------------------------------------
# Exercise 3: search_history using Python cosine similarity
# ---------------------------------------------------------------------------
def search_session_history(
    session: PersistentSession,
    query: str,
    embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    rows = session._conn.execute(
        """SELECT role, content, timestamp FROM messages
           WHERE session_id=?
           ORDER BY timestamp ASC, id ASC""",
        (session.session_id,),
    ).fetchall()
    if not rows:
        return []

    if embed_fn is None:
        embed_fn = _load_symbol(
            "17.6 Vector Memory - Searchable Long-Term History.py", "embed"
        )

    texts = [r[1] for r in rows]
    vectors = embed_fn([query, *texts])
    q_vec, doc_vecs = vectors[0], vectors[1:]

    scored = [
        {
            "role": role,
            "content": content,
            "timestamp": ts,
            "score": round(_cosine_similarity(q_vec, emb), 4),
        }
        for (role, content, ts), emb in zip(rows, doc_vecs)
    ]
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


class SearchablePersistentSession(PersistentSession):
    """PersistentSession subclass exposing search_history directly."""

    def search_history(
        self,
        query: str,
        embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        return search_session_history(self, query=query, embed_fn=embed_fn, top_k=top_k)


# ---------------------------------------------------------------------------
# Exercise 4: Multi-user MemoryManager
# ---------------------------------------------------------------------------
class MemoryManager:
    """Routes PersistentSession per user_id, caps history, and exports JSON."""

    def __init__(self, db_path: str, max_history_per_user: int = 50):
        self.db_path = db_path
        self.max_history_per_user = max_history_per_user
        self._sessions: dict[str, SearchablePersistentSession] = {}

    def get_session(self, user_id: str) -> SearchablePersistentSession:
        if user_id not in self._sessions:
            self._sessions[user_id] = SearchablePersistentSession(
                db_path=self.db_path,
                session_id=user_id,
                max_window=self.max_history_per_user,
            )
        return self._sessions[user_id]

    def add_message(self, user_id: str, role: str, content: str) -> None:
        session = self.get_session(user_id)
        session.add_message(role, content)
        self._enforce_limit(session)

    def _enforce_limit(self, session: SearchablePersistentSession) -> None:
        count = session.message_count()
        excess = count - self.max_history_per_user
        if excess <= 0:
            return
        session._conn.execute(
            """DELETE FROM messages WHERE id IN (
                   SELECT id FROM messages
                   WHERE session_id=?
                   ORDER BY id ASC
                   LIMIT ?
               )""",
            (session.session_id, excess),
        )
        session._conn.commit()

    def export_session(self, user_id: str) -> str:
        session = self.get_session(user_id)
        rows = session._conn.execute(
            """SELECT role, content, timestamp FROM messages
               WHERE session_id=?
               ORDER BY id ASC""",
            (user_id,),
        ).fetchall()
        payload = {
            "user_id": user_id,
            "summary": session.load_summary(),
            "entities": session.get_entities(),
            "messages": [
                {"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows
            ],
        }
        return json.dumps(payload, indent=2)

    def close_all(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()


# ---------------------------------------------------------------------------
# Offline deterministic smoke test with readable output
# ---------------------------------------------------------------------------
def _mock_embed(texts: list[str]) -> list[list[float]]:
    vocab = ["rag", "chroma", "pinecone", "chunk", "memory", "sqlite", "alice"]
    return [[float(text.lower().count(word)) for word in vocab] for text in texts]


class _FakeEntityMemory:
    def __init__(self) -> None:
        self.facts: dict[str, str] = {}

    def extract_and_update(self, text: str, role: str = "exchange") -> list[str]:
        if "alice" in text.lower():
            self.facts["Alice"] = "works on RAG with Chroma"
        return list(self.facts.keys())

    def get_relevant_context(self, text: str) -> str:
        if "alice" in text.lower() and "Alice" in self.facts:
            return f"Known context:\n  - Alice: {self.facts['Alice']}"
        return ""


def _smoke_test() -> None:
    print("=== Exercise 1: HybridMemory ===")
    hm = HybridMemory(max_turns=1, embed_fn=_mock_embed)
    hm.add("user", "We use Chroma for local RAG.")
    hm.add("assistant", "Chroma is great for prototyping.")
    hm.add("user", "What about SQLite memory?")
    hm.add("assistant", "SQLite persists sessions cleanly.")
    msgs = hm.build_messages("Tell me about Chroma RAG", k=3)
    assert msgs[0]["role"] == "system"
    assert "Relevant earlier context" in msgs[0]["content"]
    print("System prompt:\n" + msgs[0]["content"])
    print(f"Total built messages (system + window): {len(msgs)}\n")

    print("=== Exercise 2: Entity-Aware Turn Loop ===")
    fake_em = _FakeEntityMemory()
    next_sys = run_entity_aware_turn(
        "Hi, I'm Alice building RAG.",
        "Nice to meet you, Alice!",
        fake_em,
        base_system_prompt="Base prompt.",
    )
    assert "Alice" in next_sys
    print("Updated next system prompt:\n" + next_sys + "\n")

    print("=== Exercises 3 & 4: SearchablePersistentSession + MemoryManager ===")
    db_file = Path(tempfile.gettempdir()) / "module17_exercises_test.db"
    db_file.unlink(missing_ok=True)
    manager = MemoryManager(str(db_file), max_history_per_user=3)
    try:
        manager.add_message("alice", "user", "I like Chroma for RAG.")
        manager.add_message("alice", "assistant", "Noted!")
        manager.add_message("alice", "user", "Let's test SQLite memory.")
        manager.add_message("alice", "assistant", "SQLite is ready.")

        alice_session = manager.get_session("alice")
        assert alice_session.message_count() == 3
        print(f"Alice capped message count (max=3): {alice_session.message_count()}")

        hits = alice_session.search_history("SQLite memory", embed_fn=_mock_embed, top_k=3)
        assert len(hits) >= 1
        print("Top search_history hits for 'SQLite memory':")
        for idx, hit in enumerate(hits, start=1):
            print(f"  {idx}. [score={hit['score']}] ({hit['role']}) {hit['content']}")

        exported_json = manager.export_session("alice")
        exported = json.loads(exported_json)
        assert exported["user_id"] == "alice"
        assert len(exported["messages"]) == 3
        print("\nExported JSON preview:")
        print(exported_json[:450] + ("..." if len(exported_json) > 450 else ""))
    finally:
        manager.close_all()
        db_file.unlink(missing_ok=True)

    print("\nModule 17 exercises smoke test passed.")


if __name__ == "__main__":
    _smoke_test()