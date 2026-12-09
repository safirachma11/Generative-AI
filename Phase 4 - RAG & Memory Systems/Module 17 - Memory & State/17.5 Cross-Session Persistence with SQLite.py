import json
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class PersistentSession:
    """
    SQLite-backed memory store for cross-session persistence.
    Stores message history, entity facts, and session summaries.
    """

    db_path: str
    session_id: str
    max_window: int = 20

    def __post_init__(self):
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS entities (
                session_id TEXT NOT NULL,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                attributes TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (session_id, name)
            );
            CREATE TABLE IF NOT EXISTS summaries (
                session_id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages (session_id, timestamp);
            """
        )
        self._conn.commit()

    # ── Messages ──────────────────────────────────────────────────────────────
    def add_message(self, role: str, content: str) -> None:
        self._conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (self.session_id, role, content, time.time()),
        )
        self._conn.commit()

    def get_recent_messages(self, n: Optional[int] = None) -> list[dict]:
        limit = n or self.max_window
        rows = self._conn.execute(
            """SELECT role, content FROM messages
               WHERE session_id=?
               ORDER BY timestamp DESC LIMIT ?""",
            (self.session_id, limit),
        ).fetchall()
        return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

    def message_count(self) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id=?",
            (self.session_id,),
        ).fetchone()[0]

    # ── Entities ──────────────────────────────────────────────────────────────
    def upsert_entity(self, name: str, entity_type: str, attributes: dict) -> None:
        existing = self._conn.execute(
            "SELECT attributes FROM entities WHERE session_id=? AND name=?",
            (self.session_id, name),
        ).fetchone()
        if existing:
            merged = json.loads(existing[0])
            merged.update(attributes)
        else:
            merged = attributes

        self._conn.execute(
            """INSERT OR REPLACE INTO entities
               (session_id, name, type, attributes, updated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (self.session_id, name, entity_type, json.dumps(merged), time.time()),
        )
        self._conn.commit()

    def get_entities(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT name, type, attributes FROM entities WHERE session_id=?",
            (self.session_id,),
        ).fetchall()
        return [
            {"name": r[0], "type": r[1], "attributes": json.loads(r[2])}
            for r in rows
        ]

    # ── Summary ───────────────────────────────────────────────────────────────
    def save_summary(self, summary: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO summaries (session_id, content, updated_at) VALUES (?, ?, ?)",
            (self.session_id, summary, time.time()),
        )
        self._conn.commit()

    def load_summary(self) -> Optional[str]:
        row = self._conn.execute(
            "SELECT content FROM summaries WHERE session_id=?",
            (self.session_id,),
        ).fetchone()
        return row[0] if row else None

    def close(self) -> None:
        self._conn.close()


if __name__ == "__main__":
    db_file = Path(tempfile.gettempdir()) / "session_memory.db"
    db_path = str(db_file)

    # Session 1 - first conversation
    s1 = PersistentSession(db_path, session_id="user_alice_001")
    s1.add_message("user", "I'm building a RAG pipeline with LangChain.")
    s1.add_message("assistant", "Great! What vector database are you planning to use?")
    s1.add_message(
        "user",
        "Probably ChromaDB for local development and Pinecone for production.",
    )
    s1.upsert_entity("Alice", "PERSON", {"project": "RAG pipeline", "stack": "LangChain"})
    s1.upsert_entity("ChromaDB", "PRODUCT", {"use_case": "local dev vector db"})
    s1.save_summary(
        "Alice is building a RAG pipeline using LangChain, ChromaDB locally, and Pinecone for production."
    )
    s1.close()

    # Session 2 - resumed later (simulates a new process)
    s2 = PersistentSession(db_path, session_id="user_alice_001")
    print(f"Messages from previous session: {s2.message_count()}")
    print(f"Summary: {s2.load_summary()}")
    print(f"Entities: {s2.get_entities()}")
    recent = s2.get_recent_messages(n=4)
    print(f"Recent messages: {len(recent)}")
    s2.close()
    db_file.unlink(missing_ok=True)
