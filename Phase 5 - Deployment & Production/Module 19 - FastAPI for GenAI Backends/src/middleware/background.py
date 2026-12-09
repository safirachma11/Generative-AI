# src/middleware/background.py (Section 19.7)
import sqlite3
import time
from pathlib import Path


def log_to_db(
    session_id: str,
    query: str,
    response: str,
    tokens: int,
    latency_ms: float,
    db_path: str = "data/interactions.db",
) -> None:
    """Write interaction log to SQLite. Runs in a thread pool, non-blocking."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS logs "
            "(session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)"
        )
        conn.execute(
            "INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, query, response[:500], tokens, latency_ms, time.time()),
        )
        conn.commit()
    finally:
        conn.close()
