# 19.7 Background Tasks and Rate Limiting
# Diterapkan di proyek modular pada:
# - src/middleware/background.py (log_to_db)
# - src/middleware/rate_limit.py (RateLimiter & rate_limit_dep)
# - src/routers/chat.py (dipasang pada endpoint /v1/chat & /v1/chat/stream)
import asyncio
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request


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


class RateLimiter:
    """
    Token-bucket / sliding-window rate limiter keyed by API key or IP.
    Coroutine-safe with asyncio.Lock.
    """

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self._lock:
            now = time.time()
            window = now - 60.0
            self._buckets[key] = [t for t in self._buckets[key] if t > window]
            if len(self._buckets[key]) >= self.rpm:
                oldest = self._buckets[key][0]
                retry_in = round(60.0 - (now - oldest), 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={"Retry-After": str(retry_in)},
                )
            self._buckets[key].append(now)


demo_limiter = RateLimiter(requests_per_minute=2)
app = FastAPI()


async def rate_limit_dep(req: Request) -> str:
    key = req.headers.get("X-API-Key", "anon")
    await demo_limiter.check(key)
    return key


@app.post("/demo")
async def demo_endpoint(
    background_tasks: BackgroundTasks,
    api_key: str = Depends(rate_limit_dep),
) -> dict:
    background_tasks.add_task(
        log_to_db,
        "demo-session",
        "ping",
        "pong",
        5,
        12.3,
        "data/demo_19_7.db",
    )
    return {"status": "ok", "key": api_key}


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        for attempt in range(1, 4):
            r = client.post("/demo", headers={"X-API-Key": "user-1"})
            print(f"Attempt {attempt}: status={r.status_code}, body={r.json()}")
