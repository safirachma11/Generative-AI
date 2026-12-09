"""Exercise 4: Cost attribution system with SQLite and FastAPI analytics endpoints."""

from __future__ import annotations

import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, Query, Request

# Pricing per 1M tokens in USD
MODEL_PRICING_PER_1M = {
    "nvidia/nemotron-3.5-lightning:free": {"input": 0.0, "output": 0.0},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5": {"input": 0.80, "output": 4.00},
}


def compute_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING_PER_1M.get(model, {"input": 1.0, "output": 3.0})
    return (
        input_tokens * pricing["input"] + output_tokens * pricing["output"]
    ) / 1_000_000


class CostAttributionStore:
    def __init__(self, db_path: str = "data/cost_attribution.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                day TEXT NOT NULL,
                ts REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_usage_session ON llm_usage (session_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_usage_day ON llm_usage (day)"
        )
        self._conn.commit()

    def record_call(
        self,
        session_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        ts: float | None = None,
    ) -> float:
        timestamp = ts if ts is not None else time.time()
        day = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
        cost = compute_cost_usd(model, input_tokens, output_tokens)
        self._conn.execute(
            "INSERT INTO llm_usage (session_id, model, input_tokens, output_tokens, cost_usd, day, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session_id, model, input_tokens, output_tokens, cost, day, timestamp),
        )
        self._conn.commit()
        return cost

    def get_session_cost(self, session_id: str) -> dict:
        row = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), "
            "COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cost_usd), 0.0) "
            "FROM llm_usage WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return {
            "session_id": session_id,
            "calls": row[0],
            "input_tokens": row[1],
            "output_tokens": row[2],
            "total_cost_usd": round(row[3], 6),
        }

    def get_daily_costs(self, days: int = 30) -> list[dict]:
        cutoff_day = (
            datetime.now(timezone.utc) - timedelta(days=days)
        ).strftime("%Y-%m-%d")
        rows = self._conn.execute(
            "SELECT day, COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(cost_usd) "
            "FROM llm_usage WHERE day >= ? GROUP BY day ORDER BY day ASC",
            (cutoff_day,),
        ).fetchall()
        return [
            {
                "day": r[0],
                "calls": r[1],
                "input_tokens": r[2],
                "output_tokens": r[3],
                "total_cost_usd": round(r[4], 6),
            }
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.cost_store = CostAttributionStore()
    yield
    app.state.cost_store.close()


app = FastAPI(title="Cost Attribution API", lifespan=lifespan)


@app.get("/analytics/cost")
async def get_session_cost(
    req: Request,
    session_id: str = Query(..., min_length=1),
) -> dict:
    return req.app.state.cost_store.get_session_cost(session_id)


@app.get("/analytics/cost/daily")
async def get_daily_cost(req: Request) -> dict:
    return {"days": 30, "daily_totals": req.app.state.cost_store.get_daily_costs(30)}


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        store: CostAttributionStore = app.state.cost_store
        store.record_call("sess_abc", "gpt-4o", 1200, 400)
        store.record_call("sess_abc", "claude-sonnet-4-5", 800, 300)
        print("Session cost:", client.get("/analytics/cost?session_id=sess_abc").json())
        print("Daily cost:", client.get("/analytics/cost/daily").json())
