"""Exercise 3: HallucinationMonitor with 10% sampling, SQLite store, and 7-day rolling endpoint."""

from __future__ import annotations

import importlib.util
import random
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request


def _load_judge_module():
    judge_path = Path(__file__).resolve().parent.parent / "20.4 LLM-as-Judge Evaluation.py"
    spec = importlib.util.spec_from_file_location("llm_judge_mod", judge_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {judge_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HallucinationMonitor:
    def __init__(
        self,
        db_path: str = "data/hallucination_monitor.db",
        sample_rate: float = 0.10,
        seed: Optional[int] = None,
    ) -> None:
        self.db_path = db_path
        self.sample_rate = sample_rate
        self._rng = random.Random(seed)
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hallucination_checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                score REAL NOT NULL,
                hallucinated INTEGER NOT NULL,
                reasoning TEXT NOT NULL,
                ts REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def maybe_evaluate(
        self,
        answer: str,
        context: str,
        eval_fn=None,
    ) -> Optional[dict]:
        """Sample responses at `sample_rate` and store hallucination check results."""
        if self._rng.random() >= self.sample_rate:
            return None

        if eval_fn is None:
            judge_mod = _load_judge_module()
            res = judge_mod.eval_hallucination(answer, context)
            score = res.score
            reasoning = res.reasoning
        else:
            res = eval_fn(answer, context)
            score = float(res["score"])
            reasoning = str(res.get("reasoning", ""))

        hallucinated = 1 if score < 0.7 else 0
        self._conn.execute(
            "INSERT INTO hallucination_checks (score, hallucinated, reasoning, ts) "
            "VALUES (?, ?, ?, ?)",
            (score, hallucinated, reasoning, time.time()),
        )
        self._conn.commit()
        return {"score": score, "hallucinated": bool(hallucinated), "reasoning": reasoning}

    def rolling_rate(self, days: int = 7) -> dict:
        cutoff = time.time() - days * 86400
        rows = self._conn.execute(
            "SELECT score, hallucinated FROM hallucination_checks WHERE ts >= ?",
            (cutoff,),
        ).fetchall()
        total = len(rows)
        if total == 0:
            return {
                "window_days": days,
                "samples_evaluated": 0,
                "hallucination_rate": 0.0,
                "avg_score": 1.0,
            }
        hallucinated_count = sum(r[1] for r in rows)
        avg_score = sum(r[0] for r in rows) / total
        return {
            "window_days": days,
            "samples_evaluated": total,
            "hallucination_rate": round(hallucinated_count / total, 4),
            "avg_score": round(avg_score, 4),
        }

    def close(self) -> None:
        self._conn.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.monitor = HallucinationMonitor()
    yield
    app.state.monitor.close()


app = FastAPI(title="Hallucination Monitor API", lifespan=lifespan)


@app.get("/monitoring/hallucination-rate")
async def get_hallucination_rate(req: Request) -> dict:
    return req.app.state.monitor.rolling_rate(days=7)


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    mon = HallucinationMonitor(":memory:", sample_rate=1.0, seed=42)
    mon.maybe_evaluate(
        "Python was created in 1991.",
        "Python was created by Guido van Rossum in 1991.",
        eval_fn=lambda a, c: {"score": 1.0, "reasoning": "Supported by context."},
    )
    mon.maybe_evaluate(
        "Python was created on Mars.",
        "Python was created by Guido van Rossum in 1991.",
        eval_fn=lambda a, c: {"score": 0.0, "reasoning": "Contradicts context."},
    )
    print("Rolling 7-day stats:", mon.rolling_rate(days=7))
    mon.close()

    with TestClient(app) as client:
        print("Endpoint response:", client.get("/monitoring/hallucination-rate").json())
