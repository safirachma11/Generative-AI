"""Exercise 2: Automated nightly evaluation job with SQLite loading and Slack webhook alert."""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()


def _load_judge_module():
    judge_path = Path(__file__).resolve().parent.parent / "20.4 LLM-as-Judge Evaluation.py"
    spec = importlib.util.spec_from_file_location("llm_judge_mod", judge_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {judge_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_sample_conversations(db_path: str, count: int = 50) -> None:
    """Create and seed conversations table if empty so the script can run standalone."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                context TEXT NOT NULL,
                answer TEXT NOT NULL,
                ground_truth TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        existing = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        if existing == 0:
            now = datetime.now(timezone.utc).isoformat()
            rows = [
                (
                    f"What is RAG topic #{i}?",
                    "RAG connects LLMs to external knowledge bases using embeddings and vector search.",
                    "RAG connects LLMs to external knowledge bases using vector search.",
                    "RAG connects LLMs to external knowledge bases.",
                    now,
                )
                for i in range(1, count + 1)
            ]
            conn.executemany(
                "INSERT INTO conversations (question, context, answer, ground_truth, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
    finally:
        conn.close()


def load_recent_pairs(db_path: str, limit: int = 50) -> list[dict[str, str]]:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT question, context, answer, ground_truth FROM conversations "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "question": r[0],
                "context": r[1],
                "answer": r[2],
                "ground_truth": r[3],
            }
            for r in rows
        ]
    finally:
        conn.close()


def send_slack_alert(summary: dict[str, Any], failing_metrics: dict[str, float]) -> None:
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    text = (
        f":warning: Nightly Eval Alert — metrics below 0.75: {failing_metrics} | "
        f"Full summary: {summary}"
    )
    if not webhook_url:
        print("[SLACK DRY-RUN]", text)
        return
    resp = httpx.post(webhook_url, json={"text": text}, timeout=10.0)
    resp.raise_for_status()


def run_nightly_eval(
    db_path: str = "data/nightly_eval.db",
    output_dir: str = "reports",
    limit: int = 50,
    threshold: float = 0.75,
    mock_scores: bool = False,
) -> Path:
    ensure_sample_conversations(db_path, count=limit)
    pairs = load_recent_pairs(db_path, limit=limit)

    if mock_scores:
        report = {
            "summary": {
                "faithfulness": 0.72,
                "answer_relevance": 0.88,
                "hallucination": 0.91,
                "n": len(pairs),
            },
            "results": [],
        }
    else:
        judge_mod = _load_judge_module()
        cases = [judge_mod.RAGEvalCase(**p) for p in pairs]
        report = judge_mod.run_eval_suite(cases)

    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"nightly_eval_{date_str}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    failing = {
        k: v
        for k, v in report["summary"].items()
        if k != "n" and isinstance(v, (int, float)) and v < threshold
    }
    if failing:
        send_slack_alert(report["summary"], failing)
    else:
        print(f"Nightly eval passed all thresholds (>={threshold}): {report['summary']}")
    return out_path


if __name__ == "__main__":
    # Use mock_scores=True for instant local verification without 150 LLM API calls
    saved = run_nightly_eval(limit=50, mock_scores=True)
    print("Saved nightly eval report to:", saved)
