# 20.6 Metrics Dashboard
# Run with: streamlit run "20.6 Metrics Dashboard.py"
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

import pandas as pd
import streamlit as st

st.set_page_config(page_title="GenAI Metrics", page_icon="📊", layout="wide")
st.title("📊 GenAI System Metrics")


@dataclass
class MetricsStore:
    latencies: deque = field(default_factory=lambda: deque(maxlen=500))
    token_costs: deque = field(default_factory=lambda: deque(maxlen=500))
    eval_scores: dict[str, list[float]] = field(
        default_factory=lambda: defaultdict(list)
    )
    request_count: int = 0
    error_count: int = 0


def _append_sample(store: MetricsStore, rng: random.Random, is_error: bool = False) -> None:
    store.request_count += 1
    if is_error:
        store.error_count += 1
    store.latencies.append(max(50.0, rng.gauss(450, 80)))
    store.token_costs.append(max(0.0001, rng.gauss(0.004, 0.001)))
    store.eval_scores["faithfulness"].append(
        min(1.0, max(0.0, rng.gauss(0.85, 0.08)))
    )
    store.eval_scores["answer_relevance"].append(
        min(1.0, max(0.0, rng.gauss(0.88, 0.06)))
    )
    store.eval_scores["hallucination"].append(
        min(1.0, max(0.0, rng.gauss(0.92, 0.05)))
    )


@st.cache_resource
def get_metrics() -> MetricsStore:
    store = MetricsStore()
    rng = random.Random(42)
    for idx in range(200):
        _append_sample(store, rng, is_error=(idx % 25 == 0))
    store.request_count = 1420
    store.error_count = 12
    return store


metrics = get_metrics()
sim_rng = random.Random(int(time.time()))

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
latencies = list(metrics.latencies)
costs = list(metrics.token_costs)

avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
avg_cost = (sum(costs) / len(costs)) if costs else 0.0
error_rate = metrics.error_count / max(metrics.request_count, 1)

k1.metric("Total Requests", f"{metrics.request_count:,}")
k2.metric("Error Rate", f"{error_rate:.1%}")
k3.metric("Avg Latency", f"{avg_latency:.0f}ms")
k4.metric("Avg Cost/Request", f"${avg_cost:.5f}")

st.divider()

# ── Latency distribution & Eval scores ────────────────────────────────────────
col_lat, col_eval = st.columns(2)

with col_lat:
    st.subheader("Latency Distribution (ms)")
    if latencies:
        sorted_lat = sorted(latencies)
        n = len(sorted_lat)
        p50 = sorted_lat[n // 2]
        p95 = sorted_lat[min(n - 1, int(n * 0.95))]
        p99 = sorted_lat[min(n - 1, int(n * 0.99))]
        st.write(
            f"P50: **{p50:.0f}ms** | "
            f"P95: **{p95:.0f}ms** | "
            f"P99: **{p99:.0f}ms**"
        )
        lat_df = (
            pd.DataFrame({"latency_ms": sorted_lat})
            .assign(bucket=lambda df: (df["latency_ms"] // 50) * 50)
            .groupby("bucket")
            .size()
        )
        st.bar_chart(lat_df)
    else:
        st.info("Belum ada data latency.")

with col_eval:
    st.subheader("Evaluation Scores (LLM-as-judge)")
    for metric_name, values in metrics.eval_scores.items():
        avg = (sum(values) / len(values)) if values else 0.0
        clamped = max(0.0, min(1.0, float(avg)))
        colour = "🟢" if clamped >= 0.8 else "🟡" if clamped >= 0.6 else "🔴"
        st.progress(clamped, text=f"{colour} {metric_name}: {clamped:.3f}")

st.divider()

# ── Cost over time ────────────────────────────────────────────────────────────
st.subheader("Cost per Request (rolling)")
if costs:
    cost_df = pd.DataFrame({"cost_usd": costs}).rolling(20).mean().dropna()
    st.line_chart(cost_df)
else:
    st.info("Belum ada data biaya.")

c_btn1, c_btn2 = st.columns([1, 1])
with c_btn1:
    if st.button("Simulate +10 requests"):
        for _ in range(10):
            _append_sample(metrics, sim_rng, is_error=(sim_rng.random() < 0.02))
        st.rerun()
with c_btn2:
    if st.button("Refresh metrics"):
        st.rerun()

st.caption(f"Last updated: {time.strftime('%H:%M:%S')}")