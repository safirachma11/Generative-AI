# 20.7 Production Checklist
# Run this as part of your CI/CD pipeline before deploying
CHECKLIST = [
    # Security
    ("No hardcoded API keys", "Scan all .py files for 'sk-' and 'sk-ant-' patterns"),
    (
        "All secrets via environment variables",
        "Check os.environ usage, no direct string keys",
    ),
    (
        "API key validation on all endpoints",
        "Every route uses Depends(verify_api_key)",
    ),
    ("Rate limiting enabled", "RateLimiter attached to all public endpoints"),
    ("CORS origin whitelist set", "allow_origins is not ['*'] in production"),
    # Reliability
    ("Retry with exponential backoff", "LLM calls wrapped in retry decorator"),
    ("Timeout on all API calls", "httpx/openai client has timeout set"),
    ("Circuit breaker for external deps", "Check for tenacity or similar"),
    ("Health endpoint returns 200", "GET /health returns {status: 'ok'}"),
    ("Graceful shutdown in lifespan", "Resources closed in lifespan yield block"),
    # Observability
    ("Structured JSON logging", "All loggers use JSONFormatter"),
    ("Request tracing", "trace_id propagated through all log entries"),
    ("Metrics endpoint", "GET /metrics returns request counts and latencies"),
    ("Error rates alerted", "Alert if error rate > 1% in any 5-minute window"),
    # Evaluation
    ("Baseline eval scores recorded", "baselines/eval_baseline.json exists"),
    ("Regression tests in CI", "pytest tests/eval/ runs on every PR"),
    (
        "Hallucination check enabled",
        "eval_hallucination called on sampled responses",
    ),
    # Performance
    ("LLM clients are async", "Using AsyncOpenAI / AsyncAnthropic"),
    ("Embeddings cached", "Identical texts not re-embedded"),
    ("Vector DB indices built", "HNSW indices not rebuilt on every query"),
    ("Response streaming enabled", "StreamingResponse used for chat endpoints"),
]


def print_checklist() -> None:
    print("=" * 60)
    print("PRODUCTION READINESS CHECKLIST")
    print("=" * 60)
    for i, (item, detail) in enumerate(CHECKLIST, 1):
        print(f" [ ] {i:02d}. {item}")
        print(f"      -> {detail}")
    print("=" * 60)
    print(f" Total checks: {len(CHECKLIST)}")


if __name__ == "__main__":
    print_checklist()
