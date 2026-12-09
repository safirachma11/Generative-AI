# 19.9 Running and Testing
# Diterapkan di proyek modular pada: tests/test_chat.py
#
# Perintah menjalankan server:
#   Development: uvicorn src.main:app --reload --port 8000
#   Production : uvicorn src.main:app --host 0.0.0.0 --port 8000 --workers 4
#   Unit test  : pytest tests/ -v
#
# Uji streaming SSE dengan curl:
#   curl -X POST http://localhost:8000/v1/chat/stream \
#     -H "Content-Type: application/json" \
#     -H "X-API-Key: dev-key-123" \
#     -d '{"messages": [{"role": "user", "content": "Count to 5 slowly."}], "stream": true}' \
#     --no-buffer
from fastapi.testclient import TestClient

from src.main import app


def run_smoke_tests() -> None:
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] in ("ok", "degraded")

        r_no_auth = client.post(
            "/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]}
        )
        assert r_no_auth.status_code in (401, 403)

        r_bad_model = client.post(
            "/v1/chat",
            headers={"X-API-Key": "dev-key-123"},
            json={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-9000"},
        )
        assert r_bad_model.status_code == 422

        print("All 19.9 smoke tests passed!")


if __name__ == "__main__":
    run_smoke_tests()
