# tests/test_chat.py (Section 19.9)
# Run with: pytest tests/ -v
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from src.main import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] in ("ok", "degraded")
        assert "X-Process-Time-Ms" in response.headers


def test_chat_missing_auth():
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]}
        )
        assert response.status_code in (401, 403)


def test_chat_invalid_model():
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat",
            headers={"X-API-Key": "dev-key-123"},
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "model": "gpt-9000",
            },
        )
        assert response.status_code == 422


def test_chat_success_mocked():
    with TestClient(app) as client:
        mock_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hello!"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )
        app.state.openrouter.chat.completions.create = AsyncMock(return_value=mock_resp)

        response = client.post(
            "/v1/chat",
            headers={"X-API-Key": "dev-key-123"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "Hello!"
        assert data["input_tokens"] == 10
        assert data["output_tokens"] == 5
