from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_does_not_require_a_key():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "openai/gpt-oss-120b" in response.json()["models"]


def test_stream_endpoint_requires_key():
    response = client.post(
        "/api/stream/extract-email",
        json={"model": "openai/gpt-oss-120b", "raw_email": "Subject: Hello\n\nThis is the body."},
    )
    assert response.status_code == 401
    assert "Groq API key" in response.json()["detail"]


def test_invalid_payload_is_rejected_before_streaming():
    response = client.post(
        "/api/stream/search-agent",
        headers={"X-Groq-API-Key": "test-key-not-secret-long-enough"},
        json={"model": "openai/gpt-oss-120b", "question": ""},
    )
    assert response.status_code == 422


def test_unknown_model_is_rejected_before_streaming():
    response = client.post(
        "/api/stream/search-agent",
        headers={"X-Groq-API-Key": "test-key-not-secret-long-enough"},
        json={"model": "bad/model", "question": "Current AI news"},
    )
    assert response.status_code == 422
