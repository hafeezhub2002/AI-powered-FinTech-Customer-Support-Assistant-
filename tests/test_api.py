"""API tests for FastAPI endpoints using TestClient (no external Gemini call)."""

from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_reports_indexed_chunks():
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["indexed_chunks"] == 502


def test_empty_and_overlong_questions_handled():
    with TestClient(app) as client:
        empty = client.post("/api/chat", json={"question": "   ", "conversation_id": "test_1"})
        assert empty.status_code == 200
        assert empty.json()["status"] == "error"

        too_long = client.post("/api/chat", json={"question": "a" * 1200, "conversation_id": "test_1"})
        assert too_long.status_code == 200
        assert too_long.json()["status"] == "error"


def test_off_topic_question_refused_before_llm():
    with TestClient(app) as client:
        resp = client.post(
            "/api/chat",
            json={"question": "chocolate cake recipe and tomorrow weather in Paris", "conversation_id": "test_2"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "not_found"
        assert body["sources"] == []


def test_delete_conversation_resets_session():
    with TestClient(app) as client:
        client.post(
            "/api/chat",
            json={"question": "chocolate cake recipe and weather in Mars", "conversation_id": "reset_me"},
        )
        rst = client.delete("/api/conversations/reset_me")
        assert rst.status_code == 200
        assert rst.json()["status"] == "ok"
        assert rst.json()["cleared"] is True


def test_static_frontend_served_when_built():
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "FinBase Support Assistant" in resp.text
