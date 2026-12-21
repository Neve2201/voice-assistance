"""API integration tests using FastAPI TestClient."""

from fastapi.testclient import TestClient

from app.database.database import init_db
from app.main import app

init_db()
client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "device" in data


def test_text_support_and_history_flow():
    session_id = "test-session-001"
    client.delete(f"/api/v1/support/history/{session_id}")

    resp = client.post(
        "/api/v1/support/text",
        json={"session_id": session_id, "text": "What is your return policy?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_language"] == "en"
    assert data["intent"] == "return_policy"
    assert len(data["answer_text"]) > 10

    hist = client.get(f"/api/v1/support/history/{session_id}")
    assert hist.status_code == 200
    assert len(hist.json()["messages"]) == 2

    reset = client.delete(f"/api/v1/support/history/{session_id}")
    assert reset.status_code == 200
    assert reset.json()["reset"] is True


def test_voice_endpoint_rejects_invalid_format():
    resp = client.post(
        "/api/v1/support/voice",
        data={"session_id": "test-voice-001"},
        files={"audio": ("bad.exe", b"1234", "application/octet-stream")},
    )
    assert resp.status_code == 400
