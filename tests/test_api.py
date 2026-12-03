from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

client = TestClient(app)
AUTH_HEADERS = {"X-API-Key": settings.api_key}


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_unauthorized_request_blocked():
    response = client.post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"salom", "text/plain")},
    )
    assert response.status_code == 401


def test_upload_rejects_non_pdf():
    response = client.post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"salom", "text/plain")},
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 415
