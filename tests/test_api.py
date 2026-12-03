from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
def test_health_check():
    response = client.get("/health")
    assert response.json()["status"] == "healthy"

def test_upload_rejects_non_pdf():
    response = client.post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"salom", "text/plain")}
    )

    assert response.status_code == 415