from fastapi.testclient import TestClient

from autotab.api import app

client = TestClient(app)

def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict():
    rows = [
        {"distance": 5, "passengers": 2, "date": "2024-03-01 14:00"},
        {"distance": 10, "passengers": 1, "date": "2024-03-02 09:00"}
    ]

    response = client.post("/predict", json=rows)

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
    