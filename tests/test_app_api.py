import pytest

from src.config import project_path

pytestmark = pytest.mark.skipif(not project_path("models/claimcheck_model.joblib").exists(),
                                reason="run `python -m src.pipeline` first")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_probability_and_explanation(client):
    r = client.post("/predict", json={"statement": "Says the governor cut school funding by 50 percent.",
                                      "subjects": "education", "context": "a tv ad"})
    body = r.json()
    assert r.status_code == 200
    assert 0 <= body["p_likely_false"] <= 1
    assert body["priority"].split(" ")[0] in {"HIGH", "MEDIUM", "LOW"}
    assert len(body["explanation"]) > 0


def test_input_validation(client):
    assert client.post("/predict", json={"statement": "short"}).status_code == 422


def test_triage_ranks_descending(client):
    claims = [{"statement": f"Claim number {i} says taxes rose by {i * 10} percent."} for i in range(5)]
    ranked = client.post("/triage", json={"claims": claims}).json()["ranked"]
    ps = [r["p_likely_false"] for r in ranked]
    assert ps == sorted(ps, reverse=True) and len(ps) == 5
