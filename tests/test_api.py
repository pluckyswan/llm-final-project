"""API tests with a fake predictor, so no model is loaded."""

import pytest
from fastapi.testclient import TestClient

import api


class FakePredictor:
    def __init__(self, ranked):
        self.ranked = ranked
        self.calls = []

    def predict(self, history, samples, temperature):
        self.calls.append((history, samples, temperature))
        return self.ranked


def make_client(ranked):
    fake = FakePredictor(ranked)
    app = api.create_app(predictor=fake, model_id="test-model", adapter="test-adapter")
    return TestClient(app), fake


BODY = {"history": [{"artist": "Pixies", "track": "Where Is My Mind?"}]}


def test_health_reports_model_and_adapter():
    client, _ = make_client([])
    with client:
        assert client.get("/health").json() == {
            "status": "ok",
            "model": "test-model",
            "adapter": "test-adapter",
        }


def test_predict_returns_ranked_guesses_with_shares():
    client, fake = make_client([("Pixies", 6), ("Deftones", 2)])
    with client:
        response = client.post("/predict", json={**BODY, "samples": 8, "temperature": 0.7})
    assert response.status_code == 200
    data = response.json()
    assert [g["artist"] for g in data["guesses"]] == ["Pixies", "Deftones"]
    assert data["guesses"][0] == {"artist": "Pixies", "votes": 6, "share": 0.75}
    assert data["answers_used"] == 8
    assert data["model"] == "test-model" and data["adapter"] == "test-adapter"
    # The predictor got (artist, track) pairs and the requested sampling settings.
    assert fake.calls == [([("Pixies", "Where Is My Mind?")], 8, 0.7)]


def test_predict_returns_at_most_five_guesses():
    ranked = [(f"Artist {i}", 1) for i in range(8)]
    client, _ = make_client(ranked)
    with client:
        data = client.post("/predict", json=BODY).json()
    assert len(data["guesses"]) == 5


def test_predict_uses_documented_defaults():
    client, fake = make_client([("Pixies", 1)])
    with client:
        client.post("/predict", json=BODY)
    assert fake.calls[0][1:] == (8, 0.7)


@pytest.mark.parametrize(
    "body",
    [
        {"history": []},
        {"history": [{"artist": "", "track": "x"}]},
        {**BODY, "temperature": 3.0},
        {**BODY, "samples": 0},
        {},
    ],
)
def test_predict_rejects_invalid_requests(body):
    client, fake = make_client([("Pixies", 1)])
    with client:
        assert client.post("/predict", json=body).status_code == 422
    assert fake.calls == []


def test_predict_returns_502_when_the_model_gives_no_usable_answer():
    client, _ = make_client([])
    with client:
        response = client.post("/predict", json=BODY)
    assert response.status_code == 502
    assert "no usable answer" in response.json()["detail"]
