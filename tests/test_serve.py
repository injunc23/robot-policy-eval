import pytest
from fastapi.testclient import TestClient

from src.policy import ACTION_DIM, OBS_DIM
from src.serve import MAX_BATCH, app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("POLICY_DIR", raising=False)
    with TestClient(app) as c:
        yield c


def test_health_labels_the_stand_in(client):
    body = client.get("/health").json()
    assert body["policy"] == "stand-in" and body["obs_dim"] == OBS_DIM


def test_batch_matches_single(client):
    rows = [[0.1 * i] * OBS_DIM for i in range(3)]
    batch = client.post("/predict/batch", json={"observations": rows}).json()["actions"]
    single = client.post("/predict", json={"observation": rows[1]}).json()["action"]
    assert len(single) == ACTION_DIM and batch[1] == pytest.approx(single, abs=1e-5)


@pytest.mark.parametrize("observations", [[], [[0.0] * (OBS_DIM - 1)], [[0.0] * OBS_DIM] * (MAX_BATCH + 1)])
def test_bad_batches_are_rejected(client, observations):
    assert client.post("/predict/batch", json={"observations": observations}).status_code == 422


def test_non_finite_values_are_rejected(client):
    body = '{"observation": [' + ",".join(["NaN"] * OBS_DIM) + "]}"
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_metrics_count_both_endpoints(client):
    assert client.get("/metrics").json()["p50_ms"] is None
    client.post("/predict", json={"observation": [0.0] * OBS_DIM})
    client.post("/predict/batch", json={"observations": [[0.0] * OBS_DIM] * 4})
    m = client.get("/metrics").json()
    assert (m["requests"], m["observations"]) == (2, 5) and m["p95_ms"] > 0
