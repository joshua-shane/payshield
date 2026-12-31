"""API tests: /health, /predict happy path, validation, streaming state."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from src import config
from src.api.main import create_app


@pytest.fixture()
def client(tmp_path) -> TestClient:
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 3, (400, len(config.FEATURES))).astype(np.float32)
    y = (X[:, 0] + X[:, 1] + X[:, 2] > 6).astype(int)
    model = XGBClassifier(n_estimators=30, max_depth=3, eval_metric="logloss", random_state=0).fit(X, y)
    joblib.dump({"model": model, "features": config.FEATURES}, tmp_path / "best.joblib")
    return TestClient(create_app(tmp_path))


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_returns_decision_and_reasons(client: TestClient) -> None:
    r = client.post(
        "/predict",
        json={"step": 3, "type": "CASH-OUT", "amount": 9_999_999, "nameOrig": "A1",
              "oldbalanceOrg": 0, "oldbalanceDest": 0},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in {"ALLOW", "REVIEW", "BLOCK"}
    assert 0 <= body["score"] <= 1
    assert set(body["features"]) == set(config.FEATURES)
    if body["decision"] != "ALLOW":
        assert body["reasons"] and "text" in body["reasons"][0]


def test_streaming_state_updates(client: TestClient) -> None:
    payload = {"step": 10, "type": "TRANSFER", "amount": 500, "nameOrig": "B7",
               "oldbalanceOrg": 1000, "oldbalanceDest": 10}
    first = client.post("/predict", json=payload).json()
    second = client.post("/predict", json={**payload, "step": 11}).json()
    assert first["features"]["velocity_1h"] == 0.0
    assert second["features"]["velocity_1h"] == 1.0  # remembers the sender


def test_validation(client: TestClient) -> None:
    bad = {"step": 1, "type": "WIRE", "amount": -5, "nameOrig": "A", "oldbalanceOrg": 0, "oldbalanceDest": 0}
    assert client.post("/predict", json=bad).status_code == 422
