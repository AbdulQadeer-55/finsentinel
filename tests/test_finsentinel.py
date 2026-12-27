import joblib
import pytest
from fastapi.testclient import TestClient

from finsentinel import api
from finsentinel.data import generate
from finsentinel.features import FEATURES, build_features
from finsentinel.train import time_split, train


@pytest.fixture(scope="module")
def bundle():
    return train(generate(12_000))


def test_features_do_not_include_the_label():
    x = build_features(generate(500))
    assert list(x.columns) == FEATURES
    assert not x.isna().any().any()


def test_split_is_chronological():
    tr, va, te = time_split(generate(2_000))
    assert tr["timestamp"].max() <= va["timestamp"].min()
    assert va["timestamp"].max() <= te["timestamp"].min()


def test_model_beats_chance(bundle):
    for result in bundle["results"].values():
        assert result["test"]["roc_auc"] > 0.75


@pytest.fixture
def client(bundle, tmp_path, monkeypatch):
    joblib.dump(bundle, tmp_path / "m.joblib")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.joblib"))
    api.load_model.cache_clear()
    yield TestClient(api.app)
    api.load_model.cache_clear()


NORMAL = {
    "timestamp": "2026-05-01T13:00:00",
    "amount": 25,
    "typical_amount": 30,
    "distance_km": 3,
    "transactions_last_hour": 0,
    "category": "grocery",
}


def test_api_ranks_suspicious_transaction_higher(client):
    odd = NORMAL | {"timestamp": "2026-05-01T02:00:00", "amount": 400, "distance_km": 600}
    normal, suspicious = client.post("/predict", json=[NORMAL, odd]).json()
    assert suspicious["fraud_score"] > normal["fraud_score"]
    assert suspicious["flagged"]


def test_api_rejects_bad_input(client):
    assert client.post("/predict", json=[NORMAL | {"amount": -5}]).status_code == 422
    assert client.post("/predict", json=[]).status_code == 422


def test_api_explains_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "none"))
    api.load_model.cache_clear()
    assert TestClient(api.app).get("/health").status_code == 503
