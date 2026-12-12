"""Tes FastAPI endpoints: /health, /predict, /retrain."""
from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from config.settings import FALLBACK_MODEL_VERSION, MIN_HISTORY_ROWS
from src.adapters.csv_adapter import CSVAdapter
from src.api import create_app
from src.predict import Predictor
from tests.conftest import make_rows


def test_health_and_predict_from_adapter(tmp_path):
    app = create_app(adapter=CSVAdapter(), predictor=Predictor(models_dir=tmp_path / "models"))
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["data_source"] == "csv"
    assert body["model_version"] == FALLBACK_MODEL_VERSION
    assert body["model_loaded"] is False
    assert body["last_prediction_at"] is None

    # POST /predict tanpa body -> ambil histori dari DataAdapter
    p = client.post("/predict")
    assert p.status_code == 200
    pdata = p.json()
    assert pdata["model_version"] == FALLBACK_MODEL_VERSION
    assert pdata["target_time"] == "2026-12-01T00:00:00+07:00"

    # /health sekarang memantulkan waktu prediksi terakhir
    h2 = client.get("/health").json()
    assert h2["last_prediction_at"] == pdata["predicted_at"]


def test_predict_with_body_validation(tmp_path):
    app = create_app(adapter=CSVAdapter(), predictor=Predictor(models_dir=tmp_path / "models"))
    client = TestClient(app)

    # < 25 baris -> 422
    too_short = client.post("/predict", json={"history": make_rows(MIN_HISTORY_ROWS - 1)})
    assert too_short.status_code == 422

    # >= 25 baris tanpa aerator_status -> 200
    ok = client.post("/predict", json={"history": make_rows(MIN_HISTORY_ROWS, with_aerator=False)})
    assert ok.status_code == 200
    assert ok.json()["water_quality"] in {"Optimal", "Waspada", "Kritis"}

    # history kosong -> ambil dari DataAdapter
    empty_list = client.post("/predict", json={"history": []})
    assert empty_list.status_code == 200


def test_retrain_auth_and_background_reload(monkeypatch, tmp_path):
    # Pakai 200 baris & 1 kandidat cepat per keluarga agar test retrain cepat (<5s)
    # namun tetap menjalankan TimeSeriesSplit, atomic save_bundles, dan reload() sungguhan.
    import src.train as train_mod

    monkeypatch.setattr(
        train_mod,
        "PARAM_GRIDS",
        {
            "xgboost": [{"max_depth": 3, "learning_rate": 0.1, "n_estimators": 20}],
            "random_forest": [{"max_depth": 4, "min_samples_leaf": 1}],
            "ridge": [{"alpha": 1.0}],
            "naive_persistence": [{}],
        },
    )
    small_csv = tmp_path / "train_200.csv"
    pd.DataFrame(make_rows(200)).to_csv(small_csv, index=False)
    adapter = CSVAdapter(csv_path=small_csv)
    mdir = tmp_path / "models"
    app = create_app(adapter=adapter, predictor=Predictor(models_dir=mdir))
    client = TestClient(app)

    # Tanpa header -> 401
    assert client.post("/retrain").status_code == 401
    # Key salah -> 401
    assert client.post("/retrain", headers={"X-API-Key": "wrong"}).status_code == 401
    # Env key kosong -> 503
    monkeypatch.delenv("RETRAIN_API_KEY", raising=False)
    assert client.post("/retrain", headers={"X-API-Key": "test-key"}).status_code == 503

    # Key benar -> 202, TestClient mengeksekusi BackgroundTasks sebelum return response
    monkeypatch.setenv("RETRAIN_API_KEY", "test-key")
    res = client.post("/retrain", headers={"X-API-Key": "test-key"})
    assert res.status_code == 202
    assert res.json()["status"] == "accepted"

    h = client.get("/health").json()
    assert h["model_loaded"] is True
    assert h["retrain_status"] == "succeeded"
    assert h["model_version"].startswith("v1.0-dummy-")
    assert (mdir / "metrics.json").is_file()

    # Prediksi berikutnya memakai model terlatih baru (bukan fallback)
    p = client.post("/predict").json()
    assert p["model_version"] == h["model_version"]
