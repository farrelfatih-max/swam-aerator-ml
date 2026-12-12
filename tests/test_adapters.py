"""Tes unit adapter (CSV + SQLite untuk logika yang TIDAK bergantung dialek).

Perilaku khusus PostgreSQL (ON CONFLICT, TIMESTAMPTZ, JSONB) diuji terpisah di
tests/test_postgres_integration.py (marker ``postgres``).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from src.adapters import get_adapter
from src.adapters.csv_adapter import CSVAdapter
from src.adapters.db_schema import metadata, sensor_logs
from src.adapters.firebase_sync import FirebaseSync
from src.adapters.postgres_adapter import PostgresAdapter
from tests.conftest import make_rows

PAYLOAD = {
    "predicted_at": "2026-11-30T23:01:00+07:00",
    "target_time": "2026-12-01T00:00:00+07:00",
    "predictions": {"do_level": 4.65, "ph_level": 7.35, "temperature": 28.4},
    "water_quality": "Waspada",
    "alerts": ["DO diprediksi turun ke zona Waspada (4.65 mg/L)"],
    "model_version": "v1.0-test",
}


def sqlite_engine():
    return sa.create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}, future=True
    )


def insert_rows(engine, rows):
    with engine.begin() as conn:
        conn.execute(sensor_logs.insert(), [
            {**r, "recorded_at": pd.Timestamp(r["recorded_at"]).to_pydatetime()} for r in rows
        ])


# ----------------------------------------------------------------- factory
def test_factory_selects_adapter(monkeypatch):
    assert isinstance(get_adapter(), CSVAdapter)
    monkeypatch.setenv("DATA_SOURCE", "postgres")
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    assert isinstance(get_adapter(), PostgresAdapter)
    with pytest.raises(ValueError):
        get_adapter("mysql")


# --------------------------------------------------------------------- CSV
def test_csv_adapter_reads_last_n_sorted(dummy_df):
    adapter = CSVAdapter()
    raw = adapter.fetch_raw(48)
    assert len(raw) == 48
    assert raw["recorded_at"].iloc[-1] == dummy_df["recorded_at"].iloc[-1]
    hist = adapter.get_history(48)
    assert len(hist) == 48
    assert str(hist.index.tz) == "Asia/Jakarta"
    assert hist.index.is_monotonic_increasing
    assert set(hist.columns) == {"do_level", "ph_level", "temperature", "aerator_status"}


def test_csv_adapter_without_aerator_column(tmp_path):
    path = tmp_path / "no_aer.csv"
    pd.DataFrame(make_rows(30, with_aerator=False)).to_csv(path, index=False)
    hist = CSVAdapter(csv_path=path).get_history(None)
    assert len(hist) == 30
    assert hist["aerator_status"].isna().all()


def test_csv_adapter_unsorted_input_is_sorted(tmp_path):
    rows = make_rows(30)
    path = tmp_path / "shuffled.csv"
    pd.DataFrame(rows).sample(frac=1, random_state=1).to_csv(path, index=False)
    raw = CSVAdapter(csv_path=path).fetch_raw(5)
    assert raw["recorded_at"].tolist() == [r["recorded_at"] for r in rows[-5:]]


def test_csv_prediction_upsert_by_target_time():
    adapter = CSVAdapter()
    adapter.save_prediction(PAYLOAD)
    updated = {**PAYLOAD, "predicted_at": "2026-11-30T23:03:00+07:00",
               "predictions": {**PAYLOAD["predictions"], "do_level": 4.9}}
    adapter.save_prediction(updated)
    df = pd.read_csv(adapter.predictions_path)
    assert len(df) == 1
    latest = adapter.get_latest_prediction()
    assert latest["predictions"]["do_level"] == 4.9
    assert latest["alerts"] == PAYLOAD["alerts"]
    assert latest["target_time"] == PAYLOAD["target_time"]


def test_csv_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        CSVAdapter(csv_path=tmp_path / "nope.csv").fetch_raw()


# ------------------------------------------------- SQLite (dialect-agnostic)
def test_sqlite_fetch_order_limit_and_mapping():
    engine = sqlite_engine()
    metadata.create_all(engine)
    rows = make_rows(60)
    insert_rows(engine, rows)
    adapter = PostgresAdapter(engine=engine)
    raw = adapter.fetch_raw(48)
    assert list(raw.columns) == ["recorded_at", "do_level", "ph_level", "temperature", "aerator_status"]
    assert len(raw) == 48
    hist = adapter.get_history(48)
    assert len(hist) == 48
    assert hist.index[-1] == pd.Timestamp(rows[-1]["recorded_at"])
    assert hist.index.is_monotonic_increasing
    assert set(hist["aerator_status"].dropna().unique()) <= {0.0, 1.0}


def test_sqlite_table_without_aerator_column():
    engine = sqlite_engine()
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE sensor_logs (id INTEGER PRIMARY KEY, recorded_at TIMESTAMP NOT NULL UNIQUE,"
            " do_level FLOAT NOT NULL, ph_level FLOAT NOT NULL, temperature FLOAT NOT NULL)"
        )
        for r in make_rows(30, with_aerator=False):
            conn.execute(
                sa.text("INSERT INTO sensor_logs (recorded_at, do_level, ph_level, temperature)"
                        " VALUES (:t, :d, :p, :tmp)"),
                {"t": pd.Timestamp(r["recorded_at"]).strftime("%Y-%m-%d %H:%M:%S"),
                 "d": r["do_level"], "p": r["ph_level"], "tmp": r["temperature"]},
            )
    adapter = PostgresAdapter(engine=engine)
    raw = adapter.fetch_raw(None)
    assert "aerator_status" not in raw.columns
    hist = adapter.get_history(None)
    assert len(hist) == 30 and hist["aerator_status"].isna().all()


def test_sqlite_validation_reindex_and_ffill():
    """Rentang tidak valid -> NaN; jam hilang di-reindex; ffill maksimal 2 jam."""
    engine = sqlite_engine()
    metadata.create_all(engine)
    rows = make_rows(30)
    rows[10]["do_level"] = 25.0          # di luar rentang DO 0-20
    rows[11]["ph_level"] = -1.0          # di luar rentang pH 0-14
    gap = rows[20:23]                    # buang 3 jam berurutan (20, 21, 22)
    kept = [r for r in rows if r not in gap]
    insert_rows(engine, kept)
    hist = PostgresAdapter(engine=engine).get_history(None)
    assert len(hist) == 30  # reindex mengembalikan jam yang hilang
    # nilai tidak valid diisi forward-fill dari jam sebelumnya (celah 1 jam <= 2)
    assert hist["do_level"].iloc[10] == rows[9]["do_level"]
    assert hist["ph_level"].iloc[11] == rows[10]["ph_level"]
    # celah 3 jam: 2 jam pertama diisi, jam ketiga tetap NaN
    assert hist["do_level"].iloc[20] == rows[19]["do_level"]
    assert hist["do_level"].iloc[21] == rows[19]["do_level"]
    assert np.isnan(hist["do_level"].iloc[22])


def test_sqlite_save_and_read_prediction_roundtrip():
    engine = sqlite_engine()
    metadata.create_all(engine)
    adapter = PostgresAdapter(engine=engine)
    adapter.save_prediction(PAYLOAD)
    adapter.save_prediction({**PAYLOAD, "water_quality": "Kritis"})
    with engine.connect() as conn:
        n = conn.execute(sa.text("SELECT COUNT(*) FROM ml_predictions")).scalar_one()
    assert n == 1
    latest = adapter.get_latest_prediction()
    assert latest["water_quality"] == "Kritis"
    assert latest["alerts"] == PAYLOAD["alerts"]


# ------------------------------------------------------------------ Firebase
def test_firebase_disabled_without_env():
    fb = FirebaseSync()
    assert fb.enabled is False
    assert fb.push_latest(PAYLOAD) is False


def test_firebase_failure_is_swallowed(monkeypatch, tmp_path):
    cred = tmp_path / "sa.json"
    cred.write_text(json.dumps({"type": "service_account"}))  # kredensial palsu/tidak valid
    monkeypatch.setenv("FIREBASE_DB_URL", "https://example-default-rtdb.firebaseio.com")
    monkeypatch.setenv("FIREBASE_CREDENTIALS_PATH", str(cred))
    fb = FirebaseSync()
    assert fb.enabled is True
    assert fb.push_latest(PAYLOAD) is False  # gagal tetapi tidak raise
