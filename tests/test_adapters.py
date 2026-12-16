"""Tes unit adapter (CSV + SQLite untuk logika yang TIDAK bergantung dialek).

Perilaku khusus PostgreSQL (ON CONFLICT, TIMESTAMPTZ, JSONB) diuji terpisah di
tests/test_postgres_integration.py (marker ``postgres``).
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from config.settings import get_settings
from src.adapters import get_adapter
from src.adapters.csv_adapter import DEMO_SHIFT_WARNING, CSVAdapter
from src.adapters.db_schema import metadata, sensor_logs
from src.adapters.firebase_sync import FirebaseSync
from src.adapters.postgres_adapter import PostgresAdapter
from tests.conftest import make_rows

WIB = timezone(timedelta(hours=7))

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


def test_csv_demo_shift_to_now_disabled_by_default(dummy_df, caplog):
    assert get_settings().demo_shift_to_now is False
    with caplog.at_level(logging.WARNING, logger="src.adapters.csv_adapter"):
        hist = CSVAdapter().get_history(48)
    assert hist.index[-1] == pd.Timestamp(dummy_df["recorded_at"].iloc[-1])
    assert not any(DEMO_SHIFT_WARNING in r.message for r in caplog.records)


def test_csv_demo_shift_to_now_shifts_timestamps_without_modifying_csv(
    monkeypatch, dummy_csv, dummy_df, caplog
):
    original_bytes = dummy_csv.read_bytes()
    monkeypatch.setenv("DEMO_SHIFT_TO_NOW", "true")
    # 2026-12-16 06:37:45 UTC == 2026-12-16 13:37:45 WIB -> jam bulat terakhir = 13:00 WIB
    mock_now_utc = datetime(2026, 12, 16, 6, 37, 45, tzinfo=timezone.utc)
    monkeypatch.setattr("src.adapters.csv_adapter._now", lambda tz: mock_now_utc.astimezone(tz))

    adapter = CSVAdapter()
    with caplog.at_level(logging.WARNING, logger="src.adapters.csv_adapter"):
        raw_all = adapter.fetch_raw(None)
        hist = adapter.get_history(48)

    assert len(raw_all) == len(dummy_df)
    all_ts = pd.DatetimeIndex([pd.Timestamp(v) for v in raw_all["recorded_at"]])
    assert all_ts[-1] == pd.Timestamp("2026-12-16T13:00:00+07:00")
    assert (all_ts[1:] - all_ts[:-1] == pd.Timedelta(hours=1)).all()

    assert len(hist) == 48
    assert hist.index[-1] == pd.Timestamp("2026-12-16T13:00:00+07:00")
    assert hist.index[0] == pd.Timestamp("2026-12-14T14:00:00+07:00")
    assert (hist.index[1:] - hist.index[:-1] == pd.Timedelta(hours=1)).all()

    expected_tail = dummy_df.tail(48).reset_index(drop=True)
    assert hist["do_level"].tolist() == pytest.approx(expected_tail["do_level"].tolist())
    assert hist["ph_level"].tolist() == pytest.approx(expected_tail["ph_level"].tolist())
    assert hist["temperature"].tolist() == pytest.approx(expected_tail["temperature"].tolist())

    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert DEMO_SHIFT_WARNING in warnings
    # File CSV dummy di disk tidak boleh berubah sama sekali
    assert dummy_csv.read_bytes() == original_bytes


def test_csv_demo_shift_ignored_when_data_source_is_postgres(monkeypatch, dummy_df, caplog):
    monkeypatch.setenv("DATA_SOURCE", "postgres")
    monkeypatch.setenv("DEMO_SHIFT_TO_NOW", "true")
    with caplog.at_level(logging.WARNING, logger="src.adapters.csv_adapter"):
        raw = CSVAdapter().fetch_raw(5)
    assert raw["recorded_at"].iloc[-1] == dummy_df["recorded_at"].iloc[-1]
    assert not any(DEMO_SHIFT_WARNING in r.message for r in caplog.records)


def test_demo_shift_end_to_end_worker_and_predict_save_firebase(
    monkeypatch, tmp_path, dummy_csv, caplog
):
    import firebase_admin
    import src.predict as predict_mod
    import src.worker as worker_mod

    original_bytes = dummy_csv.read_bytes()
    cred = tmp_path / "sa.json"
    cred.write_text(json.dumps({"type": "service_account"}))
    monkeypatch.setenv("DATA_SOURCE", "csv")
    monkeypatch.setenv("DEMO_SHIFT_TO_NOW", "true")
    monkeypatch.setenv("FIREBASE_DB_URL", "https://example-default-rtdb.firebaseio.com")
    monkeypatch.setenv("FIREBASE_CREDENTIALS_PATH", str(cred))

    current = {"now": datetime(2026, 12, 16, 13, 7, 30, tzinfo=WIB)}

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return current["now"].astimezone(tz) if tz is not None else current["now"]

    monkeypatch.setattr("src.adapters.csv_adapter.datetime", FakeDatetime)
    monkeypatch.setattr(predict_mod, "datetime", FakeDatetime)
    monkeypatch.setattr(worker_mod, "datetime", FakeDatetime)
    monkeypatch.setattr(FirebaseSync, "_get_app", lambda self: object())

    pushed: list[dict] = []
    fake_ref = MagicMock()
    fake_ref.set.side_effect = lambda payload: pushed.append(payload)
    monkeypatch.setattr(
        firebase_admin, "db", SimpleNamespace(reference=lambda path, app=None: fake_ref), raising=False
    )

    # 1. Worker cycle pada 13:07:30 WIB -> baris akhir 13:00, target_time 14:00 WIB
    with caplog.at_level(logging.WARNING):
        w_payload = worker_mod.run_cycle()
    assert w_payload is not None
    assert w_payload["predicted_at"] == "2026-12-16T13:07:30+07:00"
    assert w_payload["target_time"] == "2026-12-16T14:00:00+07:00"
    assert len(pushed) == 1
    assert pushed[-1]["ts"] == int(datetime(2026, 12, 16, 13, 7, 30, tzinfo=WIB).timestamp() * 1000)
    assert pushed[-1]["target_ts"] == int(datetime(2026, 12, 16, 14, 0, 0, tzinfo=WIB).timestamp() * 1000)
    assert 0 < pushed[-1]["target_ts"] - pushed[-1]["ts"] <= 3600_000

    # 2. predict.py --save pada 23:42:10 WIB -> baris akhir 23:00, target_time 00:00 hari berikutnya
    current["now"] = datetime(2026, 12, 16, 23, 42, 10, tzinfo=WIB)
    monkeypatch.setattr(sys, "argv", ["predict.py", "--save"])
    predict_mod.main()

    assert len(pushed) == 2
    assert pushed[-1]["predicted_at"] == "2026-12-16T23:42:10+07:00"
    assert pushed[-1]["target_time"] == "2026-12-17T00:00:00+07:00"
    assert pushed[-1]["ts"] == int(datetime(2026, 12, 16, 23, 42, 10, tzinfo=WIB).timestamp() * 1000)
    assert pushed[-1]["target_ts"] == int(datetime(2026, 12, 17, 0, 0, 0, tzinfo=WIB).timestamp() * 1000)
    assert CSVAdapter().get_latest_prediction()["target_time"] == "2026-12-17T00:00:00+07:00"
    assert any(DEMO_SHIFT_WARNING in r.message for r in caplog.records if r.levelno == logging.WARNING)
    assert dummy_csv.read_bytes() == original_bytes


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
