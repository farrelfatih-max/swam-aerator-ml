"""Tes integrasi terhadap PostgreSQL ASLI (bukan SQLite).

* Di-skip otomatis bila env TEST_DATABASE_URL kosong (alasan tercetak dengan ``-rs``).
* Bila TEST_DATABASE_URL diisi tetapi koneksi gagal -> ERROR (tidak di-skip diam-diam).
* Setiap modul memakai schema sementara (dibuat dari scripts/init_db.sql) lalu dihapus.

Jalankan:  docker compose up -d
           $env:TEST_DATABASE_URL="postgresql+psycopg2://postgres:postgres@localhost:5432/swam_aerator"
           pytest -m postgres
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from scripts.seed_postgres_from_csv import seed
from src.adapters.db_schema import sensor_logs, sensor_samples
from src.adapters.postgres_adapter import PostgresAdapter
from src.ingest import aggregate_hour, sample_once

TEST_URL = os.getenv("TEST_DATABASE_URL", "").strip()
ROOT = Path(__file__).resolve().parents[1]
WIB = timezone(timedelta(hours=7))

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not TEST_URL, reason="TEST_DATABASE_URL tidak diisi -> tes integrasi PostgreSQL di-skip"),
]

PAYLOAD = {
    "predicted_at": "2026-11-30T14:01:00+07:00",
    "target_time": "2026-11-30T15:00:00+07:00",
    "predictions": {"do_level": 4.65, "ph_level": 7.35, "temperature": 28.4},
    "water_quality": "Waspada",
    "alerts": [
        "DO diprediksi turun ke zona Waspada (4.65 mg/L)",
        "Suhu diprediksi naik ke zona Waspada (31.20 °C)",
    ],
    "model_version": "v1.0-itest",
}


def _schema_engine(schema: str) -> sa.Engine:
    return sa.create_engine(
        TEST_URL, future=True, connect_args={"options": f"-csearch_path={schema}"}
    )


@pytest.fixture(scope="session")
def pg_schema():
    admin = sa.create_engine(TEST_URL, future=True)
    schema = f"itest_{uuid.uuid4().hex[:10]}"
    with admin.begin() as conn:  # gagal koneksi di sini -> ERROR, bukan skip
        conn.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    engine = _schema_engine(schema)
    ddl = (ROOT / "scripts" / "init_db.sql").read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.exec_driver_sql(ddl)
    try:
        yield schema, engine
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()


@pytest.fixture()
def pg(pg_schema):
    schema, engine = pg_schema
    with engine.begin() as conn:
        conn.exec_driver_sql("TRUNCATE sensor_samples, sensor_logs, ml_predictions RESTART IDENTITY")
    return engine


def test_server_is_real_postgresql(pg):
    assert pg.dialect.name == "postgresql"
    with pg.connect() as conn:
        version = conn.exec_driver_sql("SHOW server_version").scalar_one()
    print(f"PostgreSQL server_version = {version}")
    assert int(version.split(".")[0]) >= 12


def test_upsert_same_target_time_does_not_duplicate(pg):
    adapter = PostgresAdapter(engine=pg)
    adapter.save_prediction(PAYLOAD)
    second = {
        **PAYLOAD,
        "predicted_at": "2026-11-30T14:05:00+07:00",
        "predictions": {"do_level": 3.2, "ph_level": 7.1, "temperature": 27.9},
        "water_quality": "Kritis",
        "alerts": ["DO diprediksi turun ke zona Kritis (3.20 mg/L)"],
    }
    adapter.save_prediction(second)
    # target_time sama tetapi ditulis dalam offset lain (UTC) -> instan sama -> tetap 1 baris
    adapter.save_prediction({**second, "target_time": "2026-11-30T08:00:00+00:00"})
    with pg.connect() as conn:
        rows = conn.exec_driver_sql("SELECT pred_do, water_quality FROM ml_predictions").all()
    assert len(rows) == 1
    assert rows[0].pred_do == pytest.approx(3.2)
    assert rows[0].water_quality == "Kritis"
    # target_time berbeda -> baris baru
    adapter.save_prediction({**PAYLOAD, "target_time": "2026-11-30T16:00:00+07:00"})
    with pg.connect() as conn:
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM ml_predictions").scalar_one() == 2


def test_unique_recorded_at_rejects_duplicate(pg):
    row = {"recorded_at": datetime(2026, 11, 1, 7, 0, tzinfo=WIB), "do_level": 6.0,
           "ph_level": 7.2, "temperature": 27.0, "aerator_status": False}
    with pg.begin() as conn:
        conn.execute(sensor_logs.insert(), row)
    # instan sama dalam UTC (00:00Z == 07:00+07:00) juga harus ditolak
    dup = {**row, "recorded_at": datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc), "do_level": 5.0}
    with pytest.raises(IntegrityError) as exc:
        with pg.begin() as conn:
            conn.execute(sensor_logs.insert(), dup)
    assert "uq_sensor_logs_recorded_at" in str(exc.value)


def test_alerts_jsonb_roundtrip_as_list(pg):
    adapter = PostgresAdapter(engine=pg)
    adapter.save_prediction(PAYLOAD)
    with pg.connect() as conn:
        col_type, json_type, n = conn.exec_driver_sql(
            "SELECT pg_typeof(alerts)::text, jsonb_typeof(alerts), jsonb_array_length(alerts) FROM ml_predictions"
        ).one()
    assert (col_type, json_type, n) == ("jsonb", "array", 2)
    latest = adapter.get_latest_prediction()
    assert isinstance(latest["alerts"], list)
    assert latest["alerts"] == PAYLOAD["alerts"]  # termasuk karakter non-ASCII (°C)


def test_timestamptz_plus07_does_not_shift(pg):
    adapter = PostgresAdapter(engine=pg)
    adapter.save_prediction(PAYLOAD)
    with pg.connect() as conn:
        conn.exec_driver_sql("SET TIME ZONE INTERVAL '+00:00'")
        utc_target, utc_pred = conn.exec_driver_sql(
            "SELECT target_time, predicted_at FROM ml_predictions"
        ).one()
    assert utc_target == datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)
    assert utc_pred == datetime(2026, 11, 30, 7, 1, tzinfo=timezone.utc)
    latest = adapter.get_latest_prediction()
    assert latest["target_time"] == "2026-11-30T15:00:00+07:00"
    assert latest["predicted_at"] == "2026-11-30T14:01:00+07:00"


def test_seed_and_adapter_read_history(pg, dummy_csv, dummy_df):
    inserted = seed(pg, dummy_csv)
    assert inserted == 720
    assert seed(pg, dummy_csv) == 0  # idempoten (ON CONFLICT DO NOTHING)
    adapter = PostgresAdapter(engine=pg)
    hist = adapter.get_history(48)
    assert len(hist) == 48
    assert hist.index[-1] == pd.Timestamp("2026-11-30T23:00:00+07:00")
    assert str(hist.index.tz) == "Asia/Jakarta"
    expected = dummy_df.tail(48).reset_index(drop=True)
    assert hist["do_level"].tolist() == pytest.approx(expected["do_level"].tolist())
    assert hist["aerator_status"].tolist() == expected["aerator_status"].astype(float).tolist()
    # raw timestamp dari psycopg2 tz-aware dan jam lokal WIB tidak bergeser
    raw = adapter.fetch_raw(1)
    assert pd.Timestamp(raw["recorded_at"].iloc[0]).tz_convert("Asia/Jakarta").hour == 23


def test_adapter_works_when_aerator_column_absent(pg_schema):
    _, engine = pg_schema
    schema = f"itest_noaer_{uuid.uuid4().hex[:8]}"
    with engine.begin() as conn:
        conn.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    eng = _schema_engine(schema)
    try:
        with eng.begin() as conn:
            conn.exec_driver_sql(
                "CREATE TABLE sensor_logs (id SERIAL PRIMARY KEY, recorded_at TIMESTAMPTZ NOT NULL UNIQUE,"
                " do_level DOUBLE PRECISION NOT NULL, ph_level DOUBLE PRECISION NOT NULL,"
                " temperature DOUBLE PRECISION NOT NULL)"
            )
            conn.exec_driver_sql(
                "INSERT INTO sensor_logs (recorded_at, do_level, ph_level, temperature) "
                "SELECT TIMESTAMPTZ '2026-11-01 00:00+07' + (g || ' hour')::interval, 6.0, 7.3, 28.0 "
                "FROM generate_series(0, 29) g"
            )
        hist = PostgresAdapter(engine=eng).get_history(None)
        assert len(hist) == 30
        assert hist["aerator_status"].isna().all()
        assert hist.index[0] == pd.Timestamp("2026-11-01T00:00:00+07:00")
    finally:
        eng.dispose()
        with engine.begin() as conn:
            conn.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')


def test_ingest_sample_and_aggregate_on_real_postgres(pg):
    hour_end = datetime(2026, 12, 14, 14, 0, tzinfo=WIB)
    base_ms = int((hour_end - timedelta(minutes=55)).timestamp() * 1000)
    samples = [
        ({"do": 6.0 + 0.1 * i, "ph": 7.2, "temp": 28.0, "ts": base_ms + i * 300_000}, {"aerator_state": i % 2 == 0})
        for i in range(6)
    ]
    for latest, status in samples:
        assert sample_once(pg, reader=lambda l=latest, s=status: (l, s)) is True
    # Duplikat ts tidak diinsert dua kali (ON CONFLICT DO NOTHING)
    assert sample_once(pg, reader=lambda: samples[-1]) is False

    with pg.connect() as conn:
        count_samples = conn.execute(sa.select(sa.func.count()).select_from(sensor_samples)).scalar_one()
        raw_type = conn.execute(sa.text("SELECT pg_typeof(raw)::text FROM sensor_samples LIMIT 1")).scalar_one()
    assert count_samples == 6
    assert raw_type == "jsonb"

    row = aggregate_hour(hour_end, pg, min_samples=6)
    assert row is not None
    assert row["do_level"] == pytest.approx(6.25)
    # Jalankan ulang -> idempoten (ON CONFLICT DO UPDATE)
    assert aggregate_hour(hour_end, pg, min_samples=6) is not None
    with pg.connect() as conn:
        assert conn.execute(sa.select(sa.func.count()).select_from(sensor_logs)).scalar_one() == 1


def test_migrate_add_sensor_samples_sql_idempotent(pg):
    sample_once(
        pg,
        reader=lambda: (
            {"do": 6.4, "ph": 7.3, "temp": 28.2, "ts": int(datetime(2026, 12, 14, 15, 5, tzinfo=WIB).timestamp() * 1000)},
            {"aerator_state": True},
        ),
    )
    sql = (ROOT / "scripts" / "migrate_add_sensor_samples.sql").read_text(encoding="utf-8")
    with pg.begin() as conn:
        conn.exec_driver_sql(sql)
        conn.exec_driver_sql(sql)
    with pg.connect() as conn:
        assert conn.execute(sa.select(sa.func.count()).select_from(sensor_samples)).scalar_one() == 1
