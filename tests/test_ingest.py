"""Tes unit modul ingestion Firebase -> PostgreSQL (SQLite in-memory + Firebase mock)."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from config.settings import get_settings
from src.adapters.db_schema import metadata, sensor_logs, sensor_samples
from src.ingest import (
    FirebaseSensorReader,
    _safe_aggregate_job,
    _safe_sample_job,
    aggregate_hour,
    backfill_hours,
    build_ingest_scheduler,
    main as ingest_main,
    sample_once,
    validate_ingest_env,
)

WIB = timezone(timedelta(hours=7))


def _sqlite_engine() -> sa.Engine:
    engine = sa.create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}, future=True
    )
    metadata.create_all(engine)
    return engine


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


# ------------------------------------------------------------ field mapping & read-only
def test_sample_once_maps_fields_and_reader_is_read_only(monkeypatch, tmp_path):
    cred = tmp_path / "sa.json"
    cred.write_text('{"type": "service_account"}')
    monkeypatch.setenv("FIREBASE_DB_URL", "https://example-default-rtdb.firebaseio.com")
    monkeypatch.setenv("FIREBASE_CREDENTIALS_PATH", str(cred))
    monkeypatch.setenv("FIREBASE_DEVICE_ID", "swarm01")

    ts_dt = datetime(2026, 12, 14, 10, 5, 0, tzinfo=WIB)
    latest_payload = {"do": 6.45, "ph": 7.32, "temp": 28.6, "ts": _ms(ts_dt)}
    status_payload = {"aerator_state": True, "wifi_rssi": -62}

    refs: dict[str, MagicMock] = {}

    def fake_reference(path, app=None):
        ref = MagicMock()
        if path == "devices/swarm01/latest":
            ref.get.return_value = latest_payload
        elif path == "devices/swarm01/status":
            ref.get.return_value = status_payload
        else:  # pragma: no cover
            raise AssertionError(f"Path tidak terduga: {path}")
        refs[path] = ref
        return ref

    import firebase_admin

    monkeypatch.setattr(firebase_admin, "db", SimpleNamespace(reference=fake_reference), raising=False)
    reader = FirebaseSensorReader()
    monkeypatch.setattr(reader, "_get_app", lambda: object())

    engine = _sqlite_engine()
    assert sample_once(engine, reader=reader) is True

    assert set(refs.keys()) == {"devices/swarm01/latest", "devices/swarm01/status"}
    for ref in refs.values():
        ref.get.assert_called_once_with()
        ref.set.assert_not_called()
        ref.push.assert_not_called()
        ref.update.assert_not_called()

    with engine.connect() as conn:
        rows = conn.execute(sa.select(sensor_samples)).mappings().all()
    assert len(rows) == 1
    row = rows[0]
    assert row["do_level"] == pytest.approx(6.45)
    assert row["ph_level"] == pytest.approx(7.32)
    assert row["temperature"] == pytest.approx(28.6)
    assert row["aerator_status"] is True
    assert row["raw"] == {"latest": latest_payload, "status": status_payload}
    # Di SQLite naive datetime menyimpan wall-clock +07:00
    assert row["sampled_at"].replace(tzinfo=WIB) == ts_dt


def test_sample_once_do_exact_20_accepted_with_warning(caplog):
    engine = _sqlite_engine()
    ts_ms = _ms(datetime(2026, 12, 14, 10, 10, 0, tzinfo=WIB))
    reader = lambda: ({"do": 20, "ph": 7.0, "temp": 27.5, "ts": ts_ms}, {"aerator_state": False})

    with caplog.at_level(logging.WARNING, logger="src.ingest"):
        ok = sample_once(engine, reader=reader)

    assert ok is True
    assert any("20.0" in rec.message for rec in caplog.records if rec.levelno == logging.WARNING)
    with engine.connect() as conn:
        assert conn.execute(sa.select(sensor_samples.c.do_level)).scalar_one() == 20.0


def test_sample_once_rejects_simultaneous_zero_do_and_ph_with_warning(caplog):
    engine = _sqlite_engine()
    t1 = _ms(datetime(2026, 12, 14, 10, 15, 0, tzinfo=WIB))
    t2 = _ms(datetime(2026, 12, 14, 10, 20, 0, tzinfo=WIB))

    with caplog.at_level(logging.WARNING, logger="src.ingest"):
        ok1 = sample_once(engine, reader=lambda: ({"do": 0, "ph": 0, "temp": 28.0, "ts": t1}, None))
        ok2 = sample_once(engine, reader=lambda: ({"do": "0.0", "ph": 0.0, "temp": 0.0, "ts": t2}, None))

    assert ok1 is False
    assert ok2 is False
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert all("do_level=0" in msg and "ph_level=0" in msg for msg in warnings)
    with engine.connect() as conn:
        assert conn.execute(sa.select(sa.func.count()).select_from(sensor_samples)).scalar_one() == 0


def test_sample_once_accepts_single_zero_do_or_single_zero_ph():
    """Rentang fisik lain tidak berubah: DO=0 saja atau pH=0 saja tetap diterima."""
    engine = _sqlite_engine()
    base = datetime(2026, 12, 14, 10, 25, 0, tzinfo=WIB)
    cases = [
        ({"do": 0.0, "ph": 7.1, "temp": 28.0, "ts": _ms(base)}, {"aerator_state": True}),
        ({"do": 6.2, "ph": 0.0, "temp": 28.0, "ts": _ms(base + timedelta(minutes=5))}, {"aerator_state": False}),
        ({"do": 6.2, "ph": 7.1, "temp": 0.0, "ts": _ms(base + timedelta(minutes=10))}, None),
    ]
    for payload in cases:
        assert sample_once(engine, reader=lambda p=payload: p) is True

    with engine.connect() as conn:
        assert conn.execute(sa.select(sa.func.count()).select_from(sensor_samples)).scalar_one() == 3


# ------------------------------------------------------------ validation & duplicate ts
@pytest.mark.parametrize(
    "latest,status",
    [
        (None, None),
        ({"do": 6.0, "ph": 7.0, "temp": 28.0, "ts": 0}, None),
        ({"do": 6.0, "ph": 7.0, "temp": 28.0, "ts": -100}, None),
        ({"do": 6.0, "ph": 7.0, "temp": 28.0, "ts": "bukan-angka"}, None),
        ({"do": 6.0, "ph": 7.0, "temp": 28.0, "ts": True}, None),
        ({"do": "NaN", "ph": 7.0, "temp": 28.0, "ts": 1797217500000}, None),
        ({"do": False, "ph": 7.0, "temp": 28.0, "ts": 1797217500000}, None),
        ({"do": 20.1, "ph": 7.0, "temp": 28.0, "ts": 1797217500000}, None),
        ({"do": -0.1, "ph": 7.0, "temp": 28.0, "ts": 1797217500000}, None),
        ({"do": 6.0, "ph": 14.5, "temp": 28.0, "ts": 1797217500000}, None),
        ({"do": 6.0, "ph": -0.5, "temp": 28.0, "ts": 1797217500000}, None),
        ({"do": 6.0, "ph": 7.0, "temp": 50.5, "ts": 1797217500000}, None),
        ({"do": 6.0, "ph": 7.0, "temp": -1.0, "ts": 1797217500000}, None),
    ],
)
def test_sample_once_rejects_invalid_values(latest, status):
    engine = _sqlite_engine()
    assert sample_once(engine, reader=lambda: (latest, status)) is False
    with engine.connect() as conn:
        assert conn.execute(sa.select(sa.func.count()).select_from(sensor_samples)).scalar_one() == 0


def test_sample_once_duplicate_ts_not_inserted_twice():
    engine = _sqlite_engine()
    t1 = _ms(datetime(2026, 12, 14, 10, 15, 0, tzinfo=WIB))
    t0 = _ms(datetime(2026, 12, 14, 10, 10, 0, tzinfo=WIB))
    payload_t1 = ({"do": 6.1, "ph": 7.2, "temp": 28.1, "ts": t1}, {"aerator_state": False})
    payload_t0 = ({"do": 6.2, "ph": 7.3, "temp": 28.2, "ts": t0}, {"aerator_state": True})

    assert sample_once(engine, reader=lambda: payload_t1) is True
    assert sample_once(engine, reader=lambda: payload_t1) is False  # sama dengan terakhir
    assert sample_once(engine, reader=lambda: payload_t0) is True   # lebih lama tapi unik -> masuk
    assert sample_once(engine, reader=lambda: payload_t0) is False  # konflik sampled_at -> tidak dobel

    with engine.connect() as conn:
        assert conn.execute(sa.select(sa.func.count()).select_from(sensor_samples)).scalar_one() == 2


# ------------------------------------------------------------ median aggregation & idempotency
def _insert_samples(engine: sa.Engine, items: list[tuple[datetime, float, float, float, bool | None]]) -> None:
    with engine.begin() as conn:
        conn.execute(
            sensor_samples.insert(),
            [
                {
                    "sampled_at": dt,
                    "do_level": d,
                    "ph_level": p,
                    "temperature": t,
                    "aerator_status": a,
                    "raw": None,
                }
                for dt, d, p, t, a in items
            ],
        )


def test_aggregate_hour_computes_median_with_outliers_and_majority_aerator():
    engine = _sqlite_engine()
    hour_end = datetime(2026, 12, 14, 11, 0, 0, tzinfo=WIB)
    # 7 sampel di (10:00, 11:00], termasuk 1 outlier ekstrem di setiap sensor
    # plus 1 sampel tepat 10:00 (harus DIKECUALIKAN karena jendela (10:00, 11:00])
    samples = [
        (datetime(2026, 12, 14, 10, 0, 0, tzinfo=WIB), 1.0, 4.0, 10.0, False),  # luar jendela
        (datetime(2026, 12, 14, 10, 5, 0, tzinfo=WIB), 6.0, 7.1, 28.0, True),
        (datetime(2026, 12, 14, 10, 10, 0, tzinfo=WIB), 6.1, 7.2, 28.1, True),
        (datetime(2026, 12, 14, 10, 15, 0, tzinfo=WIB), 6.2, 7.3, 28.2, True),
        (datetime(2026, 12, 14, 10, 20, 0, tzinfo=WIB), 6.3, 7.4, 28.3, False),
        (datetime(2026, 12, 14, 10, 25, 0, tzinfo=WIB), 6.4, 7.5, 28.4, True),
        (datetime(2026, 12, 14, 10, 30, 0, tzinfo=WIB), 6.5, 7.6, 28.5, None),
        (datetime(2026, 12, 14, 11, 0, 0, tzinfo=WIB), 19.9, 13.9, 49.9, False),  # outlier, masuk (<= 11:00)
    ]
    _insert_samples(engine, samples)

    row = aggregate_hour(hour_end, engine, min_samples=6)
    assert row is not None
    # Median dari [6.0, 6.1, 6.2, 6.3, 6.4, 6.5, 19.9] = 6.3 (tahan outlier!)
    assert row["do_level"] == pytest.approx(6.3)
    assert row["ph_level"] == pytest.approx(7.4)
    assert row["temperature"] == pytest.approx(28.3)
    assert row["aerator_status"] is True  # 4 True vs 2 False

    with engine.connect() as conn:
        saved = conn.execute(sa.select(sensor_logs)).mappings().all()
    assert len(saved) == 1
    assert saved[0]["do_level"] == pytest.approx(6.3)


def test_aggregate_hour_below_minimum_skips_and_warns(caplog):
    engine = _sqlite_engine()
    hour_end = datetime(2026, 12, 14, 12, 0, 0, tzinfo=WIB)
    _insert_samples(
        engine,
        [
            (datetime(2026, 12, 14, 11, 5 * (i + 1), 0, tzinfo=WIB), 6.0, 7.2, 28.0, None)
            for i in range(5)  # < default 6
        ],
    )

    with caplog.at_level(logging.WARNING, logger="src.ingest"):
        res = aggregate_hour(hour_end, engine)

    assert res is None
    assert any("dilewati" in r.message for r in caplog.records if r.levelno == logging.WARNING)
    with engine.connect() as conn:
        assert conn.execute(sa.select(sa.func.count()).select_from(sensor_logs)).scalar_one() == 0


def test_aggregate_hour_is_idempotent_upsert():
    engine = _sqlite_engine()
    hour_end = datetime(2026, 12, 14, 13, 0, 0, tzinfo=WIB)
    base = [
        (datetime(2026, 12, 14, 12, 5 * (i + 1), 0, tzinfo=WIB), 6.0 + 0.1 * i, 7.2, 28.0, None)
        for i in range(6)
    ]
    _insert_samples(engine, base)

    first = aggregate_hour(hour_end, engine, min_samples=6)
    assert first is not None and first["aerator_status"] is None

    # Tambah sampel baru di jam yang sama dan jalankan aggregate_hour lagi -> upsert, bukan duplikat
    _insert_samples(
        engine,
        [(datetime(2026, 12, 14, 12, 55, 0, tzinfo=WIB), 7.5, 7.4, 29.0, False)],
    )
    second = aggregate_hour(hour_end, engine, min_samples=6)
    assert second is not None
    assert second["do_level"] == pytest.approx(6.3)
    assert second["aerator_status"] is False

    with engine.connect() as conn:
        rows = conn.execute(sa.select(sensor_logs)).mappings().all()
    assert len(rows) == 1
    assert rows[0]["do_level"] == pytest.approx(6.3)


def test_backfill_hours_processes_chronologically():
    engine = _sqlite_engine()
    now = datetime(2026, 12, 14, 15, 20, 0, tzinfo=WIB)
    # Jam 14:00 (cukup sampel) dan 15:00 (cukup sampel), jam 13:00 kosong
    for hour, do_val in [(14, 6.2), (15, 6.8)]:
        _insert_samples(
            engine,
            [
                (datetime(2026, 12, 14, hour - 1, 5 * (i + 1), 0, tzinfo=WIB), do_val, 7.3, 28.0, False)
                for i in range(6)
            ],
        )

    written = backfill_hours(3, engine, now=now, min_samples=6)
    assert written == 2
    with engine.connect() as conn:
        rows = conn.execute(sa.select(sensor_logs).order_by(sensor_logs.c.recorded_at.asc())).mappings().all()
    assert [r["do_level"] for r in rows] == pytest.approx([6.2, 6.8])


# ------------------------------------------------------------ scheduler & env validation
def test_ingest_scheduler_config_and_error_isolation():
    engine = _sqlite_engine()
    sched = build_ingest_scheduler(engine, reader=lambda: (None, None))
    jobs = {j.id: j for j in sched.get_jobs()}
    assert set(jobs.keys()) == {"sample_firebase", "aggregate_hourly"}
    assert str(jobs["sample_firebase"].trigger.timezone) == "Asia/Jakarta"
    assert jobs["sample_firebase"].trigger.interval == timedelta(minutes=5)
    assert str(jobs["aggregate_hourly"].trigger.timezone) == "Asia/Jakarta"
    minute_field = next(f for f in jobs["aggregate_hourly"].trigger.fields if f.name == "minute")
    second_field = next(f for f in jobs["aggregate_hourly"].trigger.fields if f.name == "second")
    assert str(minute_field) == "0"
    assert str(second_field) == "30"

    settings = get_settings()
    def boom():
        raise RuntimeError("Firebase down")

    assert _safe_sample_job(engine, boom, settings) is False
    bad_engine = sa.create_engine("sqlite://")  # belum ada tabel -> error DB
    assert _safe_aggregate_job(bad_engine, settings) is None


def test_validate_ingest_env_and_cli_exits_clearly(capsys):
    missing = validate_ingest_env()
    assert len(missing) == 3  # DATABASE_URL, FIREBASE_DB_URL, FIREBASE_CREDENTIALS_PATH

    code = ingest_main(["--sample-once"])
    err = capsys.readouterr().err
    assert code == 1
    assert "DATABASE_URL" in err
    assert "FIREBASE_DB_URL" in err
