"""Tes unit integrasi Firebase RTDB (konfigurasi path, payload datar, set(), dan isolasi error)."""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from config.settings import get_settings
from src.adapters.db_schema import metadata
from src.adapters.firebase_sync import FirebaseSync, build_firebase_payload
from src.adapters.postgres_adapter import PostgresAdapter
from src.worker import persist_payload

SAMPLE_PAYLOAD = {
    "predicted_at": "2026-11-30T23:01:00+07:00",
    "target_time": "2026-12-01T00:00:00+07:00",
    "predictions": {"do_level": 4.65, "ph_level": 7.35, "temperature": 28.4},
    "water_quality": "Waspada",
    "alerts": ["DO diprediksi turun ke zona Waspada (4.65 mg/L)"],
    "model_version": "v1.0-test",
}


def test_default_firebase_path():
    settings = get_settings()
    assert settings.firebase_device_id == "swarm01"
    assert settings.firebase_prediction_path == "devices/{device_id}/prediction"
    assert settings.firebase_path == "devices/swarm01/prediction"
    assert FirebaseSync(settings).target_path == "devices/swarm01/prediction"


def test_custom_device_id_and_prediction_path(monkeypatch):
    monkeypatch.setenv("FIREBASE_DEVICE_ID", "pond02")
    assert FirebaseSync().target_path == "devices/pond02/prediction"

    monkeypatch.setenv("FIREBASE_PREDICTION_PATH", "/custom/{device_id}/ml_pred/")
    assert FirebaseSync().target_path == "custom/pond02/ml_pred"

    monkeypatch.setenv("FIREBASE_PREDICTION_PATH", "/static/node/prediction/")
    assert FirebaseSync().target_path == "static/node/prediction"


def test_build_firebase_payload_shape_and_types():
    fb_payload = build_firebase_payload(SAMPLE_PAYLOAD)

    expected_keys = {
        "do_next",
        "ph_next",
        "temp_next",
        "horizon_min",
        "model",
        "ts",
        "target_ts",
        "water_quality",
        "alerts",
        "predicted_at",
        "target_time",
    }
    assert set(fb_payload.keys()) == expected_keys
    assert "predictions" not in fb_payload
    assert "model_version" not in fb_payload

    assert isinstance(fb_payload["do_next"], float) and fb_payload["do_next"] == 4.65
    assert isinstance(fb_payload["ph_next"], float) and fb_payload["ph_next"] == 7.35
    assert isinstance(fb_payload["temp_next"], float) and fb_payload["temp_next"] == 28.4
    assert fb_payload["horizon_min"] == 60
    assert fb_payload["model"] == "v1.0-test"
    assert isinstance(fb_payload["ts"], int)
    assert isinstance(fb_payload["target_ts"], int)
    # 2026-11-30T23:01:00+07:00 == 2026-11-30T16:01:00Z -> 1796054460000 ms
    # 2026-12-01T00:00:00+07:00 == 2026-11-30T17:00:00Z -> 1796058000000 ms
    assert fb_payload["ts"] == 1796054460000
    assert fb_payload["target_ts"] == 1796058000000
    assert fb_payload["target_ts"] - fb_payload["ts"] == 59 * 60 * 1000
    assert fb_payload["water_quality"] == "Waspada"
    assert isinstance(fb_payload["alerts"], list)
    assert fb_payload["alerts"] == ["DO diprediksi turun ke zona Waspada (4.65 mg/L)"]
    assert fb_payload["predicted_at"] == "2026-11-30T23:01:00+07:00"
    assert fb_payload["target_time"] == "2026-12-01T00:00:00+07:00"


def test_build_firebase_payload_normalizes_utc_and_numeric_types():
    utc_payload = {
        "predicted_at": "2026-11-30T16:01:00Z",
        "target_time": "2026-11-30T17:00:00+00:00",
        "predictions": {"do_level": 6, "ph_level": 7, "temperature": 28},
        "water_quality": "Optimal",
        "alerts": None,
        "model_version": "fallback-persistence",
    }
    fb_payload = build_firebase_payload(utc_payload)
    assert type(fb_payload["do_next"]) is float
    assert type(fb_payload["ph_next"]) is float
    assert type(fb_payload["temp_next"]) is float
    assert fb_payload["predicted_at"] == "2026-11-30T23:01:00+07:00"
    assert fb_payload["target_time"] == "2026-12-01T00:00:00+07:00"
    assert fb_payload["ts"] == 1796054460000
    assert fb_payload["target_ts"] == 1796058000000
    assert fb_payload["alerts"] == []


def test_push_latest_uses_set_not_push_on_configured_path(monkeypatch, tmp_path, caplog):
    cred = tmp_path / "sa.json"
    cred.write_text(json.dumps({"type": "service_account"}))
    monkeypatch.setenv("FIREBASE_DB_URL", "https://example-default-rtdb.firebaseio.com")
    monkeypatch.setenv("FIREBASE_CREDENTIALS_PATH", str(cred))
    monkeypatch.setenv("FIREBASE_DEVICE_ID", "swarm02")

    fake_app = object()
    fake_ref = MagicMock()
    captured: dict[str, object] = {}

    def fake_reference(path, app=None):
        captured["path"] = path
        captured["app"] = app
        return fake_ref

    import firebase_admin

    monkeypatch.setattr(firebase_admin, "db", SimpleNamespace(reference=fake_reference), raising=False)

    fb = FirebaseSync()
    monkeypatch.setattr(fb, "_get_app", lambda: fake_app)

    with caplog.at_level(logging.INFO, logger="src.adapters.firebase_sync"):
        ok = fb.push_latest(SAMPLE_PAYLOAD)

    assert ok is True
    assert captured["path"] == "devices/swarm02/prediction"
    assert captured["app"] is fake_app
    fake_ref.set.assert_called_once_with(build_firebase_payload(SAMPLE_PAYLOAD))
    fake_ref.push.assert_not_called()
    assert any("Firebase: tertulis ke devices/swarm02/prediction" in r.message for r in caplog.records)


def test_firebase_disabled_logs_explicit_reason(caplog):
    fb = FirebaseSync()
    with caplog.at_level(logging.INFO, logger="src.adapters.firebase_sync"):
        ok = fb.push_latest(SAMPLE_PAYLOAD)
    assert ok is False
    assert any(
        "Firebase: dilewati karena FIREBASE_DB_URL kosong" in r.message
        for r in caplog.records
        if r.levelno == logging.INFO
    )


def test_firebase_write_error_does_not_fail_db_persistence(monkeypatch, tmp_path):
    cred = tmp_path / "sa.json"
    cred.write_text(json.dumps({"type": "service_account"}))
    monkeypatch.setenv("FIREBASE_DB_URL", "https://example-default-rtdb.firebaseio.com")
    monkeypatch.setenv("FIREBASE_CREDENTIALS_PATH", str(cred))

    engine = sa.create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}, future=True
    )
    metadata.create_all(engine)
    adapter = PostgresAdapter(engine=engine)

    fake_ref = MagicMock()
    fake_ref.set.side_effect = RuntimeError("network error")

    import firebase_admin

    monkeypatch.setattr(
        firebase_admin, "db", SimpleNamespace(reference=lambda path, app=None: fake_ref), raising=False
    )

    fb = FirebaseSync()
    monkeypatch.setattr(fb, "_get_app", lambda: object())

    status = persist_payload(SAMPLE_PAYLOAD, adapter, fb)

    assert status == {"database": True, "firebase": False}
    latest = adapter.get_latest_prediction()
    assert latest is not None
    assert latest["target_time"] == SAMPLE_PAYLOAD["target_time"]
    assert latest["water_quality"] == SAMPLE_PAYLOAD["water_quality"]
