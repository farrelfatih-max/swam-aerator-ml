"""Tes scheduled worker: retry jam :00, persist independen dari Firebase, cron :01."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from src.adapters.csv_adapter import CSVAdapter
from src.adapters.firebase_sync import FirebaseSync
from src.features import prepare_history
from src.predict import Predictor
from src.worker import build_scheduler, persist_payload, run_cycle, wait_for_current_hour
from tests.conftest import make_rows

WIB = timezone(timedelta(hours=7))


def test_wait_for_current_hour_retries_then_succeeds():
    now = datetime(2026, 11, 2, 5, 1, 0, tzinfo=WIB)  # expected = 05:00
    old_hist = prepare_history(make_rows(28, start="2026-11-01T00:00:00+07:00"))  # max = 03:00
    new_hist = prepare_history(make_rows(30, start="2026-11-01T00:00:00+07:00"))  # max = 05:00

    class FlakyAdapter:
        def __init__(self):
            self.calls = 0

        def get_history(self, limit=None):
            self.calls += 1
            return old_hist if self.calls < 3 else new_hist

    sleeps: list[float] = []
    adp = FlakyAdapter()
    hist = wait_for_current_hour(adp, now, max_retries=3, delay_seconds=120, sleep=sleeps.append)
    assert adp.calls == 3
    assert sleeps == [120, 120]
    assert hist.index.max().hour == 5


def test_wait_for_current_hour_exhausts_max_retries():
    now = datetime(2026, 11, 2, 10, 1, 0, tzinfo=WIB)
    old_hist = prepare_history(make_rows(28, start="2026-11-01T00:00:00+07:00"))

    class StaleAdapter:
        def __init__(self):
            self.calls = 0

        def get_history(self, limit=None):
            self.calls += 1
            return old_hist

    sleeps: list[float] = []
    adp = StaleAdapter()
    hist = wait_for_current_hour(adp, now, max_retries=3, delay_seconds=120, sleep=sleeps.append)
    assert adp.calls == 4  # 1 awal + 3 retry
    assert sleeps == [120, 120, 120]
    assert len(hist) == 28


def test_persist_db_succeeds_even_when_firebase_fails(monkeypatch, tmp_path):
    cred = tmp_path / "bad_sa.json"
    cred.write_text(json.dumps({"type": "service_account"}))
    monkeypatch.setenv("FIREBASE_DB_URL", "https://example-default-rtdb.firebaseio.com")
    monkeypatch.setenv("FIREBASE_CREDENTIALS_PATH", str(cred))

    adapter = CSVAdapter()
    payload = {
        "predicted_at": "2026-11-30T23:01:00+07:00",
        "target_time": "2026-12-01T00:00:00+07:00",
        "predictions": {"do_level": 5.5, "ph_level": 7.2, "temperature": 28.0},
        "water_quality": "Optimal",
        "alerts": [],
        "model_version": "fallback-persistence",
    }
    status = persist_payload(payload, adapter, FirebaseSync())
    assert status == {"database": True, "firebase": False}
    assert adapter.get_latest_prediction()["target_time"] == payload["target_time"]


def test_run_cycle_saves_prediction(tmp_path):
    adapter = CSVAdapter()
    predictor = Predictor(models_dir=tmp_path / "models")
    now = datetime(2026, 11, 30, 23, 1, 0, tzinfo=WIB)
    payload = run_cycle(adapter=adapter, predictor=predictor, firebase=FirebaseSync(), now=now)
    assert payload is not None
    assert payload["predicted_at"] == "2026-11-30T23:01:00+07:00"
    assert payload["target_time"] == "2026-12-01T00:00:00+07:00"
    assert adapter.get_latest_prediction()["target_time"] == "2026-12-01T00:00:00+07:00"


def test_scheduler_cron_minute_01_jakarta():
    sched = build_scheduler()
    jobs = sched.get_jobs()
    assert len(jobs) == 1
    trigger = jobs[0].trigger
    assert str(trigger.timezone) == "Asia/Jakarta"
    minute_field = next(f for f in trigger.fields if f.name == "minute")
    assert str(minute_field) == "1"
