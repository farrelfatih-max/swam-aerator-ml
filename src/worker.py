"""Scheduled worker: setiap jam pada menit :01 (Asia/Jakarta).

Alur per siklus:
  1. Tarik 48 baris terakhir sensor_logs via DataAdapter.
  2. Jika baris jam :00 saat ini belum ada (sumber real-time), retry hingga 3x dengan
     jeda 2 menit; setelah itu tetap lanjut (rule kesegaran data menentukan model/fallback).
  3. Prediksi t+1 + rule engine.
  4. Simpan ke ml_predictions (upsert by target_time), lalu timpa node prediksi
     (devices/{device_id}/prediction) di Firebase. Kegagalan Firebase tidak
     memengaruhi penyimpanan PostgreSQL.

Jalankan:  python -m src.worker          (terjadwal, blocking)
           python -m src.worker --once   (satu siklus sekarang, untuk uji)
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from typing import Any, Callable

import pandas as pd

from config.settings import HISTORY_FETCH_ROWS, get_settings
from src import setup_logging
from src.adapters import DataAdapter, get_adapter
from src.adapters.firebase_sync import FirebaseSync
from src.predict import Predictor

logger = logging.getLogger(__name__)


def persist_payload(
    payload: dict[str, Any], adapter: DataAdapter, firebase: FirebaseSync | None = None
) -> dict[str, bool]:
    """Simpan arsip ke database lalu push ke Firebase; keduanya independen."""
    status = {"database": False, "firebase": False}
    try:
        adapter.save_prediction(payload)
        status["database"] = True
        logger.info("Prediksi target %s tersimpan ke %s", payload["target_time"], adapter.name)
    except Exception:  # noqa: BLE001
        logger.exception("Gagal menyimpan prediksi ke %s", adapter.name)
    firebase = firebase or FirebaseSync()
    status["firebase"] = firebase.push_latest(payload)  # tidak pernah raise
    return status


def wait_for_current_hour(
    adapter: DataAdapter,
    now: datetime,
    max_retries: int,
    delay_seconds: float,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Ambil histori; retry jika baris jam :00 (now dibulatkan ke bawah) belum tersedia."""
    expected = pd.Timestamp(now).floor("h")
    history = adapter.get_history(HISTORY_FETCH_ROWS)
    attempt = 0
    while (history.empty or history.index.max() < expected) and attempt < max_retries:
        attempt += 1
        logger.warning(
            "Baris %s belum ada (terakhir: %s). Retry %d/%d dalam %ss",
            expected.isoformat(),
            None if history.empty else history.index.max().isoformat(),
            attempt,
            max_retries,
            delay_seconds,
        )
        sleep(delay_seconds)
        history = adapter.get_history(HISTORY_FETCH_ROWS)
    if history.empty or history.index.max() < expected:
        logger.warning("Baris jam %s tetap belum ada setelah %d retry; lanjut dengan data yang ada", expected, attempt)
    return history


def run_cycle(
    adapter: DataAdapter | None = None,
    predictor: Predictor | None = None,
    firebase: FirebaseSync | None = None,
    now: datetime | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | None:
    settings = get_settings()
    adapter = adapter or get_adapter()
    predictor = predictor or Predictor()
    explicit_now = now is not None
    now = now or datetime.now(settings.tz)
    try:
        if settings.enforce_freshness:
            history = wait_for_current_hour(
                adapter, now, settings.worker_max_retries, settings.worker_retry_delay_seconds, sleep
            )
        else:  # replay CSV dummy: tidak menunggu baris jam berjalan
            history = adapter.get_history(HISTORY_FETCH_ROWS)
        predict_now = now if explicit_now else datetime.now(settings.tz)
        payload = predictor.predict_history(history, now=predict_now)
    except Exception:  # noqa: BLE001 - satu siklus gagal tidak boleh mematikan scheduler
        logger.exception("Siklus prediksi gagal")
        return None
    logger.info(
        "Prediksi %s -> %s %s (%s)",
        payload["target_time"], payload["water_quality"], payload["predictions"], payload["model_version"],
    )
    persist_payload(payload, adapter, firebase)
    return payload


def build_scheduler():
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    settings = get_settings()
    adapter = get_adapter()
    predictor = Predictor()
    firebase = FirebaseSync()
    scheduler = BlockingScheduler(timezone=settings.timezone_name)
    scheduler.add_job(
        run_cycle,
        CronTrigger(minute=settings.worker_minute, timezone=settings.timezone_name),
        kwargs={"adapter": adapter, "predictor": predictor, "firebase": firebase},
        id="hourly_prediction",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=600,
    )
    return scheduler


def main() -> None:
    parser = argparse.ArgumentParser(description="Worker prediksi per jam (menit :01)")
    parser.add_argument("--once", action="store_true", help="jalankan satu siklus sekarang lalu keluar")
    args = parser.parse_args()
    setup_logging()
    settings = get_settings()
    if args.once:
        payload = run_cycle()
        raise SystemExit(0 if payload else 1)
    scheduler = build_scheduler()
    job = scheduler.get_jobs()[0]
    logger.info(
        "Worker aktif: setiap jam menit :%02d (%s), sumber data=%s, firebase=%s",
        settings.worker_minute, settings.timezone_name, settings.data_source, settings.firebase_enabled,
    )
    logger.info("Trigger: %s", job.trigger)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Worker dihentikan")


if __name__ == "__main__":
    main()
