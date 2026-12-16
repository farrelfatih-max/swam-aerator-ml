"""Modul ingestion Firebase RTDB -> PostgreSQL (read-only terhadap Firebase).

Alur:
  1. ``sample_once()`` membaca ``devices/{FIREBASE_DEVICE_ID}/latest`` dan ``status``
     (HANYA MEMBACA, tidak pernah menulis ke ``latest``/``history``/``control``/``status``),
     memvalidasi nilai & rentang fisik, lalu menyisipkan ke ``sensor_samples``
     dengan ``ON CONFLICT (sampled_at) DO NOTHING``.
  2. ``aggregate_hour(hour_end)`` mengambil sampel pada jendela ``(hour_end - 1 jam, hour_end]``,
     menghitung MEDIAN ``do_level``, ``ph_level``, ``temperature`` serta modus
     ``aerator_status`` (jika sampel >= ``MIN_SAMPLES_PER_HOUR``), lalu melakukan
     upsert ke ``sensor_logs`` (``ON CONFLICT (recorded_at) DO UPDATE``).

CLI:
  python -m src.ingest --sample-once
  python -m src.ingest --aggregate-now
  python -m src.ingest --backfill-hours 24
  python -m src.ingest --run
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any, Callable
from zoneinfo import ZoneInfo

import sqlalchemy as sa
from sqlalchemy.engine import Engine

from config.settings import VALID_RANGES, Settings, get_settings
from src import setup_logging
from src.adapters.db_schema import sensor_logs, sensor_samples

logger = logging.getLogger(__name__)

_APP_NAME = "swam-aerator-ml"
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_WIB = timezone(timedelta(hours=7))


def validate_ingest_env(settings: Settings | None = None) -> list[str]:
    """Periksa apakah DATABASE_URL dan kredensial Firebase siap untuk ingestion."""
    settings = settings or get_settings()
    missing: list[str] = []
    if not settings.database_url:
        missing.append("DATABASE_URL belum diisi")
    if not settings.firebase_db_url:
        missing.append("FIREBASE_DB_URL belum diisi")
    if not settings.firebase_credentials_path:
        missing.append("FIREBASE_CREDENTIALS_PATH belum diisi")
    elif not settings.firebase_credentials_path.is_file():
        missing.append(
            f"file FIREBASE_CREDENTIALS_PATH tidak ditemukan: {settings.firebase_credentials_path}"
        )
    return missing


def _parse_number(value: Any) -> float | None:
    """Konversi nilai ke float valid; tolak None, bool, non-numerik, NaN, dan Inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _parse_aerator_state(value: Any) -> bool | None:
    """Normalisasi status.aerator_state ke bool atau None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "on", "yes"}:
            return True
        if v in {"false", "0", "off", "no"}:
            return False
    return None


def _to_tz(value: str | datetime, tz: ZoneInfo | timezone = _WIB) -> datetime:
    """Pastikan datetime sadar zona waktu dan berada pada ``tz``."""
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def _insert_for(engine: Engine):
    dialect = engine.dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    else:  # pragma: no cover
        raise NotImplementedError(f"Dialect {dialect!r} belum didukung oleh ingestion")
    return insert


def _majority_bool(values: list[bool | None]) -> bool | None:
    """Ambil nilai terbanyak di antara nilai non-None (seri -> nilai non-None terakhir)."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return None
    counts = Counter(non_null)
    true_cnt = counts.get(True, 0)
    false_cnt = counts.get(False, 0)
    if true_cnt == false_cnt:
        return non_null[-1]
    return true_cnt > false_cnt


class FirebaseSensorReader:
    """Pembaca read-only untuk ``devices/{device_id}/latest`` dan ``status``."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._app = None

    def _get_app(self):
        if self._app is not None:
            return self._app
        import firebase_admin
        from firebase_admin import credentials

        try:
            self._app = firebase_admin.get_app(_APP_NAME)
        except ValueError:
            cred = credentials.Certificate(str(self.settings.firebase_credentials_path))
            self._app = firebase_admin.initialize_app(
                cred, {"databaseURL": self.settings.firebase_db_url}, name=_APP_NAME
            )
        return self._app

    def read(self) -> tuple[Any, Any]:
        """Baca ``devices/{device_id}/latest`` dan ``status`` (tanpa menulis apa pun)."""
        from firebase_admin import db

        app = self._get_app()
        device_id = self.settings.firebase_device_id
        latest = db.reference(f"devices/{device_id}/latest", app=app).get()
        status = db.reference(f"devices/{device_id}/status", app=app).get()
        return latest, status


def sample_once(
    engine: Engine,
    reader: FirebaseSensorReader | Callable[[], tuple[Any, Any]] | None = None,
    settings: Settings | None = None,
) -> bool:
    """Ambil satu sampel dari Firebase (read-only) dan simpan ke ``sensor_samples``."""
    settings = settings or get_settings()
    tz = settings.tz
    if reader is None:
        reader = FirebaseSensorReader(settings)
    latest, status = reader() if callable(reader) else reader.read()

    if not isinstance(latest, dict):
        logger.warning("Sampel Firebase dilewati: payload latest bukan dict (%r)", type(latest).__name__)
        return False

    ts_num = _parse_number(latest.get("ts"))
    if ts_num is None or ts_num <= 0:
        logger.warning("Sampel Firebase dilewati: ts tidak valid atau 0 (%r)", latest.get("ts"))
        return False
    ts_ms = int(ts_num)
    sampled_at = (_EPOCH + timedelta(milliseconds=ts_ms)).astimezone(tz)

    # Lewati lebih awal bila ts sama persis dengan sampel terakhir di DB.
    with engine.connect() as conn:
        last_sampled = conn.execute(sa.select(sa.func.max(sensor_samples.c.sampled_at))).scalar_one()
    if last_sampled is not None and _to_tz(last_sampled, tz) == sampled_at:
        logger.debug("Sampel Firebase dilewati: ts sama dengan sampel terakhir (%s)", sampled_at.isoformat())
        return False

    mapped = {
        "do_level": _parse_number(latest.get("do")),
        "ph_level": _parse_number(latest.get("ph")),
        "temperature": _parse_number(latest.get("temp")),
    }
    for col, val in mapped.items():
        if val is None:
            logger.warning("Sampel Firebase dilewati: nilai %s tidak numerik (%r)", col, latest)
            return False
        lo, hi = VALID_RANGES[col]
        if not (lo <= val <= hi):
            logger.warning(
                "Sampel Firebase dilewati: %s=%.4g di luar rentang [%.1f, %.1f]",
                col, val, lo, hi,
            )
            return False

    if mapped["do_level"] == 0.0 and mapped["ph_level"] == 0.0:
        logger.warning(
            "Sampel Firebase dilewati: do_level=0 dan ph_level=0 sekaligus (sensor belum terhubung)"
        )
        return False

    if mapped["do_level"] == 20.0:
        logger.warning("Sampel Firebase: do_level=20.0 (batas atas sensor) tetap disimpan pada %s", sampled_at.isoformat())

    aerator_raw = status.get("aerator_state") if isinstance(status, dict) else None
    aerator_status = _parse_aerator_state(aerator_raw)

    row = {
        "sampled_at": sampled_at,
        "do_level": mapped["do_level"],
        "ph_level": mapped["ph_level"],
        "temperature": mapped["temperature"],
        "aerator_status": aerator_status,
        "raw": {"latest": latest, "status": status},
    }
    insert = _insert_for(engine)
    stmt = insert(sensor_samples).values(**row).on_conflict_do_nothing(index_elements=["sampled_at"])
    with engine.begin() as conn:
        res = conn.execute(stmt)
    inserted = (res.rowcount or 0) > 0
    if inserted:
        logger.info(
            "Sampel tersimpan (%s): DO=%.2f pH=%.2f T=%.2f aerator=%s",
            sampled_at.isoformat(),
            row["do_level"],
            row["ph_level"],
            row["temperature"],
            row["aerator_status"],
        )
    else:
        logger.debug("Sampel Firebase dilewati: konflik sampled_at (%s)", sampled_at.isoformat())
    return inserted


def aggregate_hour(
    hour_end: datetime | str,
    engine: Engine,
    min_samples: int | None = None,
    settings: Settings | None = None,
) -> dict[str, Any] | None:
    """Agregasi median sampel pada ``(hour_end - 1 jam, hour_end]`` ke ``sensor_logs``."""
    settings = settings or get_settings()
    tz = settings.tz
    min_req = settings.min_samples_per_hour if min_samples is None else min_samples
    end_dt = _to_tz(hour_end, tz)
    start_dt = end_dt - timedelta(hours=1)

    stmt = (
        sa.select(
            sensor_samples.c.do_level,
            sensor_samples.c.ph_level,
            sensor_samples.c.temperature,
            sensor_samples.c.aerator_status,
        )
        .where((sensor_samples.c.sampled_at > start_dt) & (sensor_samples.c.sampled_at <= end_dt))
        .order_by(sensor_samples.c.sampled_at.asc())
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()

    if len(rows) < min_req:
        logger.warning(
            "Agregasi jam %s dilewati: hanya %d sampel (< minimum %d)",
            end_dt.isoformat(),
            len(rows),
            min_req,
        )
        return None

    values = {
        "recorded_at": end_dt,
        "do_level": round(float(median([r["do_level"] for r in rows])), 4),
        "ph_level": round(float(median([r["ph_level"] for r in rows])), 4),
        "temperature": round(float(median([r["temperature"] for r in rows])), 4),
        "aerator_status": _majority_bool([r["aerator_status"] for r in rows]),
    }

    insert = _insert_for(engine)
    upsert = insert(sensor_logs).values(**values)
    upsert = upsert.on_conflict_do_update(
        index_elements=["recorded_at"],
        set_={k: upsert.excluded[k] for k in values if k != "recorded_at"},
    )
    with engine.begin() as conn:
        conn.execute(upsert)

    logger.info(
        "Agregasi jam %s tersimpan (%d sampel): DO=%.2f pH=%.2f T=%.2f aerator=%s",
        end_dt.isoformat(),
        len(rows),
        values["do_level"],
        values["ph_level"],
        values["temperature"],
        values["aerator_status"],
    )
    return values


def backfill_hours(
    n_hours: int,
    engine: Engine,
    now: datetime | None = None,
    min_samples: int | None = None,
    settings: Settings | None = None,
) -> int:
    """Agregasi ulang ``n_hours`` jam terakhir secara kronologis; return jumlah jam tertulis."""
    if n_hours < 1:
        raise ValueError("n_hours minimal 1")
    settings = settings or get_settings()
    tz = settings.tz
    latest_hour = _to_tz(now or datetime.now(tz), tz).replace(minute=0, second=0, microsecond=0)
    written = 0
    for offset in range(n_hours - 1, -1, -1):
        hour_end = latest_hour - timedelta(hours=offset)
        if aggregate_hour(hour_end, engine, min_samples=min_samples, settings=settings) is not None:
            written += 1
    return written


def _safe_sample_job(
    engine: Engine,
    reader: FirebaseSensorReader | Callable[[], tuple[Any, Any]],
    settings: Settings,
) -> bool:
    try:
        return sample_once(engine, reader=reader, settings=settings)
    except Exception:  # noqa: BLE001 - satu kegagalan tidak boleh mematikan scheduler
        logger.exception("Job sampling Firebase gagal; scheduler tetap berjalan")
        return False


def _safe_aggregate_job(engine: Engine, settings: Settings) -> dict[str, Any] | None:
    try:
        hour_end = datetime.now(settings.tz).replace(minute=0, second=0, microsecond=0)
        return aggregate_hour(hour_end, engine, settings=settings)
    except Exception:  # noqa: BLE001 - satu kegagalan tidak boleh mematikan scheduler
        logger.exception("Job agregasi per jam gagal; scheduler tetap berjalan")
        return None


def build_ingest_scheduler(
    engine: Engine,
    reader: FirebaseSensorReader | Callable[[], tuple[Any, Any]] | None = None,
    settings: Settings | None = None,
):
    """Bangun BlockingScheduler untuk sampling berkala dan agregasi jam :00:30 WIB."""
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger
    from apscheduler.triggers.interval import IntervalTrigger

    settings = settings or get_settings()
    reader = reader or FirebaseSensorReader(settings)
    scheduler = BlockingScheduler(timezone=settings.timezone_name)
    scheduler.add_job(
        _safe_sample_job,
        IntervalTrigger(minutes=settings.sample_interval_min, timezone=settings.timezone_name),
        args=[engine, reader, settings],
        id="sample_firebase",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=120,
    )
    scheduler.add_job(
        _safe_aggregate_job,
        CronTrigger(minute=0, second=30, timezone=settings.timezone_name),
        args=[engine, settings],
        id="aggregate_hourly",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=300,
    )
    return scheduler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingestion Firebase RTDB -> PostgreSQL")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample-once", action="store_true", help="baca Firebase 1x dan simpan ke sensor_samples")
    group.add_argument("--aggregate-now", action="store_true", help="agregasi jam berjalan (:00) ke sensor_logs")
    group.add_argument("--backfill-hours", type=int, metavar="N", help="agregasi ulang N jam terakhir")
    group.add_argument("--run", action="store_true", help="jalankan scheduler sampling + agregasi terus-menerus")
    args = parser.parse_args(argv)

    setup_logging()
    settings = get_settings()
    missing = validate_ingest_env(settings)
    if missing:
        msg = "Ingestion tidak bisa dijalankan: " + "; ".join(missing)
        logger.error(msg)
        print(msg, file=sys.stderr)
        return 1

    engine = sa.create_engine(settings.database_url, pool_pre_ping=True, future=True)
    try:
        if args.sample_once:
            sample_once(engine, settings=settings)
            return 0
        if args.aggregate_now:
            hour_end = datetime.now(settings.tz).replace(minute=0, second=0, microsecond=0)
            aggregate_hour(hour_end, engine, settings=settings)
            return 0
        if args.backfill_hours is not None:
            if args.backfill_hours < 1:
                print("--backfill-hours harus >= 1", file=sys.stderr)
                return 1
            written = backfill_hours(args.backfill_hours, engine, settings=settings)
            logger.info("Backfill selesai: %d/%d jam berhasil ditulis", written, args.backfill_hours)
            return 0

        scheduler = build_ingest_scheduler(engine, settings=settings)
        logger.info(
            "Ingestion scheduler aktif (%s): sample tiap %d menit, agregasi tiap jam :00:30, min_samples=%d",
            settings.timezone_name,
            settings.sample_interval_min,
            settings.min_samples_per_hour,
        )
        try:
            scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            logger.info("Ingestion scheduler dihentikan")
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
