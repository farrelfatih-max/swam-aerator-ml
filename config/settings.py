"""Konfigurasi terpusat berbasis environment variable (.env).

Semua modul memanggil ``get_settings()`` sehingga perubahan env (misalnya di pytest
via ``monkeypatch.setenv``) langsung terbaca tanpa perlu re-import.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)

# ---- Konstanta domain (sengaja tidak bisa diubah lewat env) -----------------
SENSOR_COLUMNS: tuple[str, ...] = ("do_level", "ph_level", "temperature")
OPTIONAL_COLUMNS: tuple[str, ...] = ("aerator_status",)
# Lag terjauh = t-24, sehingga butuh 25 baris (t, t-1, ..., t-24) untuk 1 baris fitur.
MIN_HISTORY_ROWS: int = 25
# Worker / API menarik 48 baris terakhir (2 hari) dari DataAdapter.
HISTORY_FETCH_ROWS: int = 48
# Rentang fisik valid sensor; nilai di luar rentang dianggap pembacaan rusak (NaN).
VALID_RANGES: dict[str, tuple[float, float]] = {
    "do_level": (0.0, 20.0),
    "ph_level": (0.0, 14.0),
    "temperature": (0.0, 50.0),
}
MODEL_FILES: dict[str, str] = {
    "do_level": "do_model.joblib",
    "ph_level": "ph_model.joblib",
    "temperature": "temp_model.joblib",
}
FALLBACK_MODEL_VERSION = "fallback-persistence"


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _path(name: str, default: str) -> Path:
    p = Path(_env(name, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class Settings:
    data_source: str
    csv_path: Path
    csv_predictions_path: Path
    demo_shift_to_now: bool
    database_url: str | None
    models_dir: Path
    thresholds_path: Path
    model_version_base: str
    timezone_name: str
    max_ffill_hours: int
    max_data_age_hours: float
    enforce_freshness: bool
    worker_minute: int
    worker_max_retries: int
    worker_retry_delay_seconds: int
    retrain_api_key: str | None
    firebase_db_url: str | None
    firebase_credentials_path: Path | None
    firebase_device_id: str
    firebase_prediction_path: str
    sample_interval_min: int
    min_samples_per_hour: int
    log_level: str

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)

    @property
    def metrics_path(self) -> Path:
        return self.models_dir / "metrics.json"

    @property
    def firebase_path(self) -> str:
        return self.firebase_prediction_path.format(device_id=self.firebase_device_id).strip("/")

    @property
    def firebase_enabled(self) -> bool:
        return bool(
            self.firebase_db_url
            and self.firebase_credentials_path
            and self.firebase_credentials_path.is_file()
        )


def get_settings() -> Settings:
    data_source = (_env("DATA_SOURCE", "csv") or "csv").lower()
    if data_source not in {"csv", "postgres"}:
        raise ValueError(f"DATA_SOURCE tidak dikenal: {data_source!r} (pilih csv|postgres)")
    cred = _env("FIREBASE_CREDENTIALS_PATH")
    cred_path = None
    if cred:
        cred_path = Path(cred) if Path(cred).is_absolute() else PROJECT_ROOT / cred
    return Settings(
        data_source=data_source,
        csv_path=_path("CSV_PATH", "data/dummy_sensor_logs.csv"),
        csv_predictions_path=_path("CSV_PREDICTIONS_PATH", "data/ml_predictions.csv"),
        demo_shift_to_now=_bool(_env("DEMO_SHIFT_TO_NOW"), default=False),
        database_url=_env("DATABASE_URL"),
        models_dir=_path("MODELS_DIR", "models"),
        thresholds_path=_path("THRESHOLDS_PATH", "config/thresholds.json"),
        model_version_base=_env("MODEL_VERSION_BASE", "v1.0"),
        timezone_name=_env("TIMEZONE", "Asia/Jakarta"),
        max_ffill_hours=int(_env("MAX_FFILL_HOURS", "2")),
        max_data_age_hours=float(_env("MAX_DATA_AGE_HOURS", "2")),
        # Default: aktif untuk postgres (real-time), nonaktif untuk csv (replay data dummy lampau).
        enforce_freshness=_bool(_env("ENFORCE_FRESHNESS"), default=data_source == "postgres"),
        worker_minute=int(_env("WORKER_MINUTE", "1")),
        worker_max_retries=int(_env("WORKER_MAX_RETRIES", "3")),
        worker_retry_delay_seconds=int(_env("WORKER_RETRY_DELAY_SECONDS", "120")),
        retrain_api_key=_env("RETRAIN_API_KEY"),
        firebase_db_url=_env("FIREBASE_DB_URL"),
        firebase_credentials_path=cred_path,
        firebase_device_id=_env("FIREBASE_DEVICE_ID", "swarm01") or "swarm01",
        firebase_prediction_path=_env(
            "FIREBASE_PREDICTION_PATH", "devices/{device_id}/prediction"
        ) or "devices/{device_id}/prediction",
        sample_interval_min=int(_env("SAMPLE_INTERVAL_MIN", "5")),
        min_samples_per_hour=int(_env("MIN_SAMPLES_PER_HOUR", "6")),
        log_level=_env("LOG_LEVEL", "INFO").upper(),
    )
