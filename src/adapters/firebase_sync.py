"""Sinkronisasi payload prediksi datar ke Firebase Realtime Database (opsional).

Menulis payload datar yang kompatibel dengan frontend Next.js ke node
``devices/{device_id}/prediction`` (terkonfigurasi lewat ``FIREBASE_DEVICE_ID`` dan
``FIREBASE_PREDICTION_PATH``) dengan ``set()`` yang menimpa node.

Aktif hanya jika env ``FIREBASE_DB_URL`` DAN ``FIREBASE_CREDENTIALS_PATH`` (file
service account JSON) terisi. Semua error ditangkap & di-log: kegagalan Firebase
tidak boleh menggagalkan penyimpanan ke PostgreSQL / alur worker.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)
_APP_NAME = "swam-aerator-ml"
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_WIB = timezone(timedelta(hours=7))
DEFAULT_HORIZON_MIN = 60


def _parse_to_tz(value: str | datetime, tz: ZoneInfo | timezone = _WIB) -> datetime:
    """Parse timestamp string/datetime dan konversi ke zona waktu target."""
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def _to_epoch_ms(dt: datetime) -> int:
    """Konversi datetime sadar zona waktu ke epoch milidetik (int)."""
    return (dt - _EPOCH) // timedelta(milliseconds=1)


def build_firebase_payload(
    payload: dict[str, Any], tz: ZoneInfo | timezone = _WIB
) -> dict[str, Any]:
    """Bentuk payload datar Firebase RTDB yang kompatibel dengan web Next.js."""
    preds = payload["predictions"]
    predicted_raw = payload.get("predicted_at")
    predicted_dt = _parse_to_tz(predicted_raw, tz) if predicted_raw else datetime.now(tz)
    target_dt = _parse_to_tz(payload["target_time"], tz)
    return {
        "do_next": float(preds["do_level"]),
        "ph_next": float(preds["ph_level"]),
        "temp_next": float(preds["temperature"]),
        "horizon_min": DEFAULT_HORIZON_MIN,
        "model": str(payload["model_version"]),
        "ts": _to_epoch_ms(predicted_dt),
        "target_ts": _to_epoch_ms(target_dt),
        "water_quality": str(payload["water_quality"]),
        "alerts": list(payload.get("alerts") or []),
        "predicted_at": predicted_dt.isoformat(timespec="seconds"),
        "target_time": target_dt.isoformat(timespec="seconds"),
    }


class FirebaseSync:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._app = None

    @property
    def enabled(self) -> bool:
        return self.settings.firebase_enabled

    @property
    def target_path(self) -> str:
        return self.settings.firebase_path

    def _disabled_reason(self) -> str:
        if not self.settings.firebase_db_url:
            return "FIREBASE_DB_URL kosong"
        if not self.settings.firebase_credentials_path:
            return "FIREBASE_CREDENTIALS_PATH kosong"
        return f"file kredensial tidak ditemukan ({self.settings.firebase_credentials_path})"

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

    def push_latest(self, payload: dict[str, Any]) -> bool:
        """Timpa node ``devices/{device_id}/prediction`` dengan ``set()``. Return True jika sukses."""
        if not self.enabled:
            logger.info("Firebase: dilewati karena %s", self._disabled_reason())
            return False
        try:
            from firebase_admin import db

            fb_payload = build_firebase_payload(payload, tz=self.settings.tz)
            path = self.target_path
            db.reference(path, app=self._get_app()).set(fb_payload)
            logger.info("Firebase: tertulis ke %s", path)
            return True
        except Exception:  # noqa: BLE001 - Firebase tidak boleh menggagalkan alur utama
            logger.exception("Gagal sinkron ke Firebase; diabaikan")
            return False
