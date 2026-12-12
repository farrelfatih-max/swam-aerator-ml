"""Sinkronisasi ``latest_prediction`` ke Firebase Realtime Database (opsional).

Aktif hanya jika env ``FIREBASE_DB_URL`` DAN ``FIREBASE_CREDENTIALS_PATH`` (file
service account JSON) terisi. Semua error ditangkap & di-log: kegagalan Firebase
tidak boleh menggagalkan penyimpanan ke PostgreSQL / alur worker.
"""
from __future__ import annotations

import logging
from typing import Any

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)
_APP_NAME = "swam-aerator-ml"


class FirebaseSync:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._app = None

    @property
    def enabled(self) -> bool:
        return self.settings.firebase_enabled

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
        """Timpa node ``FIREBASE_PATH`` (default ``latest_prediction``). Return True jika sukses."""
        if not self.enabled:
            logger.debug("Firebase sync nonaktif (FIREBASE_DB_URL / kredensial belum diisi)")
            return False
        try:
            from firebase_admin import db

            db.reference(self.settings.firebase_path, app=self._get_app()).set(payload)
            logger.info("latest_prediction tersinkron ke Firebase (%s)", self.settings.firebase_path)
            return True
        except Exception:  # noqa: BLE001 - Firebase tidak boleh menggagalkan alur utama
            logger.exception("Gagal sinkron ke Firebase; diabaikan")
            return False
