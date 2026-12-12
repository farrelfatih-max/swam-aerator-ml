"""Fase 2 — DataAdapter PostgreSQL (SQLAlchemy + psycopg2-binary).

* HANYA membaca ``sensor_logs`` (penulisan dilakukan sistem ingestion lain).
* Menulis ``ml_predictions`` dengan upsert ``ON CONFLICT (target_time) DO UPDATE``.
* Kolom ``aerator_status`` dideteksi saat runtime; jika tidak ada, kode tetap jalan.
* Dialek SQLite juga didukung khusus untuk pengujian otomatis (pytest).
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import Engine

from config.settings import SENSOR_COLUMNS, get_settings
from src.adapters.base import DataAdapter
from src.adapters.db_schema import ml_predictions
from src.features import to_local_ts

logger = logging.getLogger(__name__)


class PostgresAdapter(DataAdapter):
    name = "postgres"

    def __init__(self, database_url: str | None = None, engine: Engine | None = None):
        if engine is None:
            url = database_url or get_settings().database_url
            if not url:
                raise ValueError("DATABASE_URL belum diisi untuk DATA_SOURCE=postgres")
            engine = sa.create_engine(url, pool_pre_ping=True, future=True)
        self.engine = engine
        self._sensor_columns: list[str] | None = None

    # ------------------------------------------------------------------ read
    def _available_sensor_columns(self) -> list[str]:
        if self._sensor_columns is None:
            existing = {c["name"] for c in sa.inspect(self.engine).get_columns("sensor_logs")}
            wanted = ["recorded_at", *SENSOR_COLUMNS, "aerator_status"]
            missing = [c for c in wanted[:-1] if c not in existing]
            if missing:
                raise RuntimeError(f"Tabel sensor_logs tidak memiliki kolom wajib: {missing}")
            if "aerator_status" not in existing:
                logger.info("Kolom aerator_status tidak ada di sensor_logs; fitur aerator dilewati")
            self._sensor_columns = [c for c in wanted if c in existing]
        return self._sensor_columns

    def fetch_raw(self, limit: int | None = None) -> pd.DataFrame:
        cols = self._available_sensor_columns()
        t = sa.table("sensor_logs", *[sa.column(c) for c in cols])
        stmt = sa.select(*[t.c[c] for c in cols]).order_by(t.c.recorded_at.desc())
        if limit is not None:
            stmt = stmt.limit(limit)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        df = pd.DataFrame([dict(r) for r in rows], columns=cols)
        return df.iloc[::-1].reset_index(drop=True)

    # ----------------------------------------------------------------- write
    def _insert(self):
        dialect = self.engine.dialect.name
        if dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert
        elif dialect == "sqlite":
            from sqlalchemy.dialects.sqlite import insert
        else:  # pragma: no cover
            raise NotImplementedError(f"Upsert belum didukung untuk dialek {dialect}")
        return insert

    def save_prediction(self, payload: dict[str, Any]) -> None:
        tz = get_settings().tz
        values = {
            "predicted_at": to_local_ts(payload["predicted_at"], tz).to_pydatetime(),
            "target_time": to_local_ts(payload["target_time"], tz).to_pydatetime(),
            "pred_do": float(payload["predictions"]["do_level"]),
            "pred_ph": float(payload["predictions"]["ph_level"]),
            "pred_temp": float(payload["predictions"]["temperature"]),
            "water_quality": payload["water_quality"],
            "alerts": list(payload["alerts"]),
            "model_version": payload.get("model_version"),
        }
        insert = self._insert()
        stmt = insert(ml_predictions).values(**values)
        stmt = stmt.on_conflict_do_update(
            index_elements=["target_time"],
            set_={k: stmt.excluded[k] for k in values if k != "target_time"},
        )
        with self.engine.begin() as conn:
            conn.execute(stmt)

    def get_latest_prediction(self) -> dict[str, Any] | None:
        stmt = sa.select(ml_predictions).order_by(ml_predictions.c.predicted_at.desc()).limit(1)
        with self.engine.connect() as conn:
            r = conn.execute(stmt).mappings().first()
        if r is None:
            return None
        tz = get_settings().tz
        return {
            "predicted_at": to_local_ts(r["predicted_at"], tz).isoformat(),
            "target_time": to_local_ts(r["target_time"], tz).isoformat(),
            "predictions": {
                "do_level": r["pred_do"],
                "ph_level": r["pred_ph"],
                "temperature": r["pred_temp"],
            },
            "water_quality": r["water_quality"],
            "alerts": list(r["alerts"] or []),
            "model_version": r["model_version"],
        }
