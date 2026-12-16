"""Fase 1 — DataAdapter berbasis file CSV dummy.

Arsip prediksi (pengganti tabel ml_predictions) disimpan di ``CSV_PREDICTIONS_PATH``
dengan upsert berdasarkan target_time dan penulisan atomik (file sementara + os.replace).
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from config.settings import get_settings
from src.adapters.base import DataAdapter
from src.features import to_local_ts

logger = logging.getLogger(__name__)

DEMO_SHIFT_WARNING = "Mode demo: timestamp data digeser ke waktu sekarang"

PREDICTION_COLUMNS = [
    "predicted_at", "target_time", "pred_do", "pred_ph", "pred_temp",
    "water_quality", "alerts", "model_version",
]


def _now(tz) -> datetime:
    return datetime.now(tz)


class CSVAdapter(DataAdapter):
    name = "csv"

    def __init__(
        self,
        csv_path: str | Path | None = None,
        predictions_path: str | Path | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ):
        settings = get_settings()
        self.csv_path = Path(csv_path) if csv_path else settings.csv_path
        self.predictions_path = Path(predictions_path) if predictions_path else settings.csv_predictions_path
        self._now_fn = now_fn

    # ------------------------------------------------------------------ read
    def fetch_raw(self, limit: int | None = None) -> pd.DataFrame:
        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"CSV sensor tidak ditemukan: {self.csv_path}. Jalankan scripts/generate_dummy_data.py"
            )
        df = pd.read_csv(self.csv_path)
        if df.empty:
            return df
        settings = get_settings()
        tz = settings.tz
        order = pd.Series([to_local_ts(v, tz) for v in df["recorded_at"]], index=df.index)
        sorted_idx = order.sort_values(kind="stable").index
        df = df.loc[sorted_idx].reset_index(drop=True)
        order = order.loc[sorted_idx].reset_index(drop=True)
        if limit is not None:
            df = df.tail(limit).reset_index(drop=True)
            order = order.tail(limit).reset_index(drop=True)
        if settings.demo_shift_to_now and settings.data_source == "csv":
            valid_ts = order.dropna()
            if not valid_ts.empty:
                current_now = self._now_fn() if self._now_fn is not None else _now(tz)
                anchor_hour = to_local_ts(current_now, tz).floor("h")
                offset = anchor_hour - valid_ts.max().floor("h")
                logger.warning(DEMO_SHIFT_WARNING)
                df["recorded_at"] = [
                    (t.floor("h") + offset).isoformat() if pd.notna(t) else raw
                    for t, raw in zip(order, df["recorded_at"])
                ]
        return df

    # ----------------------------------------------------------------- write
    def save_prediction(self, payload: dict[str, Any]) -> None:
        row = {
            "predicted_at": payload["predicted_at"],
            "target_time": payload["target_time"],
            "pred_do": payload["predictions"]["do_level"],
            "pred_ph": payload["predictions"]["ph_level"],
            "pred_temp": payload["predictions"]["temperature"],
            "water_quality": payload["water_quality"],
            "alerts": json.dumps(payload["alerts"], ensure_ascii=False),
            "model_version": payload.get("model_version"),
        }
        new = pd.DataFrame([row])[PREDICTION_COLUMNS]
        if self.predictions_path.is_file():
            existing = pd.read_csv(self.predictions_path, dtype=str)
            existing = existing[existing["target_time"] != row["target_time"]]
            out = pd.concat([existing, new], ignore_index=True) if not existing.empty else new
        else:
            out = new
        out = out[PREDICTION_COLUMNS]
        self.predictions_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.predictions_path.with_suffix(self.predictions_path.suffix + ".tmp")
        out.to_csv(tmp, index=False, encoding="utf-8")
        os.replace(tmp, self.predictions_path)

    def get_latest_prediction(self) -> dict[str, Any] | None:
        if not self.predictions_path.is_file():
            return None
        df = pd.read_csv(self.predictions_path, dtype=str, encoding="utf-8")
        if df.empty:
            return None
        tz = get_settings().tz
        df["_ts"] = [to_local_ts(v, tz) for v in df["predicted_at"]]
        r = df.sort_values("_ts").iloc[-1]
        return {
            "predicted_at": r["predicted_at"],
            "target_time": r["target_time"],
            "predictions": {
                "do_level": float(r["pred_do"]),
                "ph_level": float(r["pred_ph"]),
                "temperature": float(r["pred_temp"]),
            },
            "water_quality": r["water_quality"],
            "alerts": json.loads(r["alerts"]) if isinstance(r["alerts"], str) else [],
            "model_version": r.get("model_version"),
        }
