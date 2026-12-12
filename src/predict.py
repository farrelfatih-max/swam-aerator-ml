"""Pipeline inference 1-step-ahead (t+1) + rule engine.

Fallback Naive Persistence (model_version = "fallback-persistence") dipakai jika:
  * artefak model belum ada / rusak,
  * histori bersih < MIN_HISTORY_ROWS (25) baris,
  * baris terakhir lebih tua dari MAX_DATA_AGE_HOURS (bila ENFORCE_FRESHNESS aktif),
  * fitur baris terakhir tidak lengkap (mis. celah data > batas forward-fill).

target_time = recorded_at baris terakhir + 1 jam (Asia/Jakarta).

Jalankan:  python -m src.predict
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from config.settings import (
    FALLBACK_MODEL_VERSION,
    HISTORY_FETCH_ROWS,
    MIN_HISTORY_ROWS,
    SENSOR_COLUMNS,
    VALID_RANGES,
    get_settings,
)
from src import setup_logging
from src.features import (
    AERATOR_COL,
    InsufficientDataError,
    align_features,
    build_features,
    data_age_hours,
    prepare_history,
    to_local_ts,
)
from src.model_store import ModelBundle, load_bundles
from src.rules import RuleEngine

logger = logging.getLogger(__name__)


def _iso(ts: datetime | pd.Timestamp) -> str:
    return pd.Timestamp(ts).floor("s").isoformat()


class Predictor:
    """Memegang bundle model di memori; thread-safe untuk reload saat retrain."""

    def __init__(self, models_dir: Path | None = None, engine: RuleEngine | None = None):
        self.models_dir = Path(models_dir) if models_dir else get_settings().models_dir
        self.engine = engine or RuleEngine()
        self._lock = threading.RLock()
        self.bundles: dict[str, ModelBundle] | None = None
        self.last_payload: dict[str, Any] | None = None
        self.last_fallback_reason: str | None = None
        self.reload()

    # ------------------------------------------------------------------
    def reload(self) -> bool:
        bundles = load_bundles(self.models_dir)
        with self._lock:
            self.bundles = bundles
        if bundles:
            logger.info("Model dimuat: %s", self.model_version)
        return bundles is not None

    @property
    def model_loaded(self) -> bool:
        return self.bundles is not None

    @property
    def model_version(self) -> str | None:
        if not self.bundles:
            return None
        versions = sorted({b.model_version for b in self.bundles.values()})
        return versions[0] if len(versions) == 1 else "+".join(versions)

    @property
    def model_data_source(self) -> str | None:
        if not self.bundles:
            return None
        return next(iter(self.bundles.values())).data_source

    # ------------------------------------------------------------------
    @staticmethod
    def _persistence(history: pd.DataFrame) -> dict[str, float]:
        preds = {}
        for s in SENSOR_COLUMNS:
            valid = history[s].dropna()
            if valid.empty:
                raise InsufficientDataError(f"Tidak ada nilai {s} yang valid di histori")
            preds[s] = float(valid.iloc[-1])
        return preds

    def _model_predict(self, history: pd.DataFrame, bundles: dict[str, ModelBundle]) -> dict[str, float] | str:
        """Prediksi model; return string alasan jika harus fallback."""
        preds: dict[str, float] = {}
        cache: dict[bool, pd.DataFrame] = {}
        for target, bundle in bundles.items():
            use_aer = AERATOR_COL in bundle.feature_columns
            if use_aer not in cache:
                cache[use_aer] = build_features(history, include_aerator=use_aer)
            row = align_features(cache[use_aer].iloc[[-1]], bundle.feature_columns)
            if row.isna().any(axis=None):
                missing = row.columns[row.isna().iloc[0]].tolist()
                return f"fitur baris terakhir tidak lengkap ({', '.join(missing[:5])}...)"
            preds[target] = float(bundle.model.predict(row)[0])
        return preds

    def predict_history(self, history: pd.DataFrame, now: datetime | None = None) -> dict[str, Any]:
        """``history`` = keluaran ``prepare_history`` (index per jam, tz WIB)."""
        settings = get_settings()
        now_ts = to_local_ts(now or datetime.now(settings.tz), settings.tz)
        if history is None or history.empty:
            raise InsufficientDataError("Histori sensor kosong")
        if history[list(SENSOR_COLUMNS)].dropna(how="all").empty:
            raise InsufficientDataError("Histori tidak memiliki nilai sensor valid")

        last_ts = history.index.max()
        target_time = last_ts + timedelta(hours=1)
        with self._lock:
            bundles = self.bundles

        reason: str | None = None
        preds: dict[str, float] | None = None
        if bundles is None:
            reason = "artefak model belum tersedia"
        elif len(history) < MIN_HISTORY_ROWS:
            reason = f"histori hanya {len(history)} baris (< {MIN_HISTORY_ROWS})"
        elif settings.enforce_freshness and (age := data_age_hours(history, now_ts)) > settings.max_data_age_hours:
            reason = f"data terakhir ({_iso(last_ts)}) sudah {age:.1f} jam (> {settings.max_data_age_hours} jam)"
        else:
            result = self._model_predict(history, bundles)
            if isinstance(result, str):
                reason = result
            else:
                preds = result

        if preds is None:
            logger.warning("Prediksi model ditolak -> fallback persistence: %s", reason)
            preds = self._persistence(history)
            version = FALLBACK_MODEL_VERSION
        else:
            version = self.model_version or FALLBACK_MODEL_VERSION

        rounded = {}
        for s in SENSOR_COLUMNS:
            lo, hi = VALID_RANGES[s]
            rounded[s] = round(min(max(preds[s], lo), hi), 2)
        status, alerts, _ = self.engine.evaluate(rounded)
        payload = {
            "predicted_at": _iso(now_ts),
            "target_time": _iso(target_time),
            "predictions": rounded,
            "water_quality": status,
            "alerts": alerts,
            "model_version": version,
        }
        with self._lock:
            self.last_payload = payload
            self.last_fallback_reason = reason
        return payload

    def predict_raw(self, rows: pd.DataFrame | Iterable[dict], now: datetime | None = None) -> dict[str, Any]:
        return self.predict_history(prepare_history(rows), now=now)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prediksi kualitas air 1 jam ke depan")
    parser.add_argument("--save", action="store_true", help="simpan ke ml_predictions & Firebase")
    args = parser.parse_args()
    setup_logging()
    from src.adapters import get_adapter

    adapter = get_adapter()
    predictor = Predictor()
    payload = predictor.predict_history(adapter.get_history(HISTORY_FETCH_ROWS))
    if args.save:
        from src.worker import persist_payload

        persist_payload(payload, adapter)
    try:
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except AttributeError:  # pragma: no cover
        pass
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
