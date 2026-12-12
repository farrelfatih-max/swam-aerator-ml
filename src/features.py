"""Preprocessing, kualitas data, dan feature engineering.

Kualitas data (``prepare_history``):
  1. ``recorded_at`` dinormalisasi ke Asia/Jakarta (timestamp naive dianggap WIB),
     dibulatkan ke bawah per jam, duplikat dalam jam yang sama -> ambil yang terakhir.
  2. Validasi rentang fisik (DO 0-20, pH 0-14, suhu 0-50); di luar rentang -> NaN + warning.
  3. Reindex per jam (jam yang hilang muncul sebagai NaN).
  4. Forward-fill maksimal ``MAX_FFILL_HOURS`` (default 2) jam; celah lebih panjang tetap NaN.

Fitur untuk prediksi t+1 (semua dihitung dari data <= t, tanpa leakage):
  * nilai saat ini x_t dan lag x_{t-1}, x_{t-2}, x_{t-3}, x_{t-24}
  * delta x_t - x_{t-1}
  * rolling mean 3 jam (t-2..t)
  * hour_sin / hour_cos dari jam t
  * aerator_status pada t (0/1), opsional
"""
from __future__ import annotations

import logging
import math
from datetime import datetime, tzinfo
from typing import Iterable

import numpy as np
import pandas as pd

from config.settings import (
    MIN_HISTORY_ROWS,
    SENSOR_COLUMNS,
    VALID_RANGES,
    get_settings,
)

logger = logging.getLogger(__name__)

LAGS: tuple[int, ...] = (1, 2, 3, 24)
ROLL_WINDOW = 3
AERATOR_COL = "aerator_status"
HISTORY_COLUMNS = list(SENSOR_COLUMNS) + [AERATOR_COL]
# Minimal proporsi aerator_status non-NULL di data training agar dipakai sebagai fitur.
AERATOR_MIN_COVERAGE = 0.5


class InsufficientDataError(ValueError):
    """Tidak ada data sensor valid sama sekali untuk diprediksi."""


# ----------------------------------------------------------------------------
# Kualitas data
# ----------------------------------------------------------------------------
def to_local_ts(value, tz: tzinfo | None = None) -> pd.Timestamp:
    """Konversi nilai waktu apa pun ke Timestamp Asia/Jakarta (naive dianggap WIB)."""
    tz = tz or get_settings().tz
    if value is None:
        return pd.NaT
    ts = pd.Timestamp(value)
    if ts is pd.NaT or pd.isna(ts):
        return pd.NaT
    return ts.tz_localize(tz) if ts.tzinfo is None else ts.tz_convert(tz)


def _to_aerator(value) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "on", "t", "yes"}:
            return 1.0
        if v in {"false", "0", "off", "f", "no"}:
            return 0.0
        return np.nan
    try:
        f = float(value)
    except (TypeError, ValueError):
        return np.nan
    if math.isnan(f):
        return np.nan
    return 1.0 if f >= 0.5 else 0.0


def empty_history() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz=get_settings().tz, name="recorded_at")
    return pd.DataFrame({c: pd.Series(dtype=float) for c in HISTORY_COLUMNS}, index=idx)


def prepare_history(
    raw: pd.DataFrame | Iterable[dict],
    *,
    max_ffill_hours: int | None = None,
    tz: tzinfo | None = None,
) -> pd.DataFrame:
    """Bersihkan histori mentah -> DataFrame per jam ber-index ``recorded_at`` (tz WIB)."""
    settings = get_settings()
    tz = tz or settings.tz
    max_ffill_hours = settings.max_ffill_hours if max_ffill_hours is None else max_ffill_hours

    df = raw.copy() if isinstance(raw, pd.DataFrame) else pd.DataFrame(list(raw))
    if df.empty:
        return empty_history()
    missing = [c for c in ("recorded_at", *SENSOR_COLUMNS) if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ada di histori: {missing}")

    df["recorded_at"] = [to_local_ts(v, tz) for v in df["recorded_at"]]
    n_bad_ts = int(df["recorded_at"].isna().sum())
    if n_bad_ts:
        logger.warning("Membuang %d baris dengan recorded_at tidak valid", n_bad_ts)
        df = df[df["recorded_at"].notna()]
    if df.empty:
        return empty_history()

    for col in SENSOR_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        lo, hi = VALID_RANGES[col]
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi) | ~np.isfinite(df[col]))
        if bad.any():
            logger.warning(
                "%d nilai %s di luar rentang valid [%s, %s] -> dianggap hilang", int(bad.sum()), col, lo, hi
            )
            df.loc[bad, col] = np.nan

    if AERATOR_COL in df.columns:
        df[AERATOR_COL] = [_to_aerator(v) for v in df[AERATOR_COL]]
    else:
        df[AERATOR_COL] = np.nan

    df["recorded_at"] = pd.DatetimeIndex(df["recorded_at"]).floor("h")
    df = (
        df.sort_values("recorded_at", kind="stable")
        .drop_duplicates("recorded_at", keep="last")
        .set_index("recorded_at")[HISTORY_COLUMNS]
    )
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h", name="recorded_at")
    n_missing_hours = len(full_idx) - len(df)
    if n_missing_hours:
        logger.warning("Ada %d jam hilang di histori; forward-fill maks %d jam", n_missing_hours, max_ffill_hours)
    df = df.reindex(full_idx)
    if max_ffill_hours > 0:
        df = df.ffill(limit=max_ffill_hours)
    df.index.name = "recorded_at"
    return df


def data_age_hours(history: pd.DataFrame, now: datetime) -> float:
    """Umur baris terakhir relatif terhadap ``now`` dalam jam."""
    last = history.index.max()
    now_ts = to_local_ts(now, history.index.tz or get_settings().tz)
    return (now_ts - last).total_seconds() / 3600.0


# ----------------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------------
def feature_columns(include_aerator: bool) -> list[str]:
    cols: list[str] = []
    for s in SENSOR_COLUMNS:
        cols.append(s)
        cols += [f"{s}_lag{k}" for k in LAGS]
        cols += [f"{s}_delta1", f"{s}_roll{ROLL_WINDOW}"]
    cols += ["hour_sin", "hour_cos"]
    if include_aerator:
        cols.append(AERATOR_COL)
    return cols


def should_include_aerator(history: pd.DataFrame) -> bool:
    if AERATOR_COL not in history.columns or len(history) == 0:
        return False
    return float(history[AERATOR_COL].notna().mean()) >= AERATOR_MIN_COVERAGE


def build_features(history: pd.DataFrame, include_aerator: bool | None = None) -> pd.DataFrame:
    """Fitur untuk setiap jam t (baris dengan histori kurang berisi NaN).

    ``history`` harus keluaran ``prepare_history`` (index per jam berurutan).
    """
    if include_aerator is None:
        include_aerator = should_include_aerator(history)
    out = pd.DataFrame(index=history.index)
    for s in SENSOR_COLUMNS:
        x = history[s]
        out[s] = x
        for k in LAGS:
            out[f"{s}_lag{k}"] = x.shift(k)
        out[f"{s}_delta1"] = x - x.shift(1)
        out[f"{s}_roll{ROLL_WINDOW}"] = x.rolling(ROLL_WINDOW, min_periods=ROLL_WINDOW).mean()
    hours = history.index.hour.to_numpy()
    out["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hours / 24)
    if include_aerator:
        if AERATOR_COL in history.columns:
            aer = history[AERATOR_COL].astype(float)
        else:
            aer = pd.Series(np.nan, index=history.index)
        if aer.isna().any():
            logger.info("aerator_status NULL pada %d baris -> diisi 0 (OFF)", int(aer.isna().sum()))
        out[AERATOR_COL] = aer.fillna(0.0)
    return out[feature_columns(include_aerator)]


def build_targets(history: pd.DataFrame) -> pd.DataFrame:
    """Target y_{t+1} untuk setiap baris t (shift -1 pada grid per jam)."""
    return history[list(SENSOR_COLUMNS)].shift(-1)


def make_supervised(
    history: pd.DataFrame, include_aerator: bool | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = build_features(history, include_aerator)
    Y = build_targets(history)
    mask = X.notna().all(axis=1) & Y.notna().all(axis=1)
    return X[mask], Y[mask]


def align_features(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Susun ulang kolom sesuai ``feature_columns`` bundle; kolom yang tidak ada ->
    aerator_status diisi 0, kolom lain NaN (akan memicu fallback)."""
    aligned = features.reindex(columns=columns)
    if AERATOR_COL in columns and AERATOR_COL not in features.columns:
        logger.warning("Model memakai aerator_status tetapi input tidak memilikinya -> diisi 0")
        aligned[AERATOR_COL] = 0.0
    return aligned


def has_min_history(history: pd.DataFrame) -> bool:
    return len(history) >= MIN_HISTORY_ROWS
