"""Fixture bersama. Setiap tes berjalan dengan env terisolasi (folder sementara)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_dummy_data import generate  # noqa: E402

ISOLATED_VARS = [
    "DATA_SOURCE", "CSV_PATH", "CSV_PREDICTIONS_PATH", "DEMO_SHIFT_TO_NOW",
    "DATABASE_URL", "MODELS_DIR",
    "ENFORCE_FRESHNESS", "FIREBASE_DB_URL", "FIREBASE_CREDENTIALS_PATH",
    "FIREBASE_DEVICE_ID", "FIREBASE_PREDICTION_PATH", "SAMPLE_INTERVAL_MIN",
    "MIN_SAMPLES_PER_HOUR", "RETRAIN_API_KEY",
    "MAX_FFILL_HOURS", "MAX_DATA_AGE_HOURS",
]


@pytest.fixture(scope="session")
def dummy_df() -> pd.DataFrame:
    return generate()


@pytest.fixture(scope="session")
def dummy_csv(tmp_path_factory, dummy_df) -> Path:
    path = tmp_path_factory.mktemp("data") / "dummy_sensor_logs.csv"
    dummy_df.to_csv(path, index=False)
    return path


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path, dummy_csv):
    for var in ISOLATED_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DATA_SOURCE", "csv")
    monkeypatch.setenv("CSV_PATH", str(dummy_csv))
    monkeypatch.setenv("CSV_PREDICTIONS_PATH", str(tmp_path / "ml_predictions.csv"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("RETRAIN_API_KEY", "test-key")
    yield


def make_rows(
    n: int,
    start: str = "2026-11-01T00:00:00+07:00",
    with_aerator: bool | None = True,
    seed: int = 0,
) -> list[dict]:
    """Baris histori sintetis sederhana. with_aerator: True=bool, None=NULL, False=tanpa kolom."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(pd.Timestamp(start), periods=n, freq="h")
    rows = []
    for i, t in enumerate(ts):
        d = np.sin(2 * np.pi * (t.hour - 9) / 24)
        row = {
            "recorded_at": t.isoformat(),
            "do_level": round(6.2 + 1.5 * d + rng.normal(0, 0.1), 2),
            "ph_level": round(7.4 + 0.4 * d + rng.normal(0, 0.03), 2),
            "temperature": round(28 + 1.8 * d + rng.normal(0, 0.1), 2),
        }
        if with_aerator is True:
            row["aerator_status"] = bool(i % 5 == 0)
        elif with_aerator is None:
            row["aerator_status"] = None
        rows.append(row)
    return rows
