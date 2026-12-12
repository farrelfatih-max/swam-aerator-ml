"""Tes pipeline inference & fallback Naive Persistence."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from config.settings import FALLBACK_MODEL_VERSION, MIN_HISTORY_ROWS, SENSOR_COLUMNS
from src.features import InsufficientDataError, feature_columns, prepare_history
from src.model_store import ModelBundle, PersistenceRegressor, save_bundles
from src.predict import Predictor
from tests.conftest import make_rows

WIB = timezone(timedelta(hours=7))


def _save_dummy_bundles(models_dir: Path, include_aerator: bool = True, version: str = "v1.0-test") -> None:
    cols = feature_columns(include_aerator)
    bundles = {
        s: ModelBundle(
            target=s,
            model=PersistenceRegressor(source_column=s).fit(pd.DataFrame(columns=cols)),
            feature_columns=cols,
            model_version=version,
            trained_at="2026-11-30T00:00:00+07:00",
            data_source="csv",
            metrics={"algorithm": "naive_persistence"},
        )
        for s in SENSOR_COLUMNS
    }
    save_bundles(bundles, models_dir)


def test_predict_with_bundles_and_target_time(tmp_path):
    mdir = tmp_path / "models"
    _save_dummy_bundles(mdir, include_aerator=True, version="v1.0-test")
    predictor = Predictor(models_dir=mdir)
    assert predictor.model_loaded is True

    rows = make_rows(30, start="2026-11-01T00:00:00+07:00", with_aerator=True)
    now = datetime(2026, 11, 2, 6, 1, 0, tzinfo=WIB)
    payload = predictor.predict_raw(rows, now=now)

    assert payload["model_version"] == "v1.0-test"
    assert payload["predicted_at"] == "2026-11-02T06:01:00+07:00"
    # target_time = recorded_at baris terakhir (05:00) + 1 jam = 06:00, bukan predicted_at + 1 jam
    assert payload["target_time"] == "2026-11-02T06:00:00+07:00"
    assert set(payload["predictions"].keys()) == set(SENSOR_COLUMNS)
    assert payload["water_quality"] in {"Optimal", "Waspada", "Kritis"}
    assert isinstance(payload["alerts"], list)


def test_predict_without_aerator_column_or_null(tmp_path):
    mdir = tmp_path / "models"
    _save_dummy_bundles(mdir, include_aerator=True, version="v1.0-aer")
    predictor = Predictor(models_dir=mdir)

    # Tanpa kolom aerator_status sama sekali
    p1 = predictor.predict_raw(make_rows(30, with_aerator=False))
    assert p1["model_version"] == "v1.0-aer"

    # Dengan aerator_status = NULL
    p2 = predictor.predict_raw(make_rows(30, with_aerator=None))
    assert p2["model_version"] == "v1.0-aer"
    assert p1["predictions"] == p2["predictions"]


def test_fallback_when_model_missing(tmp_path):
    predictor = Predictor(models_dir=tmp_path / "empty_models")
    assert predictor.model_loaded is False
    rows = make_rows(30)
    payload = predictor.predict_raw(rows)
    assert payload["model_version"] == FALLBACK_MODEL_VERSION
    assert payload["predictions"]["do_level"] == rows[-1]["do_level"]
    assert payload["predictions"]["ph_level"] == rows[-1]["ph_level"]
    assert payload["predictions"]["temperature"] == rows[-1]["temperature"]


def test_fallback_when_history_under_min_rows(tmp_path):
    mdir = tmp_path / "models"
    _save_dummy_bundles(mdir)
    predictor = Predictor(models_dir=mdir)
    rows = make_rows(MIN_HISTORY_ROWS - 1)  # 24 baris (< 25)
    payload = predictor.predict_raw(rows)
    assert payload["model_version"] == FALLBACK_MODEL_VERSION
    assert payload["predictions"]["do_level"] == rows[-1]["do_level"]


def test_fallback_when_data_stale(tmp_path, monkeypatch):
    mdir = tmp_path / "models"
    _save_dummy_bundles(mdir)
    monkeypatch.setenv("ENFORCE_FRESHNESS", "true")
    monkeypatch.setenv("MAX_DATA_AGE_HOURS", "2")
    predictor = Predictor(models_dir=mdir)

    rows = make_rows(30, start="2026-11-01T00:00:00+07:00")  # terakhir 2026-11-02T05:00+07:00
    stale_now = datetime(2026, 11, 2, 8, 1, 0, tzinfo=WIB)   # umur 3 jam > 2 jam
    payload = predictor.predict_raw(rows, now=stale_now)
    assert payload["model_version"] == FALLBACK_MODEL_VERSION
    assert "jam" in (predictor.last_fallback_reason or "")


def test_fallback_when_feature_gap_exceeds_ffill(tmp_path):
    mdir = tmp_path / "models"
    _save_dummy_bundles(mdir, include_aerator=False)
    predictor = Predictor(models_dir=mdir)

    rows = make_rows(30)
    # Buang 3 jam berturut-turut di tengah sehingga lag/roll baris akhir menjadi NaN setelah ffill max 2 jam
    del rows[26:29]
    hist = prepare_history(rows, max_ffill_hours=2)
    payload = predictor.predict_history(hist)
    assert payload["model_version"] == FALLBACK_MODEL_VERSION


def test_empty_history_raises(tmp_path):
    predictor = Predictor(models_dir=tmp_path / "empty")
    with pytest.raises(InsufficientDataError):
        predictor.predict_raw([])
