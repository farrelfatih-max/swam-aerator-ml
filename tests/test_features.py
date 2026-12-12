"""Feature engineering & kualitas data: tanpa leakage, dengan/tanpa aerator_status."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    align_features,
    build_features,
    build_targets,
    feature_columns,
    make_supervised,
    prepare_history,
    should_include_aerator,
)
from tests.conftest import make_rows


def test_no_leakage_future_changes_do_not_affect_past_features():
    hist = prepare_history(make_rows(80))
    feats = build_features(hist, include_aerator=True)
    cut = 50
    tampered = hist.copy()
    tampered.iloc[cut + 1 :, :3] = tampered.iloc[cut + 1 :, :3] * 3 + 10  # ubah masa depan drastis
    tampered.iloc[cut + 1 :, 3] = 1 - tampered.iloc[cut + 1 :, 3]
    feats_t = build_features(tampered, include_aerator=True)
    pd.testing.assert_frame_equal(feats.iloc[: cut + 1], feats_t.iloc[: cut + 1])


def test_targets_are_next_hour_and_not_in_features():
    hist = prepare_history(make_rows(60))
    X, Y = make_supervised(hist, include_aerator=True)
    for t in X.index[:5]:
        nxt = t + pd.Timedelta(hours=1)
        assert Y.loc[t, "do_level"] == hist.loc[nxt, "do_level"]
        # nilai t+1 tidak muncul sebagai fitur pada baris t
        assert X.loc[t, "do_level"] == hist.loc[t, "do_level"]
    assert X.index.max() < hist.index.max()  # baris terakhir tidak punya target


def test_lag_values_correct():
    hist = prepare_history(make_rows(60))
    feats = build_features(hist, include_aerator=False)
    t = hist.index[40]
    assert feats.loc[t, "temperature_lag24"] == hist.loc[t - pd.Timedelta(hours=24), "temperature"]
    assert feats.loc[t, "ph_level_lag3"] == hist.loc[t - pd.Timedelta(hours=3), "ph_level"]
    assert feats.loc[t, "do_level_delta1"] == pytest.approx(
        hist.loc[t, "do_level"] - hist.loc[t - pd.Timedelta(hours=1), "do_level"]
    )
    window = hist["do_level"].loc[t - pd.Timedelta(hours=2) : t]
    assert feats.loc[t, "do_level_roll3"] == pytest.approx(window.mean())
    assert feats.loc[t, "hour_sin"] == pytest.approx(np.sin(2 * np.pi * t.hour / 24))
    # 24 baris pertama belum punya lag24 -> 25 baris = minimal 1 baris fitur lengkap
    assert feats.iloc[:24].isna().any(axis=1).all()
    assert not feats.iloc[24].isna().any()


def test_with_aerator_column():
    hist = prepare_history(make_rows(40, with_aerator=True))
    assert should_include_aerator(hist)
    feats = build_features(hist)
    assert "aerator_status" in feats.columns
    assert set(feats["aerator_status"].unique()) <= {0.0, 1.0}


def test_without_aerator_column():
    hist = prepare_history(make_rows(40, with_aerator=False))
    assert not should_include_aerator(hist)
    feats = build_features(hist)
    assert "aerator_status" not in feats.columns
    assert list(feats.columns) == feature_columns(False)


def test_aerator_null_does_not_error():
    hist = prepare_history(make_rows(40, with_aerator=None))
    assert hist["aerator_status"].isna().all()
    feats = build_features(hist, include_aerator=True)  # model lama memakai aerator
    assert (feats["aerator_status"] == 0.0).all()
    aligned = align_features(build_features(hist, include_aerator=False), feature_columns(True))
    assert (aligned["aerator_status"] == 0.0).all()


def test_prepare_history_timezone_duplicates_and_ranges():
    rows = make_rows(5)
    rows.append({**rows[-1], "recorded_at": "2026-11-01 04:20:00", "do_level": 7.77})  # naive = WIB
    rows[1]["temperature"] = 55.0   # > 50
    rows[2]["do_level"] = float("inf")
    hist = prepare_history(rows, max_ffill_hours=0)
    assert str(hist.index.tz) == "Asia/Jakarta"
    assert len(hist) == 5
    assert hist.loc[pd.Timestamp("2026-11-01T04:00:00+07:00"), "do_level"] == 7.77  # duplikat -> terakhir
    assert np.isnan(hist["temperature"].iloc[1])
    assert np.isnan(hist["do_level"].iloc[2])


def test_prepare_history_utc_input_converted():
    rows = [{"recorded_at": "2026-11-01T00:00:00Z", "do_level": 6, "ph_level": 7, "temperature": 28}]
    hist = prepare_history(rows)
    assert hist.index[0] == pd.Timestamp("2026-11-01T07:00:00+07:00")
    assert hist.index[0].hour == 7


def test_prepare_history_missing_required_column():
    with pytest.raises(ValueError):
        prepare_history([{"recorded_at": "2026-11-01T00:00:00+07:00", "do_level": 6}])
