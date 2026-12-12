"""Rule engine: batas tepat di perbatasan zona, agregasi status, dan format alert."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.rules import RuleEngine


@pytest.fixture(scope="module")
def engine() -> RuleEngine:
    return RuleEngine()


@pytest.mark.parametrize(
    "value,expected",
    [
        (5.0, "Optimal"), (12.0, "Optimal"),
        (4.999999, "Waspada"), (4.99, "Waspada"), (3.5, "Waspada"),
        (3.499999, "Kritis"), (3.49, "Kritis"), (0.0, "Kritis"),
    ],
)
def test_do_boundaries(engine, value, expected):
    assert engine.classify_parameter("do_level", value) == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        (6.5, "Optimal"), (7.0, "Optimal"), (8.5, "Optimal"),
        (6.499999, "Waspada"), (6.495, "Waspada"), (6.0, "Waspada"),
        (8.500001, "Waspada"), (8.51, "Waspada"), (9.0, "Waspada"),
        (5.999999, "Kritis"), (9.000001, "Kritis"), (0.0, "Kritis"), (14.0, "Kritis"),
    ],
)
def test_ph_boundaries(engine, value, expected):
    assert engine.classify_parameter("ph_level", value) == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        (25.0, "Optimal"), (27.5, "Optimal"), (30.0, "Optimal"),
        (24.999999, "Waspada"), (24.95, "Waspada"), (22.0, "Waspada"),
        (30.000001, "Waspada"), (30.05, "Waspada"), (32.0, "Waspada"),
        (21.999999, "Kritis"), (32.000001, "Kritis"),
    ],
)
def test_temperature_boundaries(engine, value, expected):
    assert engine.classify_parameter("temperature", value) == expected


def test_no_gaps_continuous_sweep(engine):
    """Setiap nilai pada grid halus menghasilkan tepat satu status valid (tanpa celah)."""
    for name, (lo, hi) in {"do_level": (0, 20), "ph_level": (0, 14), "temperature": (0, 50)}.items():
        for v in np.arange(lo, hi, 0.0005):
            assert engine.classify_parameter(name, float(v)) in {"Optimal", "Waspada", "Kritis"}


def test_overall_status_priority(engine):
    assert engine.evaluate({"do_level": 6, "ph_level": 7.2, "temperature": 28})[0] == "Optimal"
    assert engine.evaluate({"do_level": 4.65, "ph_level": 7.2, "temperature": 28})[0] == "Waspada"
    assert engine.evaluate({"do_level": 4.65, "ph_level": 5.5, "temperature": 28})[0] == "Kritis"


def test_alert_messages_indonesian(engine):
    status, alerts, per = engine.evaluate({"do_level": 4.65, "ph_level": 7.35, "temperature": 28.4})
    assert status == "Waspada"
    assert alerts == ["DO diprediksi turun ke zona Waspada (4.65 mg/L)"]
    _, alerts, _ = engine.evaluate({"do_level": 3.2, "ph_level": 8.7, "temperature": 21.5})
    # Kritis ditampilkan lebih dulu
    assert alerts == [
        "DO diprediksi turun ke zona Kritis (3.20 mg/L)",
        "Suhu diprediksi turun ke zona Kritis (21.50 °C)",
        "pH diprediksi naik ke zona Waspada (8.70)",
    ]


def test_invalid_value_raises(engine):
    with pytest.raises(ValueError):
        engine.classify_parameter("do_level", math.nan)
    with pytest.raises(KeyError):
        engine.evaluate({"do_level": 6.0, "ph_level": 7.0})


def test_config_requires_single_optimal_band():
    bad = {"parameters": {"x": {"bands": [{"status": "Waspada", "min": 0, "max": 1}]}}}
    with pytest.raises(ValueError):
        RuleEngine(bad)
