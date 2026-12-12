"""Tahap 2 — Rule Engine penilaian kualitas air berbasis tabel ``config/thresholds.json``.

Setiap parameter memiliki daftar *band* (rentang) dengan batas inklusif/eksklusif
eksplisit. Nilai yang tidak masuk band mana pun jatuh ke ``default_status`` (Kritis),
sehingga batas antar-zona kontinu tanpa celah (mis. pH 6.495 tetap terklasifikasi).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from config.settings import get_settings

STATUS_RANK = {"Optimal": 0, "Waspada": 1, "Kritis": 2}


@dataclass(frozen=True)
class Band:
    status: str
    min: float | None
    max: float | None
    min_inclusive: bool = True
    max_inclusive: bool = False

    def contains(self, value: float) -> bool:
        if self.min is not None:
            if value < self.min or (value == self.min and not self.min_inclusive):
                return False
        if self.max is not None:
            if value > self.max or (value == self.max and not self.max_inclusive):
                return False
        return True


@dataclass(frozen=True)
class ParameterRule:
    name: str
    label: str
    unit: str
    bands: tuple[Band, ...]

    @property
    def optimal(self) -> Band:
        return next(b for b in self.bands if b.status == "Optimal")


def load_thresholds(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else get_settings().thresholds_path
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class RuleEngine:
    def __init__(self, config: Mapping[str, Any] | None = None):
        cfg = dict(config) if config is not None else load_thresholds()
        self.default_status: str = cfg.get("default_status", "Kritis")
        self.alert_template: str = cfg.get(
            "alert_template", "{label} diprediksi {direction} ke zona {status} ({value})"
        )
        self.direction_words: dict[str, str] = cfg.get(
            "direction_words", {"below": "turun", "above": "naik"}
        )
        self.rules: dict[str, ParameterRule] = {}
        for name, spec in cfg["parameters"].items():
            bands = tuple(
                Band(
                    status=b["status"],
                    min=b.get("min"),
                    max=b.get("max"),
                    min_inclusive=b.get("min_inclusive", True),
                    max_inclusive=b.get("max_inclusive", False),
                )
                for b in spec["bands"]
            )
            for b in bands:
                if b.status not in STATUS_RANK:
                    raise ValueError(f"Status tidak dikenal di thresholds: {b.status}")
            if sum(b.status == "Optimal" for b in bands) != 1:
                raise ValueError(f"Parameter {name} wajib punya tepat satu band Optimal")
            self.rules[name] = ParameterRule(
                name=name, label=spec.get("label", name), unit=spec.get("unit", ""), bands=bands
            )

    # ------------------------------------------------------------------
    def classify_parameter(self, name: str, value: float) -> str:
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"Nilai {name} tidak valid untuk rule engine: {value!r}")
        rule = self.rules[name]
        for band in rule.bands:
            if band.contains(float(value)):
                return band.status
        return self.default_status

    def _direction(self, rule: ParameterRule, value: float) -> str:
        opt = rule.optimal
        if opt.min is not None and value < opt.min:
            return self.direction_words["below"]
        return self.direction_words["above"]

    def format_alert(self, name: str, value: float, status: str) -> str:
        rule = self.rules[name]
        value_text = f"{value:.2f} {rule.unit}".strip()
        return self.alert_template.format(
            label=rule.label,
            direction=self._direction(rule, value),
            status=status,
            value=value_text,
        )

    def evaluate(self, values: Mapping[str, float]) -> tuple[str, list[str], dict[str, str]]:
        """Kembalikan (status_keseluruhan, alerts, status_per_parameter)."""
        per_param: dict[str, str] = {}
        ranked_alerts: list[tuple[int, str]] = []
        for name in self.rules:
            if name not in values:
                raise KeyError(f"Nilai untuk parameter {name} tidak ada")
            status = self.classify_parameter(name, values[name])
            per_param[name] = status
            if status != "Optimal":
                ranked_alerts.append(
                    (STATUS_RANK[status], self.format_alert(name, float(values[name]), status))
                )
        # Aturan keseluruhan: ada Kritis -> Kritis; ada Waspada -> Waspada; selain itu Optimal.
        overall = max(per_param.values(), key=lambda s: STATUS_RANK[s])
        # Kritis ditampilkan lebih dulu (sort stabil mempertahankan urutan parameter).
        ranked_alerts.sort(key=lambda item: -item[0])
        return overall, [msg for _, msg in ranked_alerts], per_param

    def overall_status(self, values: Mapping[str, float]) -> str:
        return self.evaluate(values)[0]
