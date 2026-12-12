"""Estimator & penyimpanan artefak model (bundle .joblib)."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from config.settings import MODEL_FILES, SENSOR_COLUMNS, get_settings

logger = logging.getLogger(__name__)

BUNDLE_KEYS = ("model", "feature_columns", "model_version", "trained_at", "data_source", "metrics")


class PersistenceRegressor(BaseEstimator, RegressorMixin):
    """Naive Persistence: y_hat_{t+1} = y_t (nilai kolom ``source_column`` pada t)."""

    def __init__(self, source_column: str = "do_level"):
        self.source_column = source_column

    def fit(self, X, y=None):  # noqa: D401 - tidak ada parameter yang dipelajari
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X[self.source_column].to_numpy(dtype=float)
        raise TypeError("PersistenceRegressor membutuhkan DataFrame dengan nama kolom")


@dataclass
class ModelBundle:
    target: str
    model: Any
    feature_columns: list[str]
    model_version: str
    trained_at: str
    data_source: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "model": self.model,
            "feature_columns": list(self.feature_columns),
            "model_version": self.model_version,
            "trained_at": self.trained_at,
            "data_source": self.data_source,
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, target: str, data: dict[str, Any]) -> "ModelBundle":
        missing = [k for k in BUNDLE_KEYS if k not in data]
        if missing:
            raise ValueError(f"Bundle model {target} tidak lengkap, kunci hilang: {missing}")
        return cls(
            target=data.get("target", target),
            model=data["model"],
            feature_columns=list(data["feature_columns"]),
            model_version=data["model_version"],
            trained_at=data["trained_at"],
            data_source=data["data_source"],
            metrics=data.get("metrics", {}),
        )


def model_path(target: str, models_dir: Path | None = None) -> Path:
    models_dir = models_dir or get_settings().models_dir
    return Path(models_dir) / MODEL_FILES[target]


def atomic_dump(obj: Any, path: Path) -> None:
    """Simpan ke file sementara di folder yang sama lalu ``os.replace`` (atomik)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        joblib.dump(obj, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def save_bundles(bundles: dict[str, ModelBundle], models_dir: Path | None = None) -> list[Path]:
    paths = []
    for target, bundle in bundles.items():
        p = model_path(target, models_dir)
        atomic_dump(bundle.to_dict(), p)
        paths.append(p)
    return paths


def load_bundles(models_dir: Path | None = None) -> dict[str, ModelBundle] | None:
    """Muat ketiga bundle; None jika ada yang hilang/rusak (memicu fallback)."""
    bundles: dict[str, ModelBundle] = {}
    for target in SENSOR_COLUMNS:
        p = model_path(target, models_dir)
        if not p.is_file():
            logger.warning("Artefak model %s tidak ditemukan (%s)", target, p)
            return None
        try:
            bundles[target] = ModelBundle.from_dict(target, joblib.load(p))
        except Exception:  # noqa: BLE001
            logger.exception("Gagal memuat artefak model %s", p)
            return None
    return bundles
