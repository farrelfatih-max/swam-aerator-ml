"""Interface DataAdapter (pola Strategy/Adapter).

Seluruh kode inti (train, predict, worker, api) hanya bergantung pada interface ini,
sehingga peralihan csv <-> postgres cukup lewat env ``DATA_SOURCE``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from config.settings import HISTORY_FETCH_ROWS
from src.features import prepare_history


class DataAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def fetch_raw(self, limit: int | None = None) -> pd.DataFrame:
        """Baca ``limit`` baris sensor_logs terakhir (None = semua), urut naik waktu.

        Kolom: recorded_at, do_level, ph_level, temperature, [aerator_status].
        """

    def get_history(self, limit: int | None = HISTORY_FETCH_ROWS) -> pd.DataFrame:
        """Histori bersih per jam (validasi rentang, reindex, forward-fill terbatas)."""
        return prepare_history(self.fetch_raw(limit))

    @abstractmethod
    def save_prediction(self, payload: dict[str, Any]) -> None:
        """Simpan payload prediksi (idempoten / upsert berdasarkan target_time)."""

    @abstractmethod
    def get_latest_prediction(self) -> dict[str, Any] | None:
        """Prediksi tersimpan terbaru (berdasarkan predicted_at) atau None."""

    @property
    def data_source_label(self) -> str:
        return self.name
