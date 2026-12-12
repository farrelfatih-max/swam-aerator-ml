"""Factory DataAdapter berdasarkan env ``DATA_SOURCE`` (csv | postgres)."""
from __future__ import annotations

from config.settings import get_settings
from src.adapters.base import DataAdapter


def get_adapter(data_source: str | None = None) -> DataAdapter:
    source = (data_source or get_settings().data_source).lower()
    if source == "csv":
        from src.adapters.csv_adapter import CSVAdapter

        return CSVAdapter()
    if source == "postgres":
        from src.adapters.postgres_adapter import PostgresAdapter

        return PostgresAdapter()
    raise ValueError(f"DATA_SOURCE tidak dikenal: {source!r}")


__all__ = ["DataAdapter", "get_adapter"]
