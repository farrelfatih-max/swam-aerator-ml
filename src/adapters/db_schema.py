"""Definisi tabel SQLAlchemy Core (cermin dari scripts/init_db.sql).

Dipakai oleh postgres_adapter (upsert ml_predictions), seed script, dan tests
(SQLite in-memory). DDL resmi produksi tetap ``scripts/init_db.sql``.
"""
from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()

sensor_logs = Table(
    "sensor_logs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("recorded_at", DateTime(timezone=True), nullable=False),
    Column("do_level", Float, nullable=False),
    Column("ph_level", Float, nullable=False),
    Column("temperature", Float, nullable=False),
    Column("aerator_status", Boolean, nullable=True),
    UniqueConstraint("recorded_at", name="uq_sensor_logs_recorded_at"),
)

ml_predictions = Table(
    "ml_predictions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("predicted_at", DateTime(timezone=True), nullable=False),
    Column("target_time", DateTime(timezone=True), nullable=False),
    Column("pred_do", Float, nullable=False),
    Column("pred_ph", Float, nullable=False),
    Column("pred_temp", Float, nullable=False),
    Column("water_quality", String(20), nullable=False),
    Column("alerts", JSON().with_variant(JSONB(), "postgresql"), nullable=False),
    Column("model_version", String(64), nullable=True),
    UniqueConstraint("target_time", name="uq_ml_predictions_target_time"),
)

sensor_samples = Table(
    "sensor_samples",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("sampled_at", DateTime(timezone=True), nullable=False),
    Column("do_level", Float, nullable=False),
    Column("ph_level", Float, nullable=False),
    Column("temperature", Float, nullable=False),
    Column("aerator_status", Boolean, nullable=True),
    Column("raw", JSON().with_variant(JSONB(), "postgresql"), nullable=True),
    UniqueConstraint("sampled_at", name="uq_sensor_samples_sampled_at"),
)
