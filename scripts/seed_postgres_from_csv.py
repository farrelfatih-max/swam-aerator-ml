"""Muat CSV dummy ke tabel PostgreSQL ``sensor_logs`` agar postgres_adapter bisa diuji.

Alat bantu pengembangan saja (di produksi sensor_logs diisi sistem ingestion ESP32).
Idempoten: ``ON CONFLICT (recorded_at) DO NOTHING``.

Contoh:
  python scripts/seed_postgres_from_csv.py --init-db
  python scripts/seed_postgres_from_csv.py --database-url postgresql+psycopg2://user:pass@host/db
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import sqlalchemy as sa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import PROJECT_ROOT, get_settings  # noqa: E402
from src.adapters.csv_adapter import CSVAdapter  # noqa: E402
from src.adapters.db_schema import metadata, sensor_logs  # noqa: E402
from src.features import prepare_history  # noqa: E402


def seed(engine: sa.Engine, csv_path: Path, init_db: bool = False, batch_size: int = 500) -> int:
    if init_db:
        if engine.dialect.name == "postgresql":
            ddl = (PROJECT_ROOT / "scripts" / "init_db.sql").read_text(encoding="utf-8")
            with engine.begin() as conn:
                conn.exec_driver_sql(ddl)
        else:
            metadata.create_all(engine)

    history = prepare_history(CSVAdapter(csv_path=csv_path).fetch_raw(None), max_ffill_hours=0)
    history = history.dropna(subset=["do_level", "ph_level", "temperature"])
    records = [
        {
            "recorded_at": ts.to_pydatetime(),
            "do_level": float(r.do_level),
            "ph_level": float(r.ph_level),
            "temperature": float(r.temperature),
            "aerator_status": None if r.aerator_status != r.aerator_status else bool(r.aerator_status),
        }
        for ts, r in history.iterrows()
    ]
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    inserted = 0
    with engine.begin() as conn:
        for i in range(0, len(records), batch_size):
            stmt = insert(sensor_logs).values(records[i : i + batch_size])
            stmt = stmt.on_conflict_do_nothing(index_elements=["recorded_at"])
            inserted += conn.execute(stmt).rowcount or 0
    return inserted


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Seed sensor_logs PostgreSQL dari CSV dummy")
    parser.add_argument("--database-url", default=settings.database_url)
    parser.add_argument("--csv", type=Path, default=settings.csv_path)
    parser.add_argument("--init-db", action="store_true", help="jalankan scripts/init_db.sql terlebih dahulu")
    args = parser.parse_args()
    if not args.database_url:
        parser.error("DATABASE_URL belum diisi (.env atau --database-url)")
    engine = sa.create_engine(args.database_url, future=True)
    n = seed(engine, args.csv, init_db=args.init_db)
    with engine.connect() as conn:
        total = conn.execute(sa.select(sa.func.count()).select_from(sensor_logs)).scalar_one()
    print(f"{n} baris baru dimasukkan; total sensor_logs sekarang {total} baris")


if __name__ == "__main__":
    main()
