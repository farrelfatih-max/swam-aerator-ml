-- Migrasi non-destruktif untuk menambahkan tabel sensor_samples pada database yang sudah berjalan
-- (tanpa menghapus volume Docker).
--
-- Contoh eksekusi:
--   psql "postgresql://postgres:postgres@127.0.0.1:55433/swam_aerator" -f scripts/migrate_add_sensor_samples.sql
--   # atau langsung ke container Docker yang sedang berjalan:
--   docker exec -i swam-aerator-postgres psql -U postgres -d swam_aerator < scripts/migrate_add_sensor_samples.sql

SET TIME ZONE INTERVAL '+07:00';

-- Sampel mentah berkala (mis. tiap 5 menit) dari Firebase RTDB via src/ingest.py.
-- Idempoten: satu baris per sampled_at (ON CONFLICT DO NOTHING).
CREATE TABLE IF NOT EXISTS sensor_samples (
    id              SERIAL PRIMARY KEY,
    sampled_at      TIMESTAMPTZ      NOT NULL,
    do_level        DOUBLE PRECISION NOT NULL,
    ph_level        DOUBLE PRECISION NOT NULL,
    temperature     DOUBLE PRECISION NOT NULL,
    aerator_status  BOOLEAN          NULL,
    raw             JSONB            NULL,
    CONSTRAINT uq_sensor_samples_sampled_at UNIQUE (sampled_at)
);
