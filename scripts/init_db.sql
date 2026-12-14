-- DDL PostgreSQL untuk subsistem ML IoT Swam Aerator 2.0
-- Jalankan: psql "$DATABASE_URL_PSQL" -f scripts/init_db.sql
-- Catatan: semua kolom waktu bertipe TIMESTAMPTZ (disimpan UTC oleh PostgreSQL,
-- aplikasi selalu menulis/membaca dalam Asia/Jakarta, +07:00).

SET TIME ZONE INTERVAL '+07:00';

-- Histori sensor per 1 jam. Ditulis oleh sistem lain (ingestion ESP32), repo ML hanya MEMBACA.
CREATE TABLE IF NOT EXISTS sensor_logs (
    id              SERIAL PRIMARY KEY,
    recorded_at     TIMESTAMPTZ      NOT NULL,
    do_level        DOUBLE PRECISION NOT NULL,
    ph_level        DOUBLE PRECISION NOT NULL,
    temperature     DOUBLE PRECISION NOT NULL,
    aerator_status  BOOLEAN          NULL,          -- opsional: false=OFF, true=ON
    CONSTRAINT uq_sensor_logs_recorded_at UNIQUE (recorded_at)
);

-- Arsip prediksi 1 jam ke depan. Idempoten: satu baris per target_time (upsert).
CREATE TABLE IF NOT EXISTS ml_predictions (
    id              SERIAL PRIMARY KEY,
    predicted_at    TIMESTAMPTZ      NOT NULL,      -- waktu eksekusi model
    target_time     TIMESTAMPTZ      NOT NULL,      -- recorded_at baris terakhir + 1 jam
    pred_do         DOUBLE PRECISION NOT NULL,
    pred_ph         DOUBLE PRECISION NOT NULL,
    pred_temp       DOUBLE PRECISION NOT NULL,
    water_quality   VARCHAR(20)      NOT NULL
        CHECK (water_quality IN ('Optimal', 'Waspada', 'Kritis')),
    alerts          JSONB            NOT NULL DEFAULT '[]'::jsonb,
    model_version   VARCHAR(64)      NULL,
    CONSTRAINT uq_ml_predictions_target_time UNIQUE (target_time)
);

CREATE INDEX IF NOT EXISTS ix_ml_predictions_predicted_at ON ml_predictions (predicted_at DESC);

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
