-- Skema tabel produksi. Kolom harus sama dengan yang dipakai bridge/bridge.js.
CREATE TABLE IF NOT EXISTS production_logs (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    device_id VARCHAR(64) NOT NULL,
    total_count INTEGER NOT NULL,
    in_count INTEGER,
    out_count INTEGER,
    good_count INTEGER,
    notgood_count INTEGER,
    verdict VARCHAR(32),
    bottle_id VARCHAR(64),
    rate_per_min REAL,
    session_id VARCHAR(128),
    fps REAL,
    latency_ms REAL
);

-- Migrasi idempoten untuk database lama (volume Postgres yang sudah ada).
ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS in_count INTEGER;
ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS out_count INTEGER;
ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS good_count INTEGER;
ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS notgood_count INTEGER;
ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS verdict VARCHAR(32);
ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS bottle_id VARCHAR(64);
ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS rate_per_min REAL;
ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS latency_ms REAL;

-- Mempercepat query dashboard (data terbaru per device).
CREATE INDEX IF NOT EXISTS idx_production_logs_timestamp
    ON production_logs (timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_production_logs_device
    ON production_logs (device_id, timestamp DESC);
