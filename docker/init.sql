-- Skema tabel produksi. Kolom harus sama dengan yang dipakai bridge/bridge.js.
CREATE TABLE IF NOT EXISTS production_logs (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    device_id VARCHAR(64) NOT NULL,
    total_count INTEGER NOT NULL,
    session_id VARCHAR(128),
    fps REAL
);

-- Mempercepat query dashboard (data terbaru per device).
CREATE INDEX IF NOT EXISTS idx_production_logs_timestamp
    ON production_logs (timestamp DESC);
