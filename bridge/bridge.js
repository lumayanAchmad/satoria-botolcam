require("dotenv").config();

const fs = require("fs");
const path = require("path");
const http = require("http");
const mqtt = require("mqtt");

// ===================== KONFIGURASI (environment variables) =====================
function envBool(value, defaultValue) {
  if (value === undefined || value === null || value === "") return defaultValue;
  return ["1", "true", "yes", "on"].includes(String(value).trim().toLowerCase());
}

function envInt(value, defaultValue) {
  const parsed = parseInt(value, 10);
  return Number.isFinite(parsed) ? parsed : defaultValue;
}

const USE_DATABASE = envBool(process.env.USE_DATABASE, false);
const API_PORT = envInt(process.env.PORT, 3001);
const MQTT_URL = process.env.MQTT_URL || "mqtt://localhost:1883";
const MQTT_TOPIC = process.env.MQTT_TOPIC || "vision/+/count";
const CORS_ORIGIN = process.env.CORS_ORIGIN || "*";

const DB_CONFIG = {
  user: process.env.DB_USER || "admin",
  host: process.env.DB_HOST || "localhost",
  database: process.env.DB_NAME || "pabrik_infus",
  password: process.env.DB_PASSWORD || "password",
  port: envInt(process.env.DB_PORT, 5432),
};

const LOG_FILE = path.join(__dirname, "data_log.json");
const MAX_BUFFER_ENTRIES = envInt(process.env.MAX_BUFFER_ENTRIES, 5000);
const FLUSH_INTERVAL_MS = envInt(process.env.FLUSH_INTERVAL_MS, 2000);
const BRIDGE_STARTED_AT = Date.now();

// ===================== UTILITAS UMUM =====================
// Ambil nilai pertama yang terisi (0 tetap dianggap valid) dari beberapa nama key.
function pick(raw, ...keys) {
  for (const key of keys) {
    const value = raw[key];
    if (value !== undefined && value !== null && value !== "") return value;
  }
  return null;
}

function toFiniteNumber(value) {
  if (value === undefined || value === null || value === "") return null;
  if (typeof value === "boolean") return value ? 1 : 0;
  const parsed = Number(String(value).trim());
  return Number.isFinite(parsed) ? parsed : null;
}

function toInteger(value) {
  const parsed = toFiniteNumber(value);
  return parsed === null ? null : Math.trunc(parsed);
}

function round(value, digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(value)) return null;
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function safeRate(value) {
  return value === null || value === undefined || !Number.isFinite(value)
    ? null
    : Math.max(0, value);
}

// Batasi panjang string agar aman terhadap kolom VARCHAR di PostgreSQL.
function clip(value, maxLength) {
  if (value === null || value === undefined) return null;
  const text = String(value);
  return text.length > maxLength ? text.slice(0, maxLength) : text;
}

// ===================== NORMALISASI DATA =====================
// Mengubah epoch (detik / milidetik), Date, maupun string ISO menjadi ISO-8601 yang valid.
function epochToIso(value) {
  // Python time.time() menghasilkan detik (~1.7e9); nilai >= 1e12 dianggap milidetik.
  const milliseconds = Math.abs(value) < 1e12 ? value * 1000 : value;
  const date = new Date(milliseconds);
  return Number.isNaN(date.getTime()) ? null : date.toISOString();
}

function normalizeTimestamp(value) {
  if (value === undefined || value === null || value === "") {
    return new Date().toISOString();
  }

  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? new Date().toISOString() : value.toISOString();
  }

  if (typeof value === "number" && Number.isFinite(value)) {
    return epochToIso(value) || new Date().toISOString();
  }

  if (typeof value === "string") {
    const trimmed = value.trim();
    if (trimmed === "") return new Date().toISOString();

    // String angka, mis. "1795764685.1596642"
    if (/^-?\d+(\.\d+)?$/.test(trimmed)) {
      return epochToIso(Number(trimmed)) || new Date().toISOString();
    }

    const date = new Date(trimmed);
    if (!Number.isNaN(date.getTime())) return date.toISOString();
  }

  console.warn("[Bridge] Timestamp tidak valid, memakai waktu sekarang:", value);
  return new Date().toISOString();
}

// Menyeragamkan berbagai variasi nilai status kualitas menjadi GOOD / NOTGOOD.
function normalizeVerdict(value) {
  if (value === undefined || value === null || value === "") return null;

  const compact = String(value)
    .trim()
    .toUpperCase()
    .replace(/[\s_-]+/g, "");

  if (["GOOD", "OK", "PASS", "PASSED", "BAGUS", "LAYAK"].includes(compact)) {
    return "GOOD";
  }

  if (
    [
      "NOTGOOD",
      "NOTGOODS",
      "NG",
      "BAD",
      "DEFECT",
      "DEFECTIVE",
      "REJECT",
      "REJECTED",
      "CACAT",
      "FAIL",
      "FAILED",
    ].includes(compact)
  ) {
    return "NOTGOOD";
  }

  // Nilai tak dikenal tetap disimpan apa adanya agar informasi tidak hilang.
  return String(value).trim().toUpperCase();
}

// Menyeragamkan payload mentah (termasuk nama field lama / alternatif) menjadi
// skema production_logs yang dipakai seluruh bridge dan dashboard.
function normalizeEntry(raw, topic) {
  if (!raw || typeof raw !== "object") return null;

  const deviceId =
    pick(raw, "device_id", "counter_id", "device", "camera_id") ??
    (topic ? topic.split("/")[1] : "unknown");

  const goodCount = toInteger(pick(raw, "good_count", "good", "good_total", "ok_count"));
  const notGoodCount = toInteger(
    pick(
      raw,
      "notgood_count",
      "notgood",
      "not_good",
      "ng_count",
      "bad_count",
      "defect_count",
      "reject_count",
    ),
  );

  let totalCount = toInteger(pick(raw, "total_count", "total", "total_passed", "count"));

  // Jika publisher hanya mengirim rincian kualitas, total diturunkan dari GOOD + NOTGOOD.
  if (totalCount === null && goodCount !== null && notGoodCount !== null) {
    totalCount = goodCount + notGoodCount;
  }

  if (totalCount === null) {
    console.warn(
      "[Bridge] Payload tanpa total_count/total/good+notgood yang valid, diabaikan. Topik:",
      topic,
    );
    return null;
  }

  if (totalCount < 0) {
    console.warn("[Bridge] total_count negatif, diabaikan:", totalCount);
    return null;
  }

  return {
    device_id: clip(deviceId, 64),
    total_count: totalCount,
    in_count: toInteger(pick(raw, "in_count", "in", "in_total", "count_in")),
    out_count: toInteger(pick(raw, "out_count", "out", "out_total", "count_out")),
    good_count: goodCount,
    notgood_count: notGoodCount,
    verdict: clip(
      normalizeVerdict(pick(raw, "verdict", "status", "quality", "label", "result")),
      32,
    ),
    bottle_id: clip(pick(raw, "bottle_id", "id", "track_id", "object_id"), 64),
    rate_per_min: safeRate(toFiniteNumber(pick(raw, "rate_per_min", "ppm", "rate", "bpm"))),
    fps: toFiniteNumber(pick(raw, "fps")),
    latency_ms: safeRate(
      toFiniteNumber(pick(raw, "latency_ms", "latency", "inference_ms", "infer_ms")),
    ),
    session_id: clip(pick(raw, "session_id", "session"), 128),
    timestamp: normalizeTimestamp(pick(raw, "timestamp", "time", "ts", "datetime", "created_at")),
  };
}

// ===================== POSTGRESQL (pg.Pool) =====================
let pool = null;
let dbReady = Promise.resolve();
if (USE_DATABASE) {
  const { Pool } = require("pg");
  pool = new Pool(DB_CONFIG);

  // Error pada idle client tidak boleh membuat proses crash.
  pool.on("error", (err) => {
    console.error("[Bridge] PostgreSQL pool error (idle client):", err.message);
  });
} else {
  console.log("[Bridge] USE_DATABASE=false: mode console + file JSON (tanpa PostgreSQL)");
}

// Migrasi ringan & idempoten: aman dijalankan pada database lama yang belum
// memiliki kolom kualitas/kinerja. Skema acuan tetap docker/init.sql.
async function migrateDatabase() {
  if (!pool) return;

  try {
    await pool.query("SELECT 1");
    console.log("Terkoneksi ke PostgreSQL");
  } catch (err) {
    console.error("Gagal koneksi PostgreSQL awal:", err.message);
    return;
  }

  const statements = [
    `CREATE TABLE IF NOT EXISTS production_logs (
       id SERIAL PRIMARY KEY,
       timestamp TIMESTAMPTZ NOT NULL,
       device_id VARCHAR(64) NOT NULL,
       total_count INTEGER NOT NULL,
       session_id VARCHAR(128),
       fps REAL
     )`,
    "ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS in_count INTEGER",
    "ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS out_count INTEGER",
    "ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS good_count INTEGER",
    "ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS notgood_count INTEGER",
    "ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS verdict VARCHAR(32)",
    "ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS bottle_id VARCHAR(64)",
    "ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS rate_per_min REAL",
    "ALTER TABLE production_logs ADD COLUMN IF NOT EXISTS latency_ms REAL",
    `CREATE INDEX IF NOT EXISTS idx_production_logs_timestamp
       ON production_logs (timestamp DESC)`,
    `CREATE INDEX IF NOT EXISTS idx_production_logs_device
       ON production_logs (device_id, timestamp DESC)`,
  ];

  for (const sql of statements) {
    try {
      await pool.query(sql);
    } catch (err) {
      console.error("[Bridge] Migrasi skema gagal:", err.message);
    }
  }

  await loadLogsFromDatabase();
}

const DB_COLUMNS = [
  "total_count",
  "in_count",
  "out_count",
  "good_count",
  "notgood_count",
  "verdict",
  "bottle_id",
  "rate_per_min",
  "fps",
  "latency_ms",
  "session_id",
  "timestamp",
];

async function insertToDatabase(entry) {
  try {
    await dbReady;
    await pool.query(
      `INSERT INTO production_logs
         (timestamp, device_id, total_count, in_count, out_count, good_count,
          notgood_count, verdict, bottle_id, rate_per_min, fps, latency_ms, session_id)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)`,
      [
        entry.timestamp,
        entry.device_id,
        entry.total_count,
        entry.in_count,
        entry.out_count,
        entry.good_count,
        entry.notgood_count,
        entry.verdict,
        entry.bottle_id,
        entry.rate_per_min,
        entry.fps,
        entry.latency_ms,
        entry.session_id,
      ],
    );
  } catch (err) {
    console.error("[Bridge] Gagal menyimpan ke PostgreSQL:", err.message);
  }
}

// ===================== BUFFER FILE JSON (mode non-database) =====================
const logs = []; // buffer in-memory, maksimal MAX_BUFFER_ENTRIES entri terbaru
let dirty = false;

function loadExistingLogs() {
  try {
    if (!fs.existsSync(LOG_FILE)) return;
    const raw = fs.readFileSync(LOG_FILE, "utf8").trim();
    if (!raw) return;

    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (parseErr) {
      // File korup: simpan sebagai cadangan lalu mulai dengan buffer kosong.
      const backup = `${LOG_FILE}.corrupt-${Date.now()}`;
      try {
        fs.renameSync(LOG_FILE, backup);
        console.error(
          `[Bridge] data_log.json korup (${parseErr.message}), dipindahkan ke ${path.basename(backup)}`,
        );
      } catch (renameErr) {
        console.error("[Bridge] data_log.json korup dan gagal dipindahkan:", renameErr.message);
      }
      return;
    }

    if (!Array.isArray(parsed)) {
      console.error("[Bridge] data_log.json bukan array, isi file diabaikan.");
      return;
    }

    for (const item of parsed) {
      try {
        const entry = normalizeEntry(item);
        if (entry) logs.push(entry);
      } catch (err) {
        // Satu baris rusak tidak boleh menggagalkan seluruh riwayat.
        console.warn("[Bridge] Entri lama tidak valid, dilewati:", err.message);
      }
    }

    const overflow = logs.length - MAX_BUFFER_ENTRIES;
    if (overflow > 0) logs.splice(0, overflow);

    console.log(`[Bridge] Memuat ${logs.length} entri lama dari data_log.json`);
  } catch (err) {
    console.error("[Bridge] Gagal memuat data_log.json:", err.message);
  }
}

function pushLog(entry) {
  logs.push(entry);
  const overflow = logs.length - MAX_BUFFER_ENTRIES;
  if (overflow > 0) logs.splice(0, overflow);
  dirty = true;
}

// Atomic write: tulis ke .tmp lalu rename agar file tidak pernah setengah jadi.
function saveLogs() {
  try {
    const tmpFile = `${LOG_FILE}.tmp`;
    fs.writeFileSync(tmpFile, JSON.stringify(logs, null, 2), "utf8");
    fs.renameSync(tmpFile, LOG_FILE);
    dirty = false;
  } catch (err) {
    console.error("[Bridge] Gagal menulis data_log.json:", err.message);
  }
}

async function loadLogsFromDatabase() {
  try {
    const result = await pool.query(
      `SELECT ${DB_COLUMNS.join(", ")}
       FROM production_logs
       ORDER BY id DESC
       LIMIT $1`,
      [MAX_BUFFER_ENTRIES],
    );

    const loaded = [];
    for (const row of result.rows.reverse()) {
      const entry = normalizeEntry(row);
      if (entry) loaded.push(entry);
    }

    logs.splice(0, logs.length, ...loaded);
    console.log(`[Bridge] Memuat ${logs.length} entri dari PostgreSQL ke buffer statistik`);
  } catch (err) {
    console.error("[Bridge] Gagal memuat riwayat PostgreSQL:", err.message);
  }
}

if (!USE_DATABASE) {
  loadExistingLogs();
  setInterval(() => {
    if (dirty) saveLogs();
  }, FLUSH_INTERVAL_MS);
} else {
  dbReady = migrateDatabase();
}

// ===================== STATISTIK & AGREGASI =====================
function sortByTimestamp(entries) {
  return [...entries].sort(
    (a, b) => (Date.parse(a.timestamp) || 0) - (Date.parse(b.timestamp) || 0),
  );
}

function sumNullable(values) {
  const present = values.filter((v) => v !== null && v !== undefined && Number.isFinite(v));
  return present.length ? present.reduce((acc, v) => acc + v, 0) : null;
}

function avgNullable(values) {
  const present = values.filter((v) => v !== null && v !== undefined && Number.isFinite(v));
  if (!present.length) return null;
  return present.reduce((acc, v) => acc + v, 0) / present.length;
}

function latestValue(list, key) {
  for (let i = list.length - 1; i >= 0; i -= 1) {
    const value = list[i][key];
    if (value !== null && value !== undefined) return value;
  }
  return null;
}

// Laju botol/menit dari data historis: jumlah kenaikan total_count dalam 60 detik
// terakhir (aman terhadap reset counter karena hanya delta positif yang dihitung).
function computeDerivedRate(deviceEntries) {
  const points = sortByTimestamp(deviceEntries)
    .map((entry) => ({ t: Date.parse(entry.timestamp), total: entry.total_count }))
    .filter((point) => Number.isFinite(point.t));

  if (points.length < 2) return null;
  const latestTs = points[points.length - 1].t;
  const windowStart = latestTs - 60_000;

  let baseline = null;
  const windowPoints = [];
  for (const point of points) {
    if (point.t < windowStart) baseline = point;
    else windowPoints.push(point);
  }

  const series = baseline ? [baseline, ...windowPoints] : windowPoints;
  if (series.length < 2) return null;

  let positiveDelta = 0;
  for (let i = 1; i < series.length; i += 1) {
    const delta = series[i].total - series[i - 1].total;
    if (delta > 0) positiveDelta += delta;
  }

  // Rentang dihitung hanya dari titik di dalam window 60 detik; baseline (di luar
  // window) tetap dipakai untuk menghitung delta pertama tanpa merusak laju.
  const spanMinutes =
    (windowPoints[windowPoints.length - 1].t - windowPoints[0].t) / 60_000;
  if (spanMinutes >= 3 / 60) return safeRate(positiveDelta / spanMinutes);

  // Rentang terlalu pendek (data rapat): pakai jumlah deteksi dalam 60 detik terakhir.
  return safeRate(windowPoints.length);
}

// Laju per entri saat payload tidak menyertakan rate_per_min/ppm. Baseline diambil
// dari entri perangkat yang sama dalam 60 detik terakhir di buffer.
function computeEntryRate(entry) {
  const nowTs = Date.parse(entry.timestamp);
  if (!Number.isFinite(nowTs)) return null;

  let baseline = null;
  let baselineTs = null;
  for (const previous of logs) {
    if (previous.device_id !== entry.device_id) continue;
    const ts = Date.parse(previous.timestamp);
    if (!Number.isFinite(ts) || ts > nowTs || nowTs - ts > 60_000) continue;
    if (baselineTs === null || ts < baselineTs) {
      baseline = previous;
      baselineTs = ts;
    }
  }

  if (!baseline || baselineTs === null) return null;
  const spanMinutes = (nowTs - baselineTs) / 60_000;
  if (spanMinutes < 0.05) return null;

  const delta = entry.total_count - baseline.total_count;
  return delta >= 0 ? safeRate(delta / spanMinutes) : null;
}

function computeDeviceStats(entries, deviceId) {
  const list = sortByTimestamp(entries.filter((entry) => entry.device_id === deviceId));
  if (!list.length) return null;

  const latest = list[list.length - 1];

  let goodCount = latestValue(list, "good_count");
  let notGoodCount = latestValue(list, "notgood_count");

  if (goodCount === null && notGoodCount === null) {
    // Fallback: hitung verdict per botol bila publisher tidak mengirim agregat kualitas.
    let good = 0;
    let notGood = 0;
    for (const entry of list) {
      if (entry.verdict === "GOOD") good += 1;
      else if (entry.verdict === "NOTGOOD") notGood += 1;
    }
    goodCount = good || null;
    notGoodCount = notGood || null;
  } else {
    goodCount = goodCount ?? 0;
    notGoodCount = notGoodCount ?? 0;
  }

  const qualityBase =
    goodCount !== null && notGoodCount !== null ? goodCount + notGoodCount : 0;
  const yieldRate = qualityBase > 0 ? (goodCount / qualityBase) * 100 : null;
  const defectRate = qualityBase > 0 ? (notGoodCount / qualityBase) * 100 : null;

  return {
    device_id: deviceId,
    total_count: latest.total_count,
    in_count: latestValue(list, "in_count"),
    out_count: latestValue(list, "out_count"),
    good_count: goodCount,
    notgood_count: notGoodCount,
    yield_rate: round(yieldRate),
    defect_rate: round(defectRate),
    rate_per_min: round(latestValue(list, "rate_per_min") ?? computeDerivedRate(list)),
    fps: round(latestValue(list, "fps"), 2),
    latency_ms: round(latestValue(list, "latency_ms"), 2),
    last_verdict: latestValue(list, "verdict"),
    last_bottle_id: latestValue(list, "bottle_id"),
    session_id: latestValue(list, "session_id"),
    first_seen: list[0].timestamp,
    last_seen: latest.timestamp,
    entries: list.length,
  };
}

function emptyTotals() {
  return {
    total_count: 0,
    in_count: null,
    out_count: null,
    good_count: null,
    notgood_count: null,
    yield_rate: null,
    defect_rate: null,
    rate_per_min: null,
    fps: null,
    latency_ms: null,
    last_verdict: null,
    last_bottle_id: null,
  };
}

function totalsFromStats(stats) {
  if (!stats) return emptyTotals();
  return {
    total_count: stats.total_count,
    in_count: stats.in_count,
    out_count: stats.out_count,
    good_count: stats.good_count,
    notgood_count: stats.notgood_count,
    yield_rate: stats.yield_rate,
    defect_rate: stats.defect_rate,
    rate_per_min: stats.rate_per_min,
    fps: stats.fps,
    latency_ms: stats.latency_ms,
    last_verdict: stats.last_verdict,
    last_bottle_id: stats.last_bottle_id,
  };
}

function aggregateStats(devicesStats) {
  if (!devicesStats.length) return emptyTotals();

  const totals = emptyTotals();
  totals.total_count = sumNullable(devicesStats.map((d) => d.total_count)) ?? 0;
  totals.in_count = sumNullable(devicesStats.map((d) => d.in_count));
  totals.out_count = sumNullable(devicesStats.map((d) => d.out_count));

  const good = sumNullable(devicesStats.map((d) => d.good_count));
  const notGood = sumNullable(devicesStats.map((d) => d.notgood_count));
  totals.good_count = good;
  totals.notgood_count = notGood;

  const qualityBase = (good ?? 0) + (notGood ?? 0);
  if (qualityBase > 0) {
    totals.yield_rate = round((good / qualityBase) * 100);
    totals.defect_rate = round((notGood / qualityBase) * 100);
  }

  totals.rate_per_min = round(sumNullable(devicesStats.map((d) => d.rate_per_min)));
  totals.fps = round(avgNullable(devicesStats.map((d) => d.fps)), 2);
  totals.latency_ms = round(avgNullable(devicesStats.map((d) => d.latency_ms)), 2);
  return totals;
}

function minuteKey(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return null;
  date.setUTCSeconds(0, 0);
  return date.toISOString();
}

// Tren per menit: GOOD vs NOTGOOD (delta kumulatif) dan total botol per menit.
function buildTrend(entries, minutes, anchorIso) {
  const safeMinutes = Math.min(Math.max(minutes, 1), 180);
  const anchorTs = Date.parse(anchorIso || "") || Date.now();
  const anchor = new Date(anchorTs);
  anchor.setUTCSeconds(0, 0);
  const cutoff = anchor.getTime() - (safeMinutes - 1) * 60_000;

  const buckets = new Map();
  for (let i = 0; i < safeMinutes; i += 1) {
    const ts = cutoff + i * 60_000;
    buckets.set(new Date(ts).toISOString(), { total: 0, good: 0, notgood: 0 });
  }

  const ordered = sortByTimestamp(entries);
  const previousByDevice = new Map();

  for (const entry of ordered) {
    const ts = Date.parse(entry.timestamp);
    if (!Number.isFinite(ts)) continue;

    const previous = previousByDevice.get(entry.device_id) || null;
    let deltaTotal = 0;
    let deltaGood = 0;
    let deltaNotGood = 0;

    if (previous) {
      deltaTotal = Math.max(0, entry.total_count - previous.total_count);

      if (entry.good_count !== null && previous.good_count !== null) {
        deltaGood = Math.max(0, entry.good_count - previous.good_count);
      } else if (entry.verdict === "GOOD") {
        deltaGood = 1;
      }

      if (entry.notgood_count !== null && previous.notgood_count !== null) {
        deltaNotGood = Math.max(0, entry.notgood_count - previous.notgood_count);
      } else if (entry.verdict === "NOTGOOD") {
        deltaNotGood = 1;
      }
    } else {
      // Entri pertama hanya dipakai sebagai baseline, kecuali ada verdict botol tunggal.
      if (entry.verdict === "GOOD") deltaGood = 1;
      if (entry.verdict === "NOTGOOD") deltaNotGood = 1;
    }

    previousByDevice.set(entry.device_id, entry);

    if (ts < cutoff) continue;

    const timestamp = new Date(ts);
    timestamp.setUTCSeconds(0, 0);
    const bucket = buckets.get(timestamp.toISOString());
    if (!bucket) continue;

    bucket.total += deltaTotal;
    bucket.good += deltaGood;
    bucket.notgood += deltaNotGood;
  }

  return [...buckets.entries()].map(([iso, bucket]) => ({
    minute: iso,
    total: bucket.total,
    good: bucket.good,
    notgood: bucket.notgood,
  }));
}

function buildSummary({ device, minutes, limit }) {
  const sortedDevices = [...new Set(logs.map((entry) => entry.device_id))];

  const devicesStats = sortedDevices
    .map((id) => computeDeviceStats(logs, id))
    .filter(Boolean)
    .sort((a, b) => (Date.parse(b.last_seen) || 0) - (Date.parse(a.last_seen) || 0));

  // "auto" / kosong = pilih perangkat utama (paling baru aktif) secara otomatis.
  const isAuto = !device || device === "auto";
  const knownDevice = device && device !== "all" && !isAuto ? device : null;
  const selectedStats = knownDevice
    ? devicesStats.find((d) => d.device_id === knownDevice) || null
    : devicesStats[0] || null;

  let scopeEntries;
  if (device === "all") {
    scopeEntries = logs;
  } else if (knownDevice) {
    scopeEntries = logs.filter((entry) => entry.device_id === knownDevice);
  } else if (selectedStats) {
    scopeEntries = logs.filter((entry) => entry.device_id === selectedStats.device_id);
  } else {
    scopeEntries = [];
  }

  const scopeEntriesSorted = sortByTimestamp(scopeEntries);
  const latestLog = scopeEntriesSorted[scopeEntriesSorted.length - 1] || null;
  const anchorIso = latestLog ? latestLog.timestamp : new Date().toISOString();

  const totals =
    device === "all"
      ? aggregateStats(devicesStats)
      : totalsFromStats(selectedStats);

  // Laju & performa vision level sistem (tetap informatif saat mode agregat).
  const systemRate = device === "all" ? aggregateStats(devicesStats).rate_per_min : null;

  const safeLimit = Math.min(Math.max(limit, 1), 500);

  return {
    generated_at: new Date().toISOString(),
    server_time: new Date().toISOString(),
    uptime_seconds: Math.round((Date.now() - BRIDGE_STARTED_AT) / 1000),
    mqtt: {
      connected: mqttClient ? mqttClient.connected : false,
      url: MQTT_URL,
      topic: MQTT_TOPIC,
      last_message_at: lastMessageAt,
    },
    storage: {
      mode: USE_DATABASE ? "database" : "json",
      entries: logs.length,
      max_entries: MAX_BUFFER_ENTRIES,
      log_file: USE_DATABASE ? null : path.basename(LOG_FILE),
    },
    scope: {
      mode: device === "all" ? "all" : knownDevice ? "device" : "primary",
      device_id: device === "all" ? null : selectedStats ? selectedStats.device_id : knownDevice,
    },
    device_count: devicesStats.length,
    totals,
    system_rate_per_min: systemRate,
    devices: devicesStats,
    trend: buildTrend(scopeEntries, minutes, anchorIso),
    latest_log: latestLog,
    recent_logs: scopeEntriesSorted.slice(-safeLimit).reverse(),
  };
}

// ===================== MQTT =====================
let lastMessageAt = null;

const mqttClient = mqtt.connect(MQTT_URL, {
  reconnectPeriod: 5000,
  connectTimeout: 10000,
});

mqttClient.on("connect", () => {
  console.log("Terkoneksi ke MQTT Broker");
  mqttClient.subscribe(MQTT_TOPIC);
  console.log(`[Bridge] Subscribe ke topik: ${MQTT_TOPIC}`);
  broadcast("status", { mqtt_connected: true });
});

mqttClient.on("message", async (topic, message) => {
  let raw;
  try {
    raw = JSON.parse(message.toString());
  } catch (err) {
    console.error(`[Bridge] Payload bukan JSON valid dari ${topic}:`, err.message);
    return;
  }

  const entry = normalizeEntry(raw, topic);
  if (!entry) return;

  lastMessageAt = new Date().toISOString();

  // Hitung laju otomatis bila publisher tidak mengirim rate_per_min/ppm.
  if (entry.rate_per_min === null) {
    entry.rate_per_min = computeEntryRate(entry);
  }

  if (USE_DATABASE) {
    await insertToDatabase(entry);
  }

  pushLog(entry);
  if (!USE_DATABASE) {
    console.log(
      `[Bridge] Data masuk | device: ${entry.device_id} | total: ${entry.total_count} | ` +
        `GOOD: ${entry.good_count ?? "-"} | NOTGOOD: ${entry.notgood_count ?? "-"} | ` +
        `verdict: ${entry.verdict ?? "-"} | buffered (${logs.length}/${MAX_BUFFER_ENTRIES})`,
    );
  }

  broadcast("update", { entry });
});

mqttClient.on("error", (err) => {
  console.error("[Bridge] Error MQTT:", err.message);
});

mqttClient.on("reconnect", () => {
  console.log("[Bridge] Mencoba reconnect ke MQTT Broker...");
});

mqttClient.on("close", () => {
  broadcast("status", { mqtt_connected: false });
});

// ===================== SSE (real-time push ke dashboard) =====================
const sseClients = new Set();

function sendSse(res, event, payload) {
  try {
    res.write(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`);
  } catch (err) {
    sseClients.delete(res);
  }
}

function broadcast(event, payload) {
  for (const client of sseClients) {
    if (client.writableEnded) {
      sseClients.delete(client);
      continue;
    }
    sendSse(client, event, payload);
  }
}

function handleStream(req, res) {
  res.writeHead(200, {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no",
    "Access-Control-Allow-Origin": CORS_ORIGIN,
  });
  res.write("retry: 3000\n\n");

  sseClients.add(res);
  sendSse(res, "hello", {
    server_time: new Date().toISOString(),
    mqtt_connected: mqttClient.connected,
  });

  const heartbeat = setInterval(() => {
    if (res.writableEnded) return;
    res.write(": ping\n\n");
  }, 20_000);

  req.on("close", () => {
    clearInterval(heartbeat);
    sseClients.delete(res);
  });
}

// ===================== CSV =====================
const CSV_COLUMNS = [
  ["timestamp", (entry) => entry.timestamp],
  ["device_id", (entry) => entry.device_id],
  ["bottle_id", (entry) => entry.bottle_id],
  ["total_count", (entry) => entry.total_count],
  ["in_count", (entry) => entry.in_count],
  ["out_count", (entry) => entry.out_count],
  ["good_count", (entry) => entry.good_count],
  ["notgood_count", (entry) => entry.notgood_count],
  ["verdict", (entry) => entry.verdict],
  ["rate_per_min", (entry) => entry.rate_per_min],
  ["fps", (entry) => entry.fps],
  ["latency_ms", (entry) => entry.latency_ms],
  ["session_id", (entry) => entry.session_id],
];

function csvCell(value) {
  if (value === null || value === undefined) return "";
  const text = String(value);
  if (/[",\n\r]/.test(text)) return `"${text.replace(/"/g, '""')}"`;
  return text;
}

function buildCsv(entries) {
  const header = CSV_COLUMNS.map(([name]) => name).join(",");
  const rows = entries.map((entry) =>
    CSV_COLUMNS.map(([, getter]) => csvCell(getter(entry))).join(","),
  );
  return `\uFEFF${[header, ...rows].join("\r\n")}`;
}

// ===================== HTTP API SERVER =====================
function sendJson(res, statusCode, payload) {
  res.statusCode = statusCode;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(JSON.stringify(payload));
}

function handleGetLogs(res, url) {
  try {
    const device = url.searchParams.get("device");
    const limit = Math.min(
      Math.max(envInt(url.searchParams.get("limit"), MAX_BUFFER_ENTRIES), 1),
      MAX_BUFFER_ENTRIES,
    );
    const verdict = (url.searchParams.get("verdict") || "").toUpperCase();

    let scoped = logs;
    if (device && device !== "all") {
      scoped = logs.filter((entry) => entry.device_id === device);
    }
    if (verdict === "GOOD" || verdict === "NOTGOOD") {
      scoped = scoped.filter((entry) => entry.verdict === verdict);
    }

    // Urutan kronologis (lama -> baru) seperti data_log.json.
    sendJson(res, 200, scoped.slice(-limit));
  } catch (err) {
    console.error("[Bridge] Gagal membaca logs:", err.message);
    sendJson(res, 500, { error: "Gagal membaca logs", detail: err.message });
  }
}

function handleSummary(res, url) {
  try {
    const device = url.searchParams.get("device") || undefined;
    const minutes = envInt(url.searchParams.get("minutes"), 30);
    const limit = envInt(url.searchParams.get("limit"), 100);
    sendJson(res, 200, buildSummary({ device, minutes, limit }));
  } catch (err) {
    console.error("[Bridge] Gagal membuat ringkasan:", err.message);
    sendJson(res, 500, { error: "Gagal membuat ringkasan", detail: err.message });
  }
}

function handleExport(res, url) {
  try {
    const device = url.searchParams.get("device");
    const limit = Math.min(
      Math.max(envInt(url.searchParams.get("limit"), MAX_BUFFER_ENTRIES), 1),
      MAX_BUFFER_ENTRIES,
    );

    const scoped = sortByTimestamp(
      device && device !== "all"
        ? logs.filter((entry) => entry.device_id === device)
        : logs,
    ).slice(-limit);

    const stamp = new Date()
      .toISOString()
      .replace(/[-:]/g, "")
      .replace(/\..+$/, "")
      .replace("T", "-");

    res.statusCode = 200;
    res.setHeader("Content-Type", "text/csv; charset=utf-8");
    res.setHeader(
      "Content-Disposition",
      `attachment; filename="production_logs_${stamp}.csv"`,
    );
    res.end(buildCsv(scoped));
  } catch (err) {
    console.error("[Bridge] Gagal export CSV:", err.message);
    sendJson(res, 500, { error: "Gagal export CSV", detail: err.message });
  }
}

async function handleReset(res, url) {
  try {
    const device = url.searchParams.get("device");
    const scopedDevice = device && device !== "all" ? device : null;

    let cleared = 0;

    if (USE_DATABASE && pool) {
      if (scopedDevice) {
        const result = await pool.query("DELETE FROM production_logs WHERE device_id = $1", [
          scopedDevice,
        ]);
        cleared = result.rowCount || 0;
      } else {
        await pool.query("TRUNCATE production_logs RESTART IDENTITY");
        cleared = logs.length;
      }
    } else {
      // Cadangkan seluruh file sebelum reset penuh agar data tidak hilang permanen.
      if (!scopedDevice && logs.length) {
        try {
          const backup = path.join(
            __dirname,
            `data_log.backup-${new Date().toISOString().replace(/[:.]/g, "-")}.json`,
          );
          fs.writeFileSync(backup, JSON.stringify(logs, null, 2), "utf8");
          console.log(`[Bridge] Backup sebelum reset: ${path.basename(backup)}`);
        } catch (backupErr) {
          console.error("[Bridge] Gagal membuat backup sebelum reset:", backupErr.message);
        }
      }
      cleared = scopedDevice
        ? logs.filter((entry) => entry.device_id === scopedDevice).length
        : logs.length;
    }

    if (scopedDevice) {
      const remaining = logs.filter((entry) => entry.device_id !== scopedDevice);
      logs.splice(0, logs.length, ...remaining);
    } else {
      logs.splice(0, logs.length);
    }

    if (!USE_DATABASE) {
      saveLogs();
    }

    broadcast("reset", {
      cleared,
      scope: scopedDevice || "all",
      server_time: new Date().toISOString(),
    });

    console.log(
      `[Bridge] Reset data (${scopedDevice || "semua device"}): ${cleared} entri dihapus.`,
    );

    sendJson(res, 200, {
      ok: true,
      cleared,
      scope: scopedDevice || "all",
      remaining: logs.length,
      server_time: new Date().toISOString(),
    });
  } catch (err) {
    console.error("[Bridge] Gagal reset data:", err.message);
    sendJson(res, 503, { error: "Gagal reset data", detail: err.message });
  }
}

const httpServer = http.createServer(async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", CORS_ORIGIN);
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") {
    res.statusCode = 204;
    res.end();
    return;
  }

  let url;
  try {
    url = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);
  } catch {
    sendJson(res, 400, { error: "URL tidak valid" });
    return;
  }

  try {
    if (url.pathname === "/api/stream" && req.method === "GET") {
      handleStream(req, res);
      return;
    }

    if (url.pathname === "/api/logs" && req.method === "GET") {
      handleGetLogs(res, url);
      return;
    }

    if (url.pathname === "/api/summary" && req.method === "GET") {
      handleSummary(res, url);
      return;
    }

    if (url.pathname === "/api/stats" && req.method === "GET") {
      handleSummary(res, url);
      return;
    }

    if (url.pathname === "/api/export" && req.method === "GET") {
      handleExport(res, url);
      return;
    }

    if (
      (url.pathname === "/api/reset" || url.pathname === "/api/logs") &&
      (req.method === "POST" || req.method === "DELETE")
    ) {
      await handleReset(res, url);
      return;
    }

    if (url.pathname === "/" && req.method === "GET") {
      sendJson(res, 200, {
        status: "Bridge API is running",
        port: API_PORT,
        useDatabase: USE_DATABASE,
        mqtt: {
          connected: mqttClient.connected,
          url: MQTT_URL,
          topic: MQTT_TOPIC,
        },
        endpoints: [
          "GET /api/logs",
          "GET /api/summary",
          "GET /api/stream (SSE)",
          "GET /api/export (CSV)",
          "POST /api/reset",
        ],
      });
      return;
    }

    sendJson(res, 404, { error: "Not Found" });
  } catch (err) {
    console.error("[Bridge] Request gagal:", err);
    if (!res.headersSent) {
      sendJson(res, 500, { error: "Internal Server Error", detail: err.message });
    } else {
      res.end();
    }
  }
});

httpServer.listen(API_PORT, () => {
  console.log(`[Bridge] HTTP API server running on http://localhost:${API_PORT}`);
});

// ===================== GRACEFUL SHUTDOWN =====================
function shutdown(signal) {
  console.log(`[Bridge] Menerima ${signal}, menutup layanan...`);

  if (!USE_DATABASE && dirty) saveLogs();

  mqttClient.end(false, {}, () => {
    httpServer.close(() => {
      if (pool) {
        pool
          .end()
          .catch(() => {})
          .finally(() => process.exit(0));
      } else {
        process.exit(0);
      }
    });
  });
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));
