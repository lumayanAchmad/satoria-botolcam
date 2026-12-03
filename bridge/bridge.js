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

// ===================== NORMALISASI DATA =====================
// Mengubah epoch (detik / milidetik) maupun string ISO menjadi ISO-8601 yang valid.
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

// Menyeragamkan payload (termasuk nama field lama) menjadi bentuk skema production_logs.
function normalizeEntry(raw, topic) {
  if (!raw || typeof raw !== "object") return null;

  const deviceId =
    raw.device_id !== undefined && raw.device_id !== null
      ? raw.device_id
      : raw.counter_id !== undefined && raw.counter_id !== null
        ? raw.counter_id
        : topic
          ? topic.split("/")[1]
          : "unknown";

  const totalCountRaw =
    raw.total_count !== undefined && raw.total_count !== null
      ? raw.total_count
      : raw.total_passed;

  if (totalCountRaw === undefined || totalCountRaw === null) {
    console.warn("[Bridge] Payload tanpa total_count/total_passed, diabaikan.");
    return null;
  }

  const totalCount = Number(totalCountRaw);
  if (!Number.isFinite(totalCount)) {
    console.warn("[Bridge] total_count bukan angka, diabaikan:", totalCountRaw);
    return null;
  }

  let fps = null;
  if (raw.fps !== undefined && raw.fps !== null && raw.fps !== "") {
    const parsedFps = Number(raw.fps);
    if (Number.isFinite(parsedFps)) fps = parsedFps;
  }

  return {
    device_id: String(deviceId),
    total_count: Math.trunc(totalCount),
    timestamp: normalizeTimestamp(raw.timestamp),
    session_id:
      raw.session_id !== undefined && raw.session_id !== null
        ? String(raw.session_id)
        : null,
    fps,
  };
}

// ===================== POSTGRESQL (pg.Pool) =====================
let pool = null;
if (USE_DATABASE) {
  const { Pool } = require("pg");
  pool = new Pool(DB_CONFIG);

  // Error pada idle client tidak boleh membuat proses crash.
  pool.on("error", (err) => {
    console.error("[Bridge] PostgreSQL pool error (idle client):", err.message);
  });

  pool
    .query("SELECT 1")
    .then(() => console.log("Terkoneksi ke PostgreSQL"))
    .catch((err) => console.error("Gagal koneksi PostgreSQL awal:", err.message));
} else {
  console.log("[Bridge] USE_DATABASE=false: mode console + file JSON (tanpa PostgreSQL)");
}

async function insertToDatabase(entry) {
  try {
    await pool.query(
      `INSERT INTO production_logs (timestamp, device_id, total_count, session_id, fps)
       VALUES ($1, $2, $3, $4, $5)`,
      [
        entry.timestamp,
        entry.device_id,
        entry.total_count,
        entry.session_id,
        entry.fps,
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

    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return;

    for (const item of parsed) {
      const entry = normalizeEntry(item);
      if (entry) logs.push(entry);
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

if (!USE_DATABASE) {
  loadExistingLogs();
  setInterval(() => {
    if (dirty) saveLogs();
  }, FLUSH_INTERVAL_MS);
}

// ===================== MQTT =====================
const mqttClient = mqtt.connect(MQTT_URL, {
  reconnectPeriod: 5000,
  connectTimeout: 10000,
});

mqttClient.on("connect", () => {
  console.log("Terkoneksi ke MQTT Broker");
  mqttClient.subscribe(MQTT_TOPIC);
  console.log(`[Bridge] Subscribe ke topik: ${MQTT_TOPIC}`);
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

  console.log(`[Bridge] Data masuk dari ${topic}:`, entry);

  if (USE_DATABASE) {
    await insertToDatabase(entry);
  } else {
    pushLog(entry);
    console.log(
      `[Bridge] Data masuk | device: ${entry.device_id} | count: ${entry.total_count} | buffered (${logs.length}/${MAX_BUFFER_ENTRIES})`,
    );
  }
});

mqttClient.on("error", (err) => {
  console.error("[Bridge] Error MQTT:", err.message);
});

mqttClient.on("reconnect", () => {
  console.log("[Bridge] Mencoba reconnect ke MQTT Broker...");
});

// ===================== HTTP API SERVER =====================
async function handleGetLogs(res) {
  try {
    if (USE_DATABASE && pool) {
      const result = await pool.query(
        `SELECT timestamp, device_id, total_count, session_id, fps
         FROM production_logs
         ORDER BY id DESC
         LIMIT $1`,
        [MAX_BUFFER_ENTRIES],
      );
      // Kembalikan urutan kronologis (lama -> baru) seperti data_log.json.
      res.statusCode = 200;
      res.end(JSON.stringify(result.rows.reverse()));
      return;
    }

    res.statusCode = 200;
    res.end(JSON.stringify(logs));
  } catch (err) {
    console.error("[Bridge] Gagal membaca logs:", err.message);
    res.statusCode = 503;
    res.end(JSON.stringify({ error: "Database unavailable", detail: err.message }));
  }
}

const httpServer = http.createServer(async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", CORS_ORIGIN);
  res.setHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  res.setHeader("Content-Type", "application/json");

  if (req.method === "OPTIONS") {
    res.statusCode = 204;
    res.end();
    return;
  }

  const url = (req.url || "").split("?")[0];

  if (url === "/api/logs") {
    await handleGetLogs(res);
  } else if (url === "/") {
    res.statusCode = 200;
    res.end(
      JSON.stringify({
        status: "Bridge API is running",
        port: API_PORT,
        useDatabase: USE_DATABASE,
      }),
    );
  } else {
    res.statusCode = 404;
    res.end(JSON.stringify({ error: "Not Found" }));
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
