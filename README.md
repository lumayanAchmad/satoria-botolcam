# Satoria Bottle Vision & IoT Monitoring System

Sistem monitoring dan penghitungan botol infus secara **end-to-end**: dua titik hitung (Counter 1 dan Counter 2), broker MQTT, layanan bridge Node.js, dan dashboard React/Vite. Deteksi Counter 2 memakai **YOLOv8n fine-tuned + ByteTrack** yang berjalan **real-time di CPU standar** — tanpa GPU diskrit, Jetson, atau Coral TPU.

## Ringkasan Sistem

| Komponen | Peran | Teknologi |
|---|---|---|
| **Counter 1** | Hitung botol di titik masuk (pra-sterilisasi) | Sensor proximity pada ESP32; untuk pengembangan disimulasikan oleh `simulator/sim_c1.py` |
| **Counter 2** | Hitung botol di titik keluar (pasca-sterilisasi) | Edge AI YOLOv8n 1 kelas `bottle` + ByteTrack, ONNX Runtime / OpenVINO |
| **MQTT Broker** | Jalan data antar komponen | Eclipse Mosquitto 2 (`docker/`) |
| **Bridge** | Normalisasi payload, simpan log, sediakan API | Node.js (`bridge/bridge.js`), JSON buffer atau PostgreSQL |
| **Dashboard** | Visualisasi hitungan dan laju produksi | React 18 + Vite + Recharts (`dashboard/`) |
| **Database (opsional)** | Penyimpanan riwayat produksi | PostgreSQL 15 (`docker/init.sql`) |

```text
┌────────────────────────────┐        MQTT         ┌─────────────────────────┐
│ Counter 1                  │  vision/sim_c1/     │                         │
│ ESP32 / simulator          │ ────── count ─────▶ │   Mosquitto Broker      │
└────────────────────────────┘                     │   localhost:1883        │
                                                   │   (Docker)              │
┌────────────────────────────┐        MQTT         │                         │
│ Counter 2                  │  vision/botol/      │                         │
│ YOLOv8n + ByteTrack (CPU)  │ ────── count ─────▶ │                         │
└────────────────────────────┘                     └────────────┬────────────┘
                                                                │ subscribe
                                                                │ vision/+/count
                                                   ┌────────────▼────────────┐
                                                   │ Bridge Node.js          │
                                                   │ data_log.json / Postgres│
                                                   │ HTTP API :3001          │
                                                   └────────────┬────────────┘
                                                                │ GET /api/logs
                                                   ┌────────────▼────────────┐
                                                   │ Dashboard React + Vite  │
                                                   │ http://localhost:5173   │
                                                   └─────────────────────────┘
```

## Capaian Counter 2

Model terbaru adalah **YOLOv8n fine-tuned 1 kelas** (`bottle`) dengan `imgsz=640`, dievaluasi pada segmen uji 0–120 detik dengan ground truth 135 tanda.

| Metrik | Nilai |
|---|---|
| Akurasi (recall) | **97,8%** |
| Presisi | **99,2%** |
| Ukuran inferensi | `imgsz=640` |
| Perangkat | CPU standar (tanpa GPU diskrit / Coral TPU) |
| Benchmark video 1 menit | **15,32 FPS**, **55 botol** terhitung |
| Uji stabilitas 24 FPS | **13,24 FPS** rata-rata, **245 botol**, **30 ignored**, durasi proses **393,9 detik** |

Detail perangkat keras, metode pengukuran, dan baris pembanding Intel tersedia di [`vision/benchmark_ai/BENCHMARK_LOG.md`](vision/benchmark_ai/BENCHMARK_LOG.md). Keputusan tuning (ROI, handoff, format model, profil daya) dijelaskan di [`vision/benchmark_ai/TUNING_NOTES.md`](vision/benchmark_ai/TUNING_NOTES.md).

## Struktur Folder

```text
.
├── bridge/                      # Bridge MQTT → JSON/PostgreSQL + HTTP API
│   ├── bridge.js                # Subscribe vision/+/count, normalisasi, API :3001
│   ├── package.json
│   └── .env.example             # Contoh konfigurasi (salin menjadi .env)
├── dashboard/                   # Dashboard React + Vite + Recharts
│   ├── src/App.jsx              # Kartu total, laju 60 detik, grafik, tabel
│   ├── package.json
│   └── vite.config.js
├── docker/                      # Infrastruktur lokal
│   ├── docker-compose.yml       # Mosquitto + PostgreSQL
│   ├── mosquitto.conf           # Listener MQTT 1883 & WebSocket 9001
│   └── init.sql                 # Skema production_logs
├── simulator/                   # Counter 1 (simulasi sensor proximity)
│   └── sim_c1.py                # Publish ke vision/sim_c1/count tiap 5 detik
└── vision/
    ├── hitung_botol.py          # Prototipe awal (webcam + YOLOv8 COCO)
    └── benchmark_ai/            # Counter 2: riset, benchmark, dan runtime
        ├── live_ryzen_onnx.py   # Runtime AMD Ryzen / CPU umum (ONNX Runtime)
        ├── live_intel.py        # Runtime Intel Gen 11+ (OpenVINO FP16)
        ├── counting_int8.py     # Pipeline evaluasi OpenVINO INT8
        ├── counting_cuda.py     # Pipeline benchmark CUDA (opsional)
        ├── best.pt              # Model PyTorch hasil fine-tuning
        ├── best.onnx            # Model ONNX FP32 untuk CPU umum
        ├── best_int8_openvino_model/  # Model OpenVINO INT8 (evaluasi)
        ├── bytetrack_ryzen.yaml # Konfigurasi ByteTrack runtime
        ├── dataset/             # Dataset fine-tuning (train/val)
        ├── outputs/             # Hasil runtime (di-ignore Git)
        ├── TUNING_NOTES.md      # Catatan keputusan teknis
        └── BENCHMARK_LOG.md     # Log benchmark per perangkat
```

> Folder `best_openvino_model/` belum disertakan di repositori. Folder tersebut dibuat otomatis saat ekspor OpenVINO FP16 (lihat langkah Counter 2 di bawah).

## Alur Data & Kontrak MQTT

Semua counter mempublikasikan JSON ke topik masing-masing. Bridge berlangganan wildcard `vision/+/count`, sehingga penambahan counter baru cukup memakai topik dengan pola yang sama.

| Pengirim | Topik | Contoh payload |
|---|---|---|
| Counter 1 (ESP32/simulator) | `vision/sim_c1/count` | `{"device_id":"sim_c1","total_count":1,"timestamp":"2026-12-03T10:15:30Z"}` |
| Counter 2 (Edge AI) | `vision/botol/count` | `{"device_id":"cam_01","total_count":55,"timestamp":"2026-12-03T10:16:00Z","fps":15.32}` |
| Bridge (subscribe) | `vision/+/count` | — |

Bridge menormalisasi beberapa nama field lama:

- `counter_id` → `device_id`
- `total_passed` → `total_count`
- timestamp epoch (detik/milidetik) atau ISO-8601 → ISO-8601

Field opsional yang didukung: `session_id` dan `fps`. Entri tanpa `total_count`/`total_passed` yang valid akan diabaikan.

## Panduan Cepat Menjalankan

### 0. Prasyarat

- **Docker Desktop** (untuk Mosquitto dan PostgreSQL)
- **Node.js 18+** dan npm
- **Python 3.11** (disarankan)
- Git

### 1. Infrastruktur: Mosquitto + PostgreSQL

```bash
cd docker
docker compose up -d
```

Yang tersedia:

- MQTT `localhost:1883`
- MQTT over WebSocket `localhost:9001`
- PostgreSQL `localhost:5432` (user `admin`, password `password`, database `pabrik_infus`)

Hentikan dengan `docker compose down`.

### 2. Bridge Service (Node.js)

```bash
cd bridge
npm install
cp .env.example .env        # Windows: copy .env.example .env
npm start
```

Konfigurasi default (`.env`):

- `USE_DATABASE=false` → data disimpan ke `bridge/data_log.json` (buffer 5.000 entri)
- `USE_DATABASE=true` → data ditulis ke tabel PostgreSQL `production_logs`
- API berjalan di `http://localhost:3001`

Endpoint:

- `GET http://localhost:3001/` → status bridge + konfigurasi MQTT
- `GET http://localhost:3001/api/logs` → daftar log kronologis (`?device=`, `?limit=`, `?verdict=GOOD|NOTGOOD`)
- `GET http://localhost:3001/api/summary` → ringkasan KPI, kualitas, laju, tren per menit, dan log terbaru (`?device=`, `?minutes=`, `?limit=`)
- `GET http://localhost:3001/api/stream` → event real-time SSE (`hello`, `update`, `status`, `reset`)
- `GET http://localhost:3001/api/export` → unduh CSV (`?device=`, `?limit=`)
- `POST http://localhost:3001/api/reset` → hapus riwayat (`?device=` untuk satu perangkat saja)

### 3. Dashboard (React + Vite)

```bash
cd dashboard
npm install
npm run dev
```

Buka `http://localhost:5173`. Dashboard memakai polling 5 detik ke `http://localhost:3001/api/summary` dan stream SSE `/api/stream` untuk pembaruan instan. Tampilan mencakup kartu KPI (total, IN/OUT, GOOD/NOTGOOD, yield, defect rate, laju, FPS, latensi), grafik tren per menit, rasio kualitas, riwayat deteksi dengan filter, export CSV, dan reset counter dengan konfirmasi.

Base URL API dapat diganti lewat `VITE_API_URL` (default `http://localhost:3001`).

### 4. Counter 1: Simulator Sensor Proximity

```bash
# dari root proyek
pip install paho-mqtt
python simulator/sim_c1.py
```

Simulator mengirim satu hitungan setiap 5 detik ke `vision/sim_c1/count`. Pada implementasi produksi, ESP32 cukup mempublikasikan payload JSON dengan skema yang sama ke topik tersebut.

### 5. Counter 2: Edge AI YOLOv8

Aktifkan virtual environment Python yang sudah tersedia (mis. `venv_ai`), lalu install dependensi:

```bash
# Windows
venv_ai\Scripts\activate

# Linux/macOS
source venv_ai/bin/activate

pip install -r vision/benchmark_ai/requirements.txt
cd vision/benchmark_ai
```

#### A. AMD Ryzen / CPU Umum — ONNX Runtime (FP32)

```bash
python live_ryzen_onnx.py --video "../botol1menit360.mp4"
```

- Backend default: `onnx` (`best.onnx`, FP32)
- Default: `imgsz=640`, `conf=0.35`, `line_x=480`
- Publish MQTT ke `vision/botol/count` (gunakan `--no-mqtt` untuk benchmark murni)
- Opsi lain: `--record`, `--imgsz 640`, `--line-x 480`, `--conf 0.35`

#### B. Intel Core Gen 11+ — OpenVINO FP16

Ekspor model sekali saja:

```bash
yolo export model=best.pt format=openvino imgsz=640 half=True
```

Perintah tersebut menghasilkan folder `best_openvino_model/`. Setelah itu jalankan:

```bash
python live_intel.py --video "../botol1menit360.mp4"
```

- Backend default: `openvino` (`best_openvino_model/`, FP16)
- Parameter dan topik MQTT sama dengan runtime Ryzen
- Gunakan `--no-mqtt` untuk pengukuran FPS murni

#### Mode kamera live (opsional)

Runtime juga mendukung tangkapan jendela kamera, misalnya jendela `scrcpy`:

```bash
scrcpy --video-source=camera --camera-id=0 --camera-size=1280x720 --camera-fps=30 --no-control --no-audio --window-title="BotolCam"

python live_scrcpy.py --no-mqtt --line-x 480
```

## Dokumentasi Teknis

- [`vision/benchmark_ai/TUNING_NOTES.md`](vision/benchmark_ai/TUNING_NOTES.md) — ROI filter, handoff, anti-ID-stealing, pemilihan ONNX/OpenVINO, profil daya CPU.
- [`vision/benchmark_ai/BENCHMARK_LOG.md`](vision/benchmark_ai/BENCHMARK_LOG.md) — tabel perbandingan FPS dan hasil hitung per perangkat keras.
- [`vision/benchmark_ai/README_DEPLOY.md`](vision/benchmark_ai/README_DEPLOY.md) — paket deploy dan dependensi runtime.

## Catatan Operasional

- Jalankan Mosquitto sebelum bridge dan counter; bridge akan mencoba reconnect setiap 5 detik.
- Jika dashboard kosong, cek `http://localhost:3001/api/logs` dan pastikan topik MQTT yang dipakai sesuai (`vision/+/count`).
- Model `best.onnx` dan `best.pt` disimpan di repositori; file model pretrained `yolov8*.pt`, folder `*_openvino_model/`, video, dan hasil runtime diabaikan oleh Git.
- Untuk reproduksibilitas benchmark, gunakan video, konfigurasi model, dan profil daya yang sama seperti yang dicatat di `BENCHMARK_LOG.md`.
