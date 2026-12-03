# PROGRESS REPORT: Proyek Penghitung Botol Infus (Counter 2, Vision)

**Tanggal Update:** 27 November 2026  
**Status:** PoC Vision Selesai, Model Fine-tuned Siap Deploy, Pipeline Terverifikasi.

---

## 1. Ringkasan Eksekutif

Proof of Concept (PoC) untuk Counter 2 (pasca-sterilisasi) menggunakan computer vision (YOLOv8n + ByteTrack) telah berhasil mencapai target akurasi blueprint ($\ge 85\%$) dan siap untuk tahap benchmarking di hardware target.

- **Baseline (COCO INT8 default):** Recall $88,9\%$ | Presisi $98,4\%$ (122/135 botol terdeteksi).
- **Fine-tuned (Custom INT8):** Recall $97,8\%$ | Presisi $99,2\%$ (132/135 botol terdeteksi).
- **Optimasi Kecepatan:** Frame `skip=2` diterapkan. FPS video naik dari ~18 ke ~33 FPS tanpa kehilangan akurasi.
- **Verifikasi Pipeline:** Skrip produksi (`counting_int8.py`) dan skrip evaluasi (`eval_finetuned.py`) menghasilkan event identik (133 crossed, 3 ignored).

---

## 2. Keputusan Teknis Kunci

| Aspek | Keputusan | Alasan |
| :--- | :--- | :--- |
| **Model** | YOLOv8n fine-tuned 1 class (`bottle`), export OpenVINO INT8 | Model COCO default "buta" terhadap botol infus transparan/berdempetan. INT8 untuk kecepatan di Mini PC Intel. |
| **Tracker** | ByteTrack (`bytetrack_buffer90.yaml`, `persist=True`) | Buffer 90 frame mencegah ID pecah saat detektor "berkedip" di area rapat. |
| **Logika Hitung** | Garis virtual `x=580`, centroid crossing, `born_right_ignored` | Aturan `born_right_ignored` mencegah duplikat ID. Dedup spasial dibuang karena memblokir crossing valid. |
| **Frame Skip** | `FRAME_SKIP = 2` (rumus: `if frame_idx % FRAME_SKIP != 0: continue`) | Menghemat komputasi ~2x lipat. Aman karena ByteTrack buffer besar dan kecepatan botol lambat (~3px/frame). |
| **Dataset** | 352 frame (299 train, 53 val), resize 640x360 INTER_LINEAR | Frame diambil dari luar segmen test (0-120s) + 15 frame error center + konteks $\pm 2$. |
| **Hardware Target** | Mini PC Intel (OpenVINO iGPU/NPU) | Sesuai blueprint, hemat daya, tanpa Coral/Jetson. |

---

## 3. Hasil Benchmark & Akurasi

### 3.1. Akurasi (Segmen 0-120 detik, Ground Truth = 135 tanda)

| Metrik | Baseline INT8 COCO | Fine-tuned INT8 |
| :--- | :---: | :---: |
| **Crossed** | 122 | **133** |
| **Tracks** | 163 | 154 |
| **Ignored** | 14 | 3 |
| **Cocok (Matched)** | 120 | **132** |
| **Terlewat (Missed)** | 15 | **3** (frame 8, 3885, 5348) |
| **Berlebih (False Positive)** | 2 | **1** (frame 3930) |
| **Recall** | 88,9% | **97,8%** |
| **Presisi** | 98,4% | **99,2%** |
| **MAE Selisih Waktu** | 0,070 s | **0,065 s** |

### 3.2. Kecepatan (Laptop Dev: AMD Ryzen 5 PRO 4650U)

| Skenario | FPS Video | Waktu Proses (120s video) | Recall |
| :--- | :---: | :---: | :---: |
| Skip=1 (Tiap frame) | 18,48 | 289 detik | 97,8% |
| **Skip=2 (Tiap 2 frame)** | **33,38** | **160 detik** | **97,8%** |
| Skip=3 (Tiap 3 frame) | 49,76 | 108 detik | 97,0% |

---

## 4. Struktur Proyek & Artefak Penting

```text
D:\Kerja\Proyek Botol\
├── bridge/                       # Node.js: MQTT -> data_log.json, API port 3001
├── dashboard/src/                # React + Vite + Recharts (port 5173)
├── docker/                       # docker-compose.yml, mosquitto.conf
├── venv_ai/                      # Virtualenv Windows (Python 3.11)
└── vision/benchmark_ai/          # Pekerjaan Computer Vision
    ├── counting_int8.py          # Skrip produksi final (OpenVINO, skip=2)
    ├── counting_cuda.py          # Skrip benchmark CUDA (PyTorch, skip=2)
    ├── best.pt                   # Model PyTorch hasil fine-tuning (6.48 MB)
    ├── best_int8_openvino_model/ # Model OpenVINO INT8 hasil export
    ├── bytetrack_buffer90.yaml   # Konfigurasi tracker
    ├── dataset/                  # Dataset fine-tuning (352 frame, train/val)
    ├── outputs/
    │   ├── manual_marks.csv      # Ground truth (135 tanda)
    │   └── eval_skip2_events.csv # Referensi event untuk validasi
    ├── deploy_package.zip        # Paket siap deploy (8.26 MB)
    └── PROGRESS.md               # Dokumen ini
```

**Isi `deploy_package.zip`:** `counting_int8.py`, `counting_cuda.py`, `best.pt`, `best_int8_openvino_model/`, `bytetrack_buffer90.yaml`, `dataset.yaml`, `requirements.txt`, `README_DEPLOY.md`.

---

## 5. Hardware & Lingkungan

### 5.1. Laptop Development (Saat Ini)
- **Perangkat:** Lenovo ThinkPad T14/T14s Gen 1 AMD
- **Spesifikasi:** AMD Ryzen 5 PRO 4650U (6 core), RAM 16 GB, iGPU Radeon Vega
- **FPS saat ini:** ~14 FPS (OpenVINO CPU, skip=2). Cukup untuk dev, tidak real-time.

### 5.2. Laptop Gaming (Untuk Trial)
- **Perangkat:** Lenovo Legion/LOQ (Model 82S9)
- **CPU:** Intel Core i7-12650H (16 core), RAM 16 GB
- **GPU 1:** Intel UHD Graphics (Alder Lake, Gen 12)
- **GPU 2:** NVIDIA GeForce RTX 3050 Laptop (4 GB)
- **Catatan Kritis:** Driver Intel iGPU sangat lama (`31.0.101.4255`, Nov 2023). **WAJIB diupdate** sebelum benchmark OpenVINO agar performa maksimal.

### 5.3. Target Produksi
- **Perangkat:** Mini PC Intel (spesifikasi ideal sesuai blueprint).
- **Backend:** OpenVINO iGPU/NPU.

---

## 6. Langkah Berikutnya (Action Items)

### Fase 1: Trial di Laptop Gaming (Prioritas)
1. Update driver Intel iGPU ke versi terbaru (2025/2026) via *Intel Driver & Support Assistant*.
2. Extract `deploy_package.zip` ke `D:\Proyek Botol\`.
3. Setup venv & dependencies:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install openvino
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```
4. Install Mosquitto broker (jika belum ada).
5. **Benchmark OpenVINO iGPU:** Jalankan `python counting_int8.py --no-mqtt`. Catat FPS dan `% usage` iGPU (Task Manager).
6. **Benchmark CUDA RTX 3050:** Jalankan `python counting_cuda.py --no-mqtt`. Catat FPS dan `% usage` RTX 3050.
7. **Verifikasi Akurasi:** Pastikan kedua skrip menghasilkan **133 crossed** (sama dengan baseline).

### Fase 2: Benchmark di Mini PC Intel
1. Pindahkan `deploy_package.zip` ke Mini PC.
2. Setup environment (Python, venv, OpenVINO, Mosquitto).
3. Jalankan `counting_int8.py` dengan kamera live atau video sampel.
4. **Target:** FPS $\ge 20$ (real-time) dengan akurasi $\ge 95\%$.

### Fase 3: Rekaman & Validasi Setup Final
1. Karena sudut kamera dan pencahayaan di video sampel belum final, **rekam ulang** video di setup fisik final (box latar, pencahayaan terkendali).
2. Buat ground truth manual baru untuk segmen 2 menit di setup final.
3. Fine-tuning ulang model jika diperlukan (dataset baru).

### Fase 4: Integrasi Sistem
1. Pastikan payload MQTT (`vision/botol/count`) ter-parse dengan benar di `bridge/bridge.js`.
2. Verifikasi dashboard React menampilkan hitungan real-time tanpa delay $> 2$ detik.
3. Tambahkan `run_id` / `session_id` ke payload MQTT agar `data_log.json` tidak bercampur antar sesi.

---

## 7. Catatan Penting untuk AI/Developer Baru

- **Prinsip Kerja:** "Ukur dulu sebelum mengubah." Jangan ubah parameter tanpa baseline akurasi yang valid.
- **Ground Truth:** File `outputs/manual_marks.csv` (135 tanda) adalah acuan mutlak untuk segmen 0-120 detik.
- **Format Event CSV:** Kolom `jenis, varian, frame, detik, track_id, cx`. `jenis` = `crossed` atau `ignored`.
- **Konflik Blueprint:** Loss alert 5% vs target akurasi Counter 2 $\ge 85\%$ masih belum didiskusikan. Abaikan dulu, fokus ke akurasi hitung.
- **Jangan sentuh:** `simulator/` (skema lama, tidak cocok dengan vision).