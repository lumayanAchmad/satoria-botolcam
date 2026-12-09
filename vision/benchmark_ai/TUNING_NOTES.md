# Tuning Notes — Counter 2 (YOLOv8n + ByteTrack)

Dokumen ini mencatat keputusan rekayasa teknis pada pipeline penghitungan botol di `vision/benchmark_ai/`. Semua nilai konstanta di bawah merujuk pada `live_ryzen_onnx.py` dan `live_intel.py` (keduanya memakai `counting_logic.py` yang sama).

## 1. Filter ROI & Batas Dimensi Bounding Box

Kamera diarahkan ke jalur konveyor, sehingga bagian bawah frame ikut menangkap **panel sakelar** dan perangkat lain yang mirip botol. Tanpa filter, model sesekali mendeteksi panel tersebut sebagai `bottle` dan menghitungnya.

Dua lapis penyaring dipakai:

| Parameter | Nilai | Fungsi |
|---|---|---|
| `ROI_MAX_CENTROID_Y` | `255` | Menolak deteksi yang pusatnya (`centroid_y`) berada di bawah garis 255 px — area panel sakelar |
| `MAX_BOX_W` | `175` px | Menolak bounding box yang terlalu lebar (bukan botol) |
| `MAX_BOX_H` | `275` px | Menolak bounding box yang terlalu tinggi / gabungan beberapa objek |

Alasan:

- **`centroid_y < 255`** efektif karena botol yang sah selalu muncul di bagian atas frame (jalur konveyor), sedangkan panel sakelar berada tepat di bawahnya. Filter ini murah secara komputasi (hanya aritmetika pada koordinat) dan tidak mengganggu objek yang sudah terdeteksi.
- **Batas lebar/tinggi box** menangani kasus di mana model menggabungkan dua botol berdekatan atau mendeteksi objek besar lain menjadi satu box raksasa. Box seperti itu tidak mungkin berupa satu botol pada jarak kamera saat ini, sehingga aman dibuang.
- Filter dijalankan **sebelum** ByteTrack menerima deteksi, agar tracker tidak pernah membuat track untuk objek palsu. Ini mencegah hitungan "hantu" sekaligus mengurangi beban tracker.

## 2. Mekanisme Handoff & Anti-ID-Stealing

Botol bergerak melewati satu garis hitung vertikal `line_x = 480`. Saat botol melintas, ByteTrack kadang kehilangan ID lalu memberikan ID baru (ID switch) tepat di sekitar garis. Tanpa penanganan, satu botol bisa terhitung dua kali.

### 2.1 Handoff

Ketika sebuah track baru muncul di dekat garis, sistem mencari track lama yang hilang dan menganggapnya sebagai kelanjutan objek yang sama:

| Parameter | Nilai | Keterangan |
|---|---|---|
| `HANDOFF_LEFT_MARGIN` | `80` px | Zona pencarian di kiri `line_x` |
| `HANDOFF_RIGHT_MARGIN` | `80` px | Zona pencarian di kanan `line_x` |
| `HANDOFF_LOOKBACK` | `5` frame | Track lama masih dianggap "kandidat" selama 5 frame setelah hilang |
| `HANDOFF_VERT_TOL` | `60` px | Toleransi selisih posisi vertikal (`centroid_y`) antara track lama dan baru |

Logika: track baru di dalam margin 80 px dari `line_x` dianggap handoff dari track lama bila jarak vertikalnya ≤ 60 px dan track lama hilang ≤ 5 frame lalu. State hitung (sudah/belum melewati garis) diwariskan ke ID baru sehingga botol tidak dihitung ulang.

### 2.2 Anti-ID-Stealing

ID stealing terjadi saat track baru "mencuri" identitas track lain yang masih aktif, biasanya karena dua botol berdekatan. Penanganan:

- Handoff hanya berlaku untuk track lama yang **sudah hilang** (bukan track aktif), jadi ID yang masih hidup tidak bisa diambil alih.
- Pencocokan memakai kedekatan vertikal (`HANDOFF_VERT_TOL = 60` px) — dua botol pada baris berbeda tidak akan tertukar.
- `IGNORED_RIGHT_MARGIN = 125` px menandai zona di kanan garis; objek yang baru muncul langsung di zona itu (mis. masuk dari tepi frame) tidak dihitung sebagai lintasan baru yang sah.
- Setelah ID dianggap melewati garis, status `counted` disimpan per identitas objek (bukan hanya per track ID), sehingga pembentukan ID baru di dekat garis tidak menambah hitungan.

### 2.3 One-Way Conveyor Lock (ID stealing pada konveyor cepat)

Pada konveyor cepat, satu `track_id` bisa berpindah ke botol baru di belakang setelah botol sebelumnya (hijau) lewat. Untuk itu setiap track menyimpan `max_x` = `centroid_x` paling kanan yang pernah dicapai.

Jika ID sudah `counted` tetapi `centroid_x` turun lebih dari **35 px** dari `max_x` (atau berada di `centroid_x < line_x - 20`), ID dianggap dicuri:

- status `counted` dilepas (kembali merah),
- `max_x` dan riwayat posisi di-reset ke titik saat ini,
- botol baru dihitung `+1` saat melintasi `line_x = 480`.

Agar mekanisme ini tidak salah picu pada botol yang berhenti/bergetar tepat di garis, **guard `ONE_WAY_MIN_EXIT_PX` (max_x >= line_x + 30) Dihapus pada versi produksi** sehingga estafet ID di konveyor cepat langsung terdeteksi.

**Temuan Audit Visual** (video `botol_master_155611.mp4`, konveyor cepat lancar): tanpa guard tersebut, sistem berhasil menangkap estafet ID yang dilakukan ByteTrack — satu `track_id` (mis. ID 69) dialihkan secara berurutan ke 30 botol berbeda. Pengujian `debug_count_115.py` tanpa guard menghasilkan **Crossed = 115** botol pada video 1,13 menit ini, menyahkan bahwa setiap retracking di konveyor cepat dianggap botol baru yang sah.

Catatan: guard ini dihapus dalam versi produksi (`live_ryzen_onnx.py` dan `live_intel.py`) agar lancar di konveyor real-time, namun tetap memeriksa `centroid_x < max_x - 35` atau `centroid_x < line_x - 20` untuk mencegah ID stealing persilangan (crossing) di garis.

## 3. Pemilihan Format Inferensi

Model yang sama (`best.pt`) diekspor ke dua format berbeda sesuai karakter CPU target:

| Target | Format | Alasan |
|---|---|---|
| **AMD Ryzen 5 PRO 4650U** | **ONNX FP32** (`best.onnx`) | CPU AMD tidak punya akselerasi OpenVINO; ONNX Runtime (CPU EP) memberi hasil FP32 penuh tanpa quantisasi. |
| **Intel Core i5 Gen 11** | **OpenVINO FP16** (`best_openvino_model/`, `half=True`) | OpenVINO memanfaatkan instruksi Intel (VNNI/AVX-512) dan FP16 mempercepat inferensi tanpa penurunan akurasi berarti. |

Ekspor OpenVINO:

```bash
yolo export model=best.pt format=openvino imgsz=640 half=True
```

Catatan penting:

- **INT8 sengaja tidak dipakai untuk produksi.** Meski lebih cepat, quantisasi INT8 menurunkan presisi/recall pada objek kecil dan kondisi cahaya pabrik yang tidak seragam — terlihat pada evaluasi `counting_int8.py`. Pipeline INT8 hanya dipertahankan sebagai bahan evaluasi, bukan runtime.
- FP16 dipilih (bukan FP32) untuk Intel karena hemat memori dan lebih cepat, dengan selisih akurasi yang tidak terukur pada dataset ini.
- Konfigurasi lain disamakan antar perangkat (`imgsz=640`, `conf=0.35`, `line_x=480`, tracker `bytetrack_ryzen.yaml`) supaya perbandingan benchmark adil.

## 4. Profil Daya CPU

Performa CPU sangat dipengaruhi kebijakan daya. Agar benchmark reproducible, profil daya dikunci sebelum menjalankan tes:

| Perangkat | Profil | Keterangan |
|---|---|---|
| **AMD Ryzen 5 PRO 4650U** | **UXTU — Gaming 25W** | Menjaga TDP 25 W agar tidak throttle ke profil senyap; FPS lebih stabil sepanjang uji panjang. |
| **Intel Core i5 Gen 11** | **Best Performance (AC)** | Windows Power Plan *Best Performance* dengan charger tersambung, mencegah penurunan clock saat menganggur. |

Tanpa pengaturan ini, hasil FPS bisa turun drastis ketika laptop masuk mode hemat daya, sehingga angka benchmark tidak dapat dibandingkan.
