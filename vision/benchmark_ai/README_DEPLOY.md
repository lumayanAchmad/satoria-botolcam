# Deploy Counting Botol - Paket Lengkap

Paket ini berisi dua skrip + model untuk dua backend:

| Backend | Skrip | Model | Target |
|---|---|---|---|
| OpenVINO INT8 | `counting_int8.py` | `best_int8_openvino_model/` | Mini PC Intel (CPU) |
| CUDA (PyTorch) | `counting_cuda.py` | `best.pt` | Laptop Gaming NVIDIA (mis. RTX 3050) |

Isi lain:
- `bytetrack_buffer90.yaml` - konfigurasi tracker ByteTrack
- `dataset.yaml` - referensi dataset (opsional)
- `requirements.txt` - daftar dependensi Python

> Video sumber `konveyor_sample.mp4` TIDAK disertakan (ukuran besar).
> Salin terpisah ke folder yang sama dengan skrip.

## 1. Prasyarat
- Python 3.11 (disarankan sama dengan mesin pengembang)
- Mini PC Intel (untuk OpenVINO) atau laptop dengan GPU NVIDIA (untuk CUDA)
- (Opsional) Mosquitto MQTT broker di `localhost:1883`

## 2. Buat virtual environment
```
python -m venv venv
```
Aktifkan venv:
- Windows: `venv\Scripts\activate`
- Linux  : `source venv/bin/activate`

## 3. Install dependensi
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Install runtime sesuai backend

### OpenVINO (Mini PC Intel)
Bila belum tercakup oleh `requirements.txt`:
```
pip install openvino
```

### CUDA (Laptop NVIDIA)
Pastikan driver NVIDIA dan PyTorch dengan dukungan CUDA terpasang.
Bila `torch` dari `requirements.txt` tidak cocok dengan CUDA Anda, install
ulang sesuai petunjuk https://pytorch.org. Cek ketersediaan GPU:
```
python -c "import torch; print(torch.cuda.is_available())"
```
Jika CUDA tidak tersedia, `counting_cuda.py` otomatis fallback ke CPU dan
mencetak peringatan.

## 5. File yang dibutuhkan
Letakkan di folder yang sama:
- `counting_int8.py`
- `best_int8_openvino_model/` (berisi `best.xml`, `best.bin`, `metadata.yaml`)
- `counting_cuda.py`
- `best.pt`
- `bytetrack_buffer90.yaml`
- `konveyor_sample.mp4` (video sumber)

## 6. Menjalankan

### OpenVINO (Mini PC Intel)
```
python counting_int8.py
```

### CUDA (Laptop Gaming)
```
python counting_cuda.py
```
Benchmark murni tanpa MQTT (disarankan untuk mengukur FPS):
```
python counting_cuda.py --no-mqtt
```
Testing cepat, batasi jumlah frame:
```
python counting_cuda.py --no-mqtt --max-frames 1000
```
Penjelasan argumen `counting_cuda.py`:
- `--no-mqtt` : nonaktifkan publish MQTT (benchmark murni).
- `--max-frames N` : proses hanya N frame pertama (default 0 = seluruh video).

## 7. MQTT / Mosquitto (opsional)
Pastikan broker Mosquitto sudah berjalan di `localhost:1883`, misalnya:
```
mosquitto -v
```
Skrip mempublikasikan hasil hitung ke topik `vision/botol/count`.
Nilai broker/port dapat diubah pada konstanta `MQTT_BROKER` dan
`MQTT_PORT` (kedua skrip memakai konfigurasi yang sama).

## Catatan
- `counting_int8.py`: model OpenVINO INT8, dioptimalkan untuk CPU Intel.
- `counting_cuda.py`: model `best.pt` (PyTorch), otomatis memakai GPU NVIDIA
  bila tersedia.
- Kedua skrip memakai `FRAME_SKIP = 2`, garis hitung `x = 580`, dan pipeline
  resize `640x360 INTER_LINEAR` (identik).
- Output video anotasi ditulis ke folder `outputs/` (dibuat otomatis).
