"""prepare_deploy.py

Membuat paket deployment untuk Mini PC Intel menjadi satu file
`deploy_package.zip` di folder ini, plus `requirements.txt` dan
`README_DEPLOY.md`.

Isi paket:
  - counting_int8.py                    (skrip produksi OpenVINO / CPU Intel)
  - counting_cuda.py                    (skrip benchmark CUDA / PyTorch)
  - best_int8_openvino_model/           (model fine-tuned INT8, rekursif)
  - best.pt                             (model PyTorch untuk CUDA)
  - bytetrack_buffer90.yaml             (konfigurasi tracker)
  - dataset.yaml                        (opsional, referensi dataset)
  - requirements.txt                    (hasil `pip freeze` venv saat ini)
  - README_DEPLOY.md                    (instruksi setup di Mini PC)

Pemakaian:
  python prepare_deploy.py
"""

import subprocess
import sys
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent

ZIP_PATH = BASE / "deploy_package.zip"
REQ_PATH = BASE / "requirements.txt"
README_PATH = BASE / "README_DEPLOY.md"

# File wajib (harus ada)
REQUIRED_FILES = [
    "counting_int8.py",
    "counting_cuda.py",
    "best.pt",              # model PyTorch CUDA -> ditaruh di root zip
    "bytetrack_buffer90.yaml",
]

# Folder model (disalin rekursif, struktur dipertahankan)
MODEL_DIRS = [
    "best_int8_openvino_model",
]

# dataset.yaml opsional: cek di root lalu di dalam folder dataset/
DATASET_CANDIDATES = [
    BASE / "dataset.yaml",
    BASE / "dataset" / "dataset.yaml",
]

# Paket inti sebagai fallback bila `pip freeze` gagal
FALLBACK_REQUIREMENTS = [
    "ultralytics",
    "opencv-python",
    "openvino",
    "numpy",
    "paho-mqtt",
    "scipy",
    "PyYAML",
]

README_TEMPLATE = r"""# Deploy Counting Botol - Paket Lengkap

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
"""


def iter_dir_files(dirpath):
    """Semua file di bawah dirpath, tanpa __pycache__ / file .pyc."""
    for p in sorted(dirpath.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        yield p


def write_requirements():
    """Dump paket venv saat ini ke requirements.txt via `pip freeze`."""
    print(f"\n[REQ] Membuat {REQ_PATH.name} via 'pip freeze' ...")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("output 'pip freeze' kosong")
        REQ_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[REQ] OK: {len(lines)} paket -> {REQ_PATH.name}")
    except Exception as exc:
        print(f"[!] Gagal 'pip freeze': {exc}")
        print("[!] Fallback: menulis paket inti minimum.")
        REQ_PATH.write_text(
            "\n".join(FALLBACK_REQUIREMENTS) + "\n", encoding="utf-8"
        )
        print(f"[REQ] Fallback ditulis -> {REQ_PATH.name}")


def write_readme():
    """Tulis README_DEPLOY.md (instruksi setup Mini PC)."""
    print(f"[DOC] Membuat {README_PATH.name} ...")
    README_PATH.write_text(README_TEMPLATE, encoding="utf-8")
    print(f"[DOC] OK -> {README_PATH.name}")


def build_file_list():
    """Kembalikan (daftar (path_sumber, arcname), daftar_item_hilang)."""
    files = []
    missing = []

    for name in REQUIRED_FILES:
        src = BASE / name
        if src.is_file():
            files.append((src, name))
        else:
            missing.append(name)

    for dirname in MODEL_DIRS:
        src = BASE / dirname
        if src.is_dir():
            dir_files = list(iter_dir_files(src))
            if not dir_files:
                missing.append(dirname + "/ (kosong)")
                continue
            for f in dir_files:
                files.append((f, f.relative_to(BASE).as_posix()))
        else:
            missing.append(dirname + "/")

    dataset_src = next((c for c in DATASET_CANDIDATES if c.is_file()), None)
    if dataset_src is not None:
        # Simpan dengan nama "dataset.yaml" di root zip untuk referensi.
        files.append((dataset_src, "dataset.yaml"))
    else:
        print("[!] dataset.yaml tidak ditemukan (opsional) -> dilewati.")

    return files, missing


def main():
    print("=== prepare_deploy.py ===")
    print(f"[BASE] {BASE}")

    files, missing = build_file_list()
    if missing:
        print("\n[!] Item wajib tidak ditemukan:")
        for m in missing:
            print(f"    - {m}")
        print("[!] Lengkapi dulu, lalu jalankan ulang skrip ini.")
        return 1

    # Buat requirements.txt & README sebelum dimasukkan ke zip
    write_requirements()
    write_readme()

    # Tambahkan dua file hasil generate + daftar utama
    files.append((REQ_PATH, REQ_PATH.name))
    files.append((README_PATH, README_PATH.name))

    print(f"\n[ZIP] Menulis {ZIP_PATH.name} ...")
    total = len(files)
    written = 0
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in files:
            written += 1
            size = src.stat().st_size
            print(f"  [{written}/{total}] + {arcname}  ({size:,} bytes)")
            zf.write(src, arcname)

    zip_size = ZIP_PATH.stat().st_size
    print(f"\n[ZIP] Selesai: {ZIP_PATH.name}")
    print(f"      {written} file | {zip_size / (1024 * 1024):.2f} MB")
    print(f"      Lokasi: {ZIP_PATH}")
    print("=== SELESAI ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())