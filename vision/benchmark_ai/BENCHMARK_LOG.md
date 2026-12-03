# Benchmark Log — Counter 2 (YOLOv8n + ByteTrack)

Perbandingan performa runtime CPU. Semua pengukuran memakai model `best.pt` yang sama, `imgsz=640`, `conf=0.35`, `line_x=480`, tracker `bytetrack_ryzen.yaml`, serta profil daya yang dijelaskan di [`TUNING_NOTES.md`](TUNING_NOTES.md).

## Tabel 1 — Video Master 1 Menit

- **Berkas**: `botol1menit360.mp4`
- **Resolusi / FPS**: 640×360 @ 15 FPS
- **Total frame**: 902
- **Ground truth**: ± 55 botol

| Perangkat | Format inferensi | FPS rata-rata | Botol terhitung | Catatan |
|---|---|---|---|---|
| **AMD Ryzen 5 PRO 4650U** | ONNX FP32 | **15,32** | **55** | Sesuai ground truth; runtime `live_ryzen_onnx.py --no-mqtt` |
| **Intel Core i5 Gen 11** | OpenVINO FP16 | — | — | *Diisi setelah tes* |

## Tabel 2 — Uji Stabilitas Panjang

- **Berkas**: `botol360p24fps.mp4`
- **Resolusi / FPS**: 640×360 @ 24 FPS
- **Total frame**: 5.215

| Perangkat | Format inferensi | FPS rata-rata | FPS min | FPS maks | Botol terhitung | Ignored | Durasi proses |
|---|---|---|---|---|---|---|---|
| **AMD Ryzen 5 PRO 4650U** | ONNX FP32 | **13,24** | **4,43** | **18,17** | **245** | **30** | **393,9 detik** |
| **Intel Core i5 Gen 11** | OpenVINO FP16 | — | — | — | — | — | — |

### Keterangan kolom

- **FPS rata-rata** — rata-rata FPS pemrosesan sepanjang video (bukan FPS sumber).
- **FPS min / maks** — nilai terendah/tertinggi pada jendela pengukuran; FPS min rendah menandakan frame dengan banyak objek atau throttling sesaat.
- **Botol terhitung** — total objek yang melewati `line_x = 480` setelah filter ROI, handoff, dan anti-ID-stealing.
- **Ignored** — deteksi yang lolos filter model tetapi ditolak filter ROI/dimensi (mis. panel sakelar bawah atau box terlalu besar).
- **Durasi proses** — waktu wall-clock memproses seluruh 5.215 frame.

> Baris Intel akan dilengkapi setelah pengujian pada laptop Intel Core i5 Gen 11 dengan model OpenVINO FP16 (`live_intel.py --no-mqtt`).
