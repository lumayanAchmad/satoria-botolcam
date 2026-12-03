import statistics
import sys
import time

import cv2
from ultralytics import YOLO

# ===================== KONFIGURASI =====================
VIDEO_PATH = "konveyor_sample.mp4"
INT8_MODEL_PATH = "yolov8n_int8_openvino_model/"
FP_MODEL_PATH = "yolov8n_openvino_model/"
CONF_THRESHOLD = 0.5
OUTPUT_DIR = "outputs"
INT8_OUTPUT = f"{OUTPUT_DIR}/smoke_int8.mp4"
FP_OUTPUT = f"{OUTPUT_DIR}/smoke_fp.mp4"
PROGRESS_EVERY = 100  # laporkan progress tiap 100 frame
PROC_WIDTH = 640       # resize lebar sebelum inferensi (performa CPU)
IMGSZ = 640            # ukuran input model
MAX_FRAMES = 600       # batas frame per model (0 = semua frame)


def get_bottle_id(model, label="model"):
    """Ambil id kelas 'bottle' dari model.names (mendukung dict ataupun list)."""
    names = model.names
    if isinstance(names, dict):
        name_to_id = {v: k for k, v in names.items()}
    else:
        name_to_id = {name: i for i, name in enumerate(names)}
    bottle_id = name_to_id.get("bottle")
    if bottle_id is None:
        print(f"❌ Kelas 'bottle' tidak ditemukan di {label}.names:", names)
        sys.exit(1)
    return bottle_id


def run_detection(model_path, model, bottle_id, output_path):
    """
    Baca video frame-by-frame, deteksi hanya kelas bottle,
    simpan video anotasi, dan kembalikan statistik.
    """
    print(f"\n{'=' * 60}")
    print(f"▶️  Proses model: {model_path}")
    print(f"{'=' * 60}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("❌ Gagal buka video:", VIDEO_PATH)
        return None

    fps_video = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[SMOKE] Video: {w}x{h} @ {fps_video:.1f} FPS | total ~{total_frames_video} frame")

    # Dimensi output (resize ke PROC_WIDTH; anotasi disimpan pada resolusi ini)
    proc_w = PROC_WIDTH if PROC_WIDTH and w > PROC_WIDTH else w
    proc_h = int(h * proc_w / w)
    print(f"[SMOKE] Resize proses: {proc_w}x{proc_h} | imgsz={IMGSZ}")

    # Writer output
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps_video if fps_video > 0 else 30, (proc_w, proc_h))
    if not writer.isOpened():
        print("❌ Gagal membuat writer:", output_path)
        cap.release()
        return None

    detections_per_frame = []  # jumlah bottle per frame
    frame_times = []           # waktu proses per frame (ms)
    frame_idx = 0
    start = time.perf_counter()

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        if MAX_FRAMES and frame_idx >= MAX_FRAMES:
            break

        # Resize sebelum inferensi (performa CPU)
        pf = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)

        results = model(pf, verbose=False, conf=CONF_THRESHOLD, classes=[bottle_id], imgsz=IMGSZ)

        n_det = 0 if results[0].boxes is None else len(results[0].boxes)
        detections_per_frame.append(n_det)

        # Anotasi hanya jika ada botol (agar video lebih ringan); tetap tulis semua frame
        annotated = results[0].plot()
        writer.write(annotated)

        frame_times.append((time.perf_counter() - t0) * 1000)
        frame_idx += 1

        if frame_idx % PROGRESS_EVERY == 0:
            elapsed = time.perf_counter() - start
            live_fps = frame_idx / elapsed if elapsed > 0 else 0.0
            target = MAX_FRAMES if MAX_FRAMES else total_frames_video
            print(
                f"   [progress] frame {frame_idx}/{target} | "
                f"FPS live {live_fps:.1f} | botol frame ini {n_det} | "
                f"total botol {sum(detections_per_frame)}"
            )

    total_elapsed = time.perf_counter() - start
    writer.release()
    cap.release()

    if frame_idx == 0:
        print("❌ Tidak ada frame yang diproses.")
        return None

    total_detections = sum(detections_per_frame)
    frames_with_bottle = sum(1 for n in detections_per_frame if n > 0)

    stats = {
        "model_path": model_path,
        "total_frames": frame_idx,
        "fps_avg": frame_idx / total_elapsed if total_elapsed > 0 else 0.0,
        "bottles_min": min(detections_per_frame),
        "bottles_max": max(detections_per_frame),
        "bottles_avg": statistics.mean(detections_per_frame),
        "total_detections": total_detections,
        "frames_with_bottle": frames_with_bottle,
        "output_path": output_path,
        "elapsed": total_elapsed,
    }
    return stats


def print_stats(stats, label):
    print(f"\n{'=' * 60}")
    print(f"📊 HASIL SMOKE TEST — {label}")
    print(f"{'=' * 60}")
    print(f"Model                  : {stats['model_path']}")
    print(f"Total frame diproses   : {stats['total_frames']}")
    print(f"Waktu total            : {stats['elapsed']:.2f} detik")
    print(f"FPS rata-rata          : {stats['fps_avg']:.2f} FPS")
    print()
    print(f"Deteksi bottle / frame : min={stats['bottles_min']}  "
          f"max={stats['bottles_max']}  avg={stats['bottles_avg']:.2f}")
    print(f"Total deteksi bottle   : {stats['total_detections']}")
    print(f"Frame yang ada bottle  : {stats['frames_with_bottle']} / {stats['total_frames']}")
    print(f"Output video           : {stats['output_path']}")
    print(f"{'=' * 60}")


def main():
    import os

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("🚀 SMOKE TEST: INT8 vs FP — deteksi bottle")
    print("=" * 60)

    # --- INT8 ---
    print(f"\n[SMOKE] Memuat model INT8: {INT8_MODEL_PATH}")
    int8_model = YOLO(INT8_MODEL_PATH, task="detect")
    int8_bottle_id = get_bottle_id(int8_model, "INT8")

    # --- FP ---
    print(f"[SMOKE] Memuat model FP: {FP_MODEL_PATH}")
    fp_model = YOLO(FP_MODEL_PATH, task="detect")
    fp_bottle_id = get_bottle_id(fp_model, "FP")

    print("\n[SMOKE] Kedua model berhasil dimuat ✅")

    # --- Jalankan INT8 ---
    int8_stats = run_detection(INT8_MODEL_PATH, int8_model, int8_bottle_id, INT8_OUTPUT)

    # --- Jalankan FP ---
    fp_stats = run_detection(FP_MODEL_PATH, fp_model, fp_bottle_id, FP_OUTPUT)

    # --- Ringkasan ---
    print("\n" + "#" * 60)
    print("#              RINGKASAN AKHIR SMOKE TEST              #")
    print("#" * 60)
    if int8_stats:
        print_stats(int8_stats, "INT8 (smoke_int8.mp4)")
    else:
        print("❌ INT8 gagal menghasilkan statistik.")
    if fp_stats:
        print_stats(fp_stats, "FP (smoke_fp.mp4)")
    else:
        print("❌ FP gagal menghasilkan statistik.")

    if int8_stats and fp_stats:
        print("\n" + "-" * 60)
        print("PERBANDINGAN INT8 vs FP:")
        print(f"  FPS rata-rata      : INT8 {int8_stats['fps_avg']:.2f} FPS vs "
              f"FP {fp_stats['fps_avg']:.2f} FPS")
        print(f"  Total deteksi      : INT8 {int8_stats['total_detections']} vs "
              f"FP {fp_stats['total_detections']}")
        print("-" * 60)

    print("\n✅ Smoke test selesai.")


if __name__ == "__main__":
    main()
