import statistics
import sys
import time

import cv2
from ultralytics import YOLO

# ===================== KONFIGURASI =====================
VIDEO_PATH = "konveyor_sample.mp4"
MODEL_PATH = "yolov8n_int8_openvino_model/"
CONF_THRESHOLD = 0.5
WARMUP_FRAMES = 30
MAX_FRAMES = 600

WINDOW_NAME = "Benchmark INT8 - YOLOv8 OpenVINO"
SHOW_DISPLAY = True
DISPLAY_EVERY_N = 1  # 1 = tiap frame; naikkan kalau CPU kewalahan
PACE_TO_VIDEO_FPS = (
    True  # tahan tempo ke FPS asli video (hanya efek kalau display aktif)
)

# ===================== LOAD MODEL =====================
print("[BENCHMARK INT8] Memuat model OpenVINO INT8...")
model = YOLO(MODEL_PATH)

names = model.names
if isinstance(names, dict):
    name_to_id = {v: k for k, v in names.items()}
else:
    name_to_id = {name: i for i, name in enumerate(names)}

BOTTLE_ID = name_to_id.get("bottle")
if BOTTLE_ID is None:
    print("❌ Kelas 'bottle' tidak ditemukan di model.names:", model.names)
    sys.exit(1)
print(f"[BENCHMARK INT8] Filter kelas: hanya 'bottle' (id={BOTTLE_ID})")

# ===================== VIDEO =====================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Gagal buka video")
    sys.exit(1)

fps_video = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"[BENCHMARK INT8] Video: {w}x{h} @ {fps_video:.1f} FPS")

if SHOW_DISPLAY:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

# ===================== WARMUP =====================
print(f"[BENCHMARK INT8] Warmup {WARMUP_FRAMES} frame...")
for i in range(WARMUP_FRAMES):
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue
    results = model(frame, verbose=False, conf=CONF_THRESHOLD, classes=[BOTTLE_ID])

    if SHOW_DISPLAY:
        annotated = results[0].plot()
        cv2.putText(
            annotated,
            f"WARMUP {i + 1}/{WARMUP_FRAMES}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imshow(WINDOW_NAME, annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("⏹️  Dihentikan user.")
            cap.release()
            cv2.destroyAllWindows()
            sys.exit(0)

# ===================== PENGUKURAN =====================
print(f"[BENCHMARK INT8] Mengukur {MAX_FRAMES} frame...")
frame_times = []
inference_times = []
total_detections = 0
start = time.perf_counter()
frames_done = 0

# Pacing setup
frame_interval = (1.0 / fps_video) if fps_video > 0 else 0.0
pacing_active = PACE_TO_VIDEO_FPS and SHOW_DISPLAY and frame_interval > 0
next_frame_time = time.perf_counter()

for i in range(MAX_FRAMES):
    t0 = time.perf_counter()
    ret, frame = cap.read()
    if not ret:
        break
    t1 = time.perf_counter()
    results = model(frame, verbose=False, conf=CONF_THRESHOLD, classes=[BOTTLE_ID])
    t2 = time.perf_counter()

    # --- Pencatatan timing (TIDAK termasuk imshow & sleep) ---
    frame_times.append((t2 - t0) * 1000)
    inference_times.append((t2 - t1) * 1000)
    n_det = 0
    if results[0].boxes is not None:
        n_det = len(results[0].boxes)
    total_detections += n_det
    frames_done = i + 1

    if SHOW_DISPLAY and (i % DISPLAY_EVERY_N == 0):
        annotated = results[0].plot()

        current_inf_ms = (t2 - t1) * 1000
        avg_inf_ms_run = statistics.mean(inference_times)
        elapsed = time.perf_counter() - start
        live_fps = frames_done / elapsed if elapsed > 0 else 0.0

        cv2.putText(
            annotated,
            f"Frame {frames_done}/{MAX_FRAMES}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            annotated,
            f"Inference: {current_inf_ms:.1f} ms | Avg: {avg_inf_ms_run:.1f} ms",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            annotated,
            f"Live FPS: {live_fps:.1f} | Botol frame ini: {n_det}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            annotated,
            f"Total botol terdeteksi: {total_detections}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        cv2.imshow(WINDOW_NAME, annotated)

        # ---- PACING: tahan tempo ke FPS asli video ----
        if pacing_active:
            next_frame_time += frame_interval * DISPLAY_EVERY_N
            sleep_time = next_frame_time - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                # Kita ketinggalan dari jadwal → reset (video akan slow motion)
                next_frame_time = time.perf_counter()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("⏹️  Dihentikan user.")
            break

total_elapsed = time.perf_counter() - start
frames_done = len(frame_times)

if SHOW_DISPLAY:
    cv2.destroyAllWindows()

# ===================== RINGKASAN =====================
avg_frame_ms = statistics.mean(frame_times)
avg_inf_ms = statistics.mean(inference_times)
p50_inf = statistics.median(inference_times)
p95_inf = statistics.quantiles(inference_times, n=20)[18]
p99_inf = statistics.quantiles(inference_times, n=100)[98]
fps_effective = 1000.0 / avg_frame_ms
fps_inference = 1000.0 / avg_inf_ms
fps_display = frames_done / total_elapsed if total_elapsed > 0 else 0.0

print("\n" + "=" * 60)
print("📊 HASIL BENCHMARK — INT8 CPU (filter: bottle saja)")
print("=" * 60)
print(f"Model                  : {MODEL_PATH}")
print(f"Kelas yang dideteksi   : bottle (id={BOTTLE_ID})")
print(f"Video source           : {w}x{h} @ {fps_video:.1f} FPS")
print(f"Pacing aktif           : {pacing_active}")
print(f"Frames processed       : {frames_done}")
print(f"Total waktu            : {total_elapsed:.2f} detik")
print(f"Total deteksi botol    : {total_detections}")
print()
print(f"⏱️  Frame time (proses)  : {avg_frame_ms:.2f} ms")
print(f"🧠 Inference time (avg) : {avg_inf_ms:.2f} ms")
print(f"🧠 Inference p50        : {p50_inf:.2f} ms")
print(f"🧠 Inference p95        : {p95_inf:.2f} ms")
print(f"🧠 Inference p99        : {p99_inf:.2f} ms")
print()
print(f"🚀 FPS Proses (murni)   : {fps_effective:.2f} FPS")
print(f"🚀 FPS Inferensi (AI)   : {fps_inference:.2f} FPS")
print(f"🖥️  FPS Tampilan (wall)  : {fps_display:.2f} FPS  (video: {fps_video:.1f} FPS)")
if fps_video > 0:
    ratio = fps_display / fps_video if fps_video > 0 else 0
    if 0.95 <= ratio <= 1.05:
        status = "✅ real-time"
    elif ratio < 0.95:
        status = "🐢 slow motion"
    else:
        status = "⚡ lebih cepat dari asli"
    print(f"🎬 Rasio kecepatan      : {ratio:.2f}x  ({status})")
print("=" * 60)
