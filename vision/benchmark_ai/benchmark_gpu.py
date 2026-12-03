import statistics
import sys
import time

import cv2
from ultralytics import YOLO

VIDEO_PATH = "konveyor_sample.mp4"
MODEL_PATH = "yolov8n_openvino_model/"
CONF_THRESHOLD = 0.5
WARMUP_FRAMES = 30
MAX_FRAMES = 600
DEVICE = "intel:gpu"  # <<< ini yang beda dari benchmark_ai.py

print("[BENCHMARK GPU] Memuat model OpenVINO...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Gagal buka video")
    sys.exit(1)

fps_video = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"[BENCHMARK GPU] Video: {w}x{h} @ {fps_video:.1f} FPS")
print(f"[BENCHMARK GPU] Device: {DEVICE}")

print(f"[BENCHMARK GPU] Warmup {WARMUP_FRAMES} frame...")
for _ in range(WARMUP_FRAMES):
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    model(frame, verbose=False, conf=CONF_THRESHOLD, device=DEVICE)

print(f"[BENCHMARK GPU] Mengukur {MAX_FRAMES} frame...")
frame_times = []
inference_times = []
total_detections = 0
start = time.perf_counter()

for _ in range(MAX_FRAMES):
    t0 = time.perf_counter()
    ret, frame = cap.read()
    if not ret:
        break
    t1 = time.perf_counter()
    results = model(frame, verbose=False, conf=CONF_THRESHOLD, device=DEVICE)
    t2 = time.perf_counter()
    frame_times.append((t2 - t0) * 1000)
    inference_times.append((t2 - t1) * 1000)
    if results[0].boxes is not None:
        total_detections += len(results[0].boxes)

total_elapsed = time.perf_counter() - start
frames_done = len(frame_times)

avg_frame_ms = statistics.mean(frame_times)
avg_inf_ms = statistics.mean(inference_times)
p50_inf = statistics.median(inference_times)
p95_inf = statistics.quantiles(inference_times, n=20)[18]
p99_inf = statistics.quantiles(inference_times, n=100)[98]
fps_effective = 1000.0 / avg_frame_ms
fps_inference = 1000.0 / avg_inf_ms

print("\n" + "=" * 60)
print("📊 HASIL BENCHMARK — GPU MODE")
print("=" * 60)
print(f"Device                 : {DEVICE} (OpenVINO GPU.0)")
print(f"Frames processed       : {frames_done}")
print(f"Total waktu            : {total_elapsed:.2f} detik")
print(f"Total deteksi botol    : {total_detections}")
print()
print(f"⏱️  Frame time (total)   : {avg_frame_ms:.2f} ms")
print(f"🧠 Inference time (avg) : {avg_inf_ms:.2f} ms")
print(f"🧠 Inference p50        : {p50_inf:.2f} ms")
print(f"🧠 Inference p95        : {p95_inf:.2f} ms")
print(f"🧠 Inference p99        : {p99_inf:.2f} ms")
print()
print(f"🚀 FPS Efektif (total)  : {fps_effective:.2f} FPS")
print(f"🚀 FPS Inferensi (AI)   : {fps_inference:.2f} FPS")
print("=" * 60)
