import os
import statistics
import sys
import time

# 1. Set thread SEBELUM import ultralytics
NUM_THREADS = 6
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["OPENVINO_NUM_THREADS"] = str(NUM_THREADS)

import cv2
import openvino as ov
import openvino.properties.hint as hints
from ultralytics import YOLO

# ===================== KONFIG =====================
VIDEO_PATH = "konveyor_sample.mp4"
MODEL_PATH = "yolov8n_openvino_model/"
CONF_THRESHOLD = 0.5
WARMUP_FRAMES = 30
MAX_FRAMES = 600
PROC_WIDTH = 640
IMGSZ = 640
SHOW_DISPLAY = True
DISPLAY_EVERY_N = 1
PACE_TO_VIDEO_FPS = True
WINDOW_NAME = "Benchmark INT8 - YOLOv8 OpenVINO"

# ===================== LOAD MODEL & FILTER =====================
print(f"[BENCHMARK] Memuat model {MODEL_PATH}...")
model = YOLO(MODEL_PATH, task="detect")

names = model.names
name_to_id = (
    {v: k for k, v in names.items()}
    if isinstance(names, dict)
    else {n: i for i, n in enumerate(names)}
)
BOTTLE_ID = name_to_id.get("bottle")
if BOTTLE_ID is None:
    print("❌ Kelas 'bottle' tidak ditemukan:", names)
    sys.exit(1)


# ===================== FUNGSI OVERRIDE OPENVINO (DIPERBAIKI) =====================
def override_openvino_mode(yolo_model, xml_path, device="CPU", num_threads=6):
    """
    1. Pastikan predictor sudah diinisialisasi.
    2. Kompilasi ulang model OpenVINO dengan mode THROUGHPUT.
    3. Ganti ov_compiled_model milik predictor.
    """
    # --- Langkah 1: inisialisasi predictor jika masih None ---
    if yolo_model.predictor is None:
        print("[BENCHMARK] Predictor belum ada, inisialisasi manual...")
        custom = {"conf": CONF_THRESHOLD, "batch": 1, "save": False, "mode": "predict"}
        args = {**yolo_model.overrides, **custom}
        yolo_model.predictor = yolo_model._smart_load("predictor")(
            overrides=args, _callbacks=yolo_model.callbacks
        )
        yolo_model.predictor.setup_model(model=yolo_model.model)

    # --- Langkah 2: kompilasi ulang model OpenVINO ---
    core = ov.Core()
    ov_model = core.read_model(xml_path)
    config = {
        hints.performance_mode: hints.PerformanceMode.THROUGHPUT,
        "INFERENCE_NUM_THREADS": str(num_threads),
        "NUM_STREAMS": "1",
    }
    compiled = core.compile_model(ov_model, device, config)

    # --- Langkah 3: pasang ke predictor ---
    yolo_model.predictor.model.ov_compiled_model = compiled
    print(
        f"[BENCHMARK] ✅ Override OpenVINO: device={device}, "
        f"hint=THROUGHPUT, threads={num_threads}"
    )


# Jalankan override
import pathlib

xml_file = next(pathlib.Path(MODEL_PATH).glob("*.xml"))
override_openvino_mode(model, str(xml_file), device="CPU", num_threads=NUM_THREADS)
print(f"[BENCHMARK] Threads={NUM_THREADS}, mode=THROUGHPUT")

# ===================== VIDEO & DISPLAY =====================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Gagal buka video")
    sys.exit(1)

fps_video = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"[BENCHMARK] Video: {w}x{h} @ {fps_video:.1f} FPS")

if SHOW_DISPLAY:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)


def prep(frame):
    if PROC_WIDTH and w > PROC_WIDTH:
        nh = int(h * PROC_WIDTH / w)
        return cv2.resize(frame, (PROC_WIDTH, nh), interpolation=cv2.INTER_LINEAR)
    return frame


# ===================== WARMUP =====================
print(f"[BENCHMARK] Warmup {WARMUP_FRAMES} frame...")
for i in range(WARMUP_FRAMES):
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue
    pf = prep(frame)
    results = model(
        pf, verbose=False, conf=CONF_THRESHOLD, classes=[BOTTLE_ID], imgsz=IMGSZ
    )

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
            cap.release()
            cv2.destroyAllWindows()
            sys.exit(0)

# ===================== PENGUKURAN =====================
print(f"[BENCHMARK] Mengukur {MAX_FRAMES} frame...")
frame_times, inference_times = [], []
total_detections = 0
start = time.perf_counter()
frames_done = 0
frame_interval = (1.0 / fps_video) if fps_video > 0 else 0.0
pacing_active = PACE_TO_VIDEO_FPS and SHOW_DISPLAY and frame_interval > 0
next_frame_time = time.perf_counter()

for i in range(MAX_FRAMES):
    t0 = time.perf_counter()
    ret, frame = cap.read()
    if not ret:
        break
    pf = prep(frame)
    t1 = time.perf_counter()
    results = model(
        pf, verbose=False, conf=CONF_THRESHOLD, classes=[BOTTLE_ID], imgsz=IMGSZ
    )
    t2 = time.perf_counter()

    frame_times.append((t2 - t0) * 1000)
    inference_times.append((t2 - t1) * 1000)
    n_det = 0 if results[0].boxes is None else len(results[0].boxes)
    total_detections += n_det
    frames_done = i + 1

    if SHOW_DISPLAY and (i % DISPLAY_EVERY_N == 0):
        annotated = results[0].plot()
        current_inf = (t2 - t1) * 1000
        avg_inf = statistics.mean(inference_times)
        live_fps = frames_done / (time.perf_counter() - start)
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
            f"Inf: {current_inf:.1f}ms | Avg: {avg_inf:.1f}ms | Th:{NUM_THREADS}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            annotated,
            f"Live FPS: {live_fps:.1f} | Botol: {n_det}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            annotated,
            f"Total botol: {total_detections}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.imshow(WINDOW_NAME, annotated)

        if pacing_active:
            next_frame_time += frame_interval * DISPLAY_EVERY_N
            st = next_frame_time - time.perf_counter()
            if st > 0:
                time.sleep(st)
            else:
                next_frame_time = time.perf_counter()
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

total_elapsed = time.perf_counter() - start
frames_done = len(frame_times)
if SHOW_DISPLAY:
    cv2.destroyAllWindows()

# ===================== RINGKASAN =====================
avg_frame_ms = statistics.mean(frame_times)
avg_inf_ms = statistics.mean(inference_times)
p50 = statistics.median(inference_times)
p95 = statistics.quantiles(inference_times, n=20)[18]
p99 = statistics.quantiles(inference_times, n=100)[98]
fps_proc = 1000.0 / avg_frame_ms
fps_inf = 1000.0 / avg_inf_ms
fps_disp = frames_done / total_elapsed if total_elapsed > 0 else 0.0

print("\n" + "=" * 60)
print("📊 HASIL BENCHMARK — INT8 CPU (THROUGHPUT mode via override)")
print("=" * 60)
print(f"Model / imgsz / PROC_WIDTH : {MODEL_PATH} / {IMGSZ} / {PROC_WIDTH}")
print(f"Threads / OpenVINO hint    : {NUM_THREADS} / THROUGHPUT")
print(f"Video source               : {w}x{h} @ {fps_video:.1f} FPS")
print(f"Frames / waktu total       : {frames_done} / {total_elapsed:.2f} s")
print(f"Total deteksi botol        : {total_detections}")
print()
print(f"⏱️  Frame time (proses)      : {avg_frame_ms:.2f} ms")
print(f"🧠 Inference avg / p50     : {avg_inf_ms:.2f} / {p50:.2f} ms")
print(f"🧠 Inference p95 / p99     : {p95:.2f} / {p99:.2f} ms")
print()
print(f"🚀 FPS Proses (murni)      : {fps_proc:.2f} FPS")
print(f"🚀 FPS Inferensi           : {fps_inf:.2f} FPS")
print(f"🖥️  FPS Tampilan (wall)     : {fps_disp:.2f} FPS  (video: {fps_video:.1f} FPS)")
if fps_video > 0:
    ratio = fps_disp / fps_video
    status = (
        "✅ real-time"
        if 0.95 <= ratio <= 1.05
        else "🐢 slow motion"
        if ratio < 0.95
        else "⚡ lebih cepat"
    )
    print(f"🎬 Rasio kecepatan         : {ratio:.2f}x  ({status})")
print("=" * 60)
