"""benchmark_video.py

Benchmark offline yang 100% apple-to-apple antara backend OpenVINO INT8
dan CUDA (PyTorch) pada rekaman video (mis. `raw_640x360.mp4`).

Perbedaan antar backend HANYA pada cara model dimuat:
  - openvino : best_int8_openvino_model (INT8, CPU Intel)
  - cuda     : best.pt (PyTorch, GPU NVIDIA bila tersedia)

Pipeline selebihnya identik: conf=0.5, imgsz=640, classes=[0], resize
640x360 INTER_LINEAR, ByteTrack bytetrack_buffer90.yaml (persist=True),
garis hitung vertikal, aturan kiri->kanan + anti-double-count
(born_right_ignored) sama persis dengan live_scrcpy.py.

Setiap run menghasilkan folder sesi:
  outputs/bench_<backend>_<YYYYMMDD_HHMMSS>/
      annotated.mp4
      events.csv
      summary.txt

Pemakaian:
  python benchmark_video.py --video outputs/live_xxx/raw_640x360.mp4
  python benchmark_video.py --video raw.mp4 --backend cuda --no-show
  python benchmark_video.py --video raw.mp4 --line-x 480 --frame-skip 2
"""

import argparse
import csv
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

# ===================== PATH (pathlib) =====================
BASE = Path(__file__).resolve().parent

MODEL_OPENVINO = BASE / "best_int8_openvino_model"
MODEL_CUDA = BASE / "best.pt"

TRACKER_NAME = "bytetrack_buffer90.yaml"
TRACKER_PATH = BASE / TRACKER_NAME
TRACK_BUFFER = 90

OUTPUTS_DIR = BASE / "outputs"

# ===================== KONFIGURASI INFERENSI =====================
CONF_THRESHOLD = 0.5
CLASSES = [0]  # model fine-tuned 1 kelas: bottle
IMGSZ = 640

PROC_WIDTH = 640
PROC_HEIGHT = 360

LINE_X_DEFAULT = 480
FRAME_SKIP_DEFAULT = 1

PERSIST = True
SHOW_DISPLAY = True  # diubah oleh --no-show

PREVIEW_NAME = "Benchmark Video - Bottle"

# ===================== WARNA (sama dengan live_scrcpy.py) =====================
LINE_COLOR = (0, 255, 255)
BOX_COLOR_COUNTED = (0, 255, 0)
BOX_COLOR_UNCOUNTED = (255, 0, 0)
TEXT_COLOR = (0, 255, 255)
TEXT_BG = (0, 0, 0)

# ===================== EVENT LOG =====================
# Kolom identik dengan live_scrcpy.py
EVENT_HEADER = [
    "timestamp_iso", "elapsed_sec", "frame_idx", "jenis",
    "track_id", "cx", "cy", "conf", "fps_saat_ini",
]


def get_cpu_name():
    """Nama CPU untuk laporan (Windows registry, fallback ke platform)."""
    try:
        import winreg
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        try:
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if name:
                return " ".join(str(name).split())
        finally:
            winreg.CloseKey(key)
    except Exception:
        pass
    return platform.processor() or platform.machine() or "CPU"


def make_tracker_yaml(work_dir):
    """Pastikan bytetrack_buffer90.yaml tersedia (track_buffer=90)."""
    import yaml
    from ultralytics.utils.checks import check_yaml

    path = Path(work_dir) / TRACKER_NAME
    if path.exists():
        return str(path)

    with open(check_yaml("bytetrack.yaml"), encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["track_buffer"] = TRACK_BUFFER
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg, f)
    print(f"[BENCH] Tracker custom dibuat: {path} (track_buffer={TRACK_BUFFER})")
    return str(path)


def make_session_dir(backend):
    """Buat folder sesi outputs/bench_<backend>_<YYYYMMDD_HHMMSS>/."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = OUTPUTS_DIR / f"bench_{backend}_{stamp}"
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def open_event_log(path):
    """Buka events.csv dan kembalikan (file_handle, csv_writer)."""
    handle = open(path, "w", encoding="utf-8", newline="")
    writer = csv.writer(handle)
    writer.writerow(EVENT_HEADER)
    handle.flush()
    return handle, writer


def write_event(writer, handle, jenis, frame_idx, track_id, cx, cy, conf,
                fps_now, elapsed):
    """Tulis satu baris event lalu flush."""
    writer.writerow([
        datetime.now().astimezone().isoformat(timespec="milliseconds"),
        f"{elapsed:.3f}",
        frame_idx,
        jenis,
        track_id,
        f"{cx:.2f}",
        f"{cy:.2f}",
        f"{conf:.4f}",
        f"{fps_now:.2f}",
    ])
    handle.flush()


def format_bar(done, total, width=30):
    frac = (done / total) if total else 0.0
    frac = min(max(frac, 0.0), 1.0)
    filled = int(round(width * frac))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def draw_overlay(frame, total_count, fps, line_x):
    """Informasi di kiri atas: total count, FPS, posisi garis."""
    lines = [
        f"Total Count: {total_count}",
        f"FPS: {fps:.1f}",
        f"Line x: {line_x}",
    ]
    pad, line_h, box_w = 8, 24, 230
    box_h = pad * 2 + line_h * len(lines)
    cv2.rectangle(frame, (8, 8), (8 + box_w, 8 + box_h), TEXT_BG, -1)
    for i, text in enumerate(lines):
        cv2.putText(
            frame, text,
            (8 + pad + 4, 8 + pad + line_h * i + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75 if i == 0 else 0.55,
            TEXT_COLOR, 2 if i == 0 else 1,
        )


def load_model(backend):
    """Muat model sesuai backend. Kembalikan (model, device, hw_name)."""
    from ultralytics import YOLO

    if backend == "openvino":
        if not MODEL_OPENVINO.is_dir():
            print(f"[!] Model OpenVINO tidak ditemukan: {MODEL_OPENVINO}")
            return None, None, None
        cpu = get_cpu_name()
        print(f"[BENCH] Memuat OpenVINO INT8: {MODEL_OPENVINO.name}")
        print(f"[BENCH] Hardware: CPU - {cpu}")
        model = YOLO(str(MODEL_OPENVINO), task="detect")
        return model, "cpu", f"CPU - {cpu}"

    # ---- cuda ----
    import torch

    if not MODEL_CUDA.is_file():
        print(f"[!] Model CUDA tidak ditemukan: {MODEL_CUDA}")
        return None, None, None

    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        hw_name = f"CPU - {get_cpu_name()} (CUDA tidak tersedia)"
        print("\u26a0\ufe0f CUDA tidak tersedia, fallback ke CPU")
        print(f"[BENCH] Hardware: {hw_name}")
    else:
        gpu_name = torch.cuda.get_device_name(0)
        hw_name = f"GPU - {gpu_name}"
        print(f"[BENCH] Hardware: {hw_name}")

    print(f"[BENCH] Memuat PyTorch: {MODEL_CUDA.name}")
    model = YOLO(str(MODEL_CUDA), task="detect")
    return model, device, hw_name


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Benchmark offline OpenVINO vs CUDA pada rekaman video "
                     "(pipeline identik).")
    )
    parser.add_argument(
        "--video", required=True,
        help="Path file video input.",
    )
    parser.add_argument(
        "--backend", choices=["openvino", "cuda"], default="openvino",
        help="Backend inferensi (default: openvino).",
    )
    parser.add_argument(
        "--line-x", type=int, default=LINE_X_DEFAULT,
        help=f"Posisi garis hitung vertikal (default: {LINE_X_DEFAULT}).",
    )
    parser.add_argument(
        "--frame-skip", type=int, default=FRAME_SKIP_DEFAULT,
        help=f"Proses setiap frame ke-N (default: {FRAME_SKIP_DEFAULT}).",
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Matikan preview (benchmark murni tanpa beban rendering).",
    )
    return parser.parse_args(argv)


def main(args):
    global SHOW_DISPLAY
    SHOW_DISPLAY = not args.no_show

    backend = args.backend
    frame_skip = max(1, int(args.frame_skip))

    video_path = Path(args.video)
    if not video_path.is_absolute():
        candidate = (Path.cwd() / video_path)
        if candidate.is_file():
            video_path = candidate
        else:
            video_path = BASE / video_path

    print("=" * 60)
    print("BENCHMARK VIDEO - OpenVINO vs CUDA")
    print(f"Backend   : {backend}")
    print(f"Video     : {video_path}")
    print(f"Frame skip: {frame_skip}")
    print(f"Preview   : {'off' if args.no_show else 'on'}")
    print("=" * 60)

    if not video_path.is_file():
        print(f"[!] Video tidak ditemukan: {video_path}")
        return 1

    model, device, hw_name = load_model(backend)
    if model is None:
        return 1

    tracker_path = make_tracker_yaml(BASE)
    print(f"[BENCH] Tracker: {tracker_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[!] Gagal membuka video: {video_path}")
        return 1

    fps_video = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[BENCH] Video: {w}x{h} @ {fps_video:.2f} FPS | "
          f"total ~{total_frames_video} frame")

    # Resize pra-proses: lebar 640 (tidak memperbesar video kecil)
    proc_w = PROC_WIDTH if PROC_WIDTH and w > PROC_WIDTH else w
    proc_h = int(round(h * proc_w / w)) if w else PROC_HEIGHT

    line_x = max(1, min(int(args.line_x), proc_w - 1))
    print(f"[BENCH] Preprocess {proc_w}x{proc_h} INTER_LINEAR | garis x={line_x}")

    # ===================== SESI =====================
    session_dir = make_session_dir(backend)
    start_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[SESI] Folder: {session_dir}")

    events_path = session_dir / "events.csv"
    events_handle, events_writer = open_event_log(events_path)
    print(f"[SESI] Event log: {events_path.name}")

    base_fps = fps_video if fps_video > 0 else 30.0
    out_fps = base_fps / frame_skip if frame_skip > 1 else base_fps
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_video = session_dir / "annotated.mp4"
    writer = cv2.VideoWriter(str(output_video), fourcc, out_fps, (proc_w, proc_h))
    if not writer.isOpened():
        print(f"[!] Gagal membuat writer: {output_video}")
        events_handle.close()
        cap.release()
        return 1
    print(f"[REKAM] {output_video.name} @ {out_fps:.2f} FPS")

    # ===================== STATE COUNTING =====================
    prev_centroid_x = {}
    counted_ids = set()
    total_count = 0
    ignored_after_line = set()
    all_track_ids = set()

    frame_idx = 0        # nomor frame ASLI video
    frames_read = 0      # frame yang berhasil dibaca (grab)
    processed_frames = 0  # frame yang diinferensi

    fps_min = float("inf")
    fps_max = 0.0
    fps_last = 0.0
    block_counts = {}
    last_t = time.perf_counter()
    start_time = time.perf_counter()

    print("[BENCH] Mulai memproses...")

    try:
        while True:
            ret = cap.grab()
            if not ret:
                break
            frames_read += 1

            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            ret, frame = cap.retrieve()
            if not ret:
                break

            pf = cv2.resize(
                frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR
            )

            track_kwargs = dict(
                tracker=tracker_path,
                persist=PERSIST,
                conf=CONF_THRESHOLD,
                classes=CLASSES,
                imgsz=IMGSZ,
                verbose=False,
            )
            if backend == "cuda":
                track_kwargs["device"] = device

            results = model.track(pf, **track_kwargs)

            annotated = pf.copy()
            cv2.line(
                annotated, (line_x, 0), (line_x, proc_h), LINE_COLOR, 3
            )

            boxes = results[0].boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxy = boxes.xyxy.cpu().tolist()
                cls = boxes.cls.int().cpu().tolist()
                confs = boxes.conf.cpu().tolist()

                elapsed_now = time.perf_counter() - start_time

                for track_id, box, c, cf in zip(ids, xyxy, cls, confs):
                    if c not in CLASSES:
                        continue

                    x1, y1, x2, y2 = box
                    centroid_x = (x1 + x2) / 2.0
                    centroid_y = (y1 + y2) / 2.0
                    all_track_ids.add(track_id)

                    # Anti-double-count: ID lahir di kanan garis
                    if (
                        track_id not in prev_centroid_x
                        and track_id not in ignored_after_line
                        and centroid_x >= line_x
                    ):
                        ignored_after_line.add(track_id)
                        write_event(
                            events_writer, events_handle, "ignored",
                            frame_idx, track_id, centroid_x, centroid_y,
                            cf, fps_last, elapsed_now,
                        )
                        prev_centroid_x[track_id] = centroid_x
                        continue

                    # Counting kiri -> kanan
                    if track_id in prev_centroid_x:
                        prev_x = prev_centroid_x[track_id]
                        if prev_x < line_x and centroid_x >= line_x:
                            if track_id not in counted_ids:
                                counted_ids.add(track_id)
                                total_count += 1
                                write_event(
                                    events_writer, events_handle, "crossed",
                                    frame_idx, track_id, centroid_x,
                                    centroid_y, cf, fps_last, elapsed_now,
                                )
                                minute_idx = int(elapsed_now // 60)
                                block_counts[minute_idx] = (
                                    block_counts.get(minute_idx, 0) + 1
                                )

                    prev_centroid_x[track_id] = centroid_x

                    color = (
                        BOX_COLOR_COUNTED
                        if track_id in counted_ids
                        else BOX_COLOR_UNCOUNTED
                    )
                    cv2.rectangle(
                        annotated,
                        (int(x1), int(y1)), (int(x2), int(y2)),
                        color, 2,
                    )
                    cv2.putText(
                        annotated, f"ID {track_id}",
                        (int(x1), max(int(y1) - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                    )

            processed_frames += 1
            now = time.perf_counter()
            fps_now = processed_frames / (now - start_time) if now > start_time else 0.0
            fps_last = fps_now

            dt_now = now - last_t
            last_t = now
            inst = 1.0 / dt_now if dt_now > 0 else 0.0
            if processed_frames > 1 and inst > 0:
                fps_min = min(fps_min, inst)
                fps_max = max(fps_max, inst)

            draw_overlay(annotated, total_count, fps_now, line_x)
            writer.write(annotated)

            # Progress bar
            total_target = total_frames_video if total_frames_video else frames_read
            line = (
                f"{format_bar(frame_idx, total_target)} "
                f"{frame_idx}/{total_target} | crossed {total_count} | "
                f"{fps_now:.1f} FPS"
            )
            if sys.stdout.isatty():
                sys.stdout.write("\r" + line + "   ")
                sys.stdout.flush()
            elif processed_frames % 200 == 0:
                print(line)

            if SHOW_DISPLAY:
                cv2.imshow(PREVIEW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("\n[BENCH] Dihentikan user.")
                    break

            frame_idx += 1
    except KeyboardInterrupt:
        print("\n[BENCH] Dihentikan (Ctrl+C).")
    finally:
        writer.release()
        cap.release()
        try:
            events_handle.flush()
            events_handle.close()
        except Exception:
            pass
        cv2.destroyAllWindows()

    # ===================== REKAP =====================
    elapsed = time.perf_counter() - start_time
    end_iso = datetime.now().astimezone().isoformat(timespec="seconds")

    fps_process_avg = processed_frames / elapsed if elapsed > 0 else 0.0
    fps_video_eff = frames_read / elapsed if elapsed > 0 else 0.0
    fps_min_out = 0.0 if fps_min == float("inf") else fps_min

    rate_per_min = (total_count / (elapsed / 60.0)) if elapsed > 0 else 0.0
    total_minutes = int(elapsed // 60) + (1 if elapsed % 60 > 0 else 0)
    block_lines = [
        f"  menit ke-{m + 1}: {block_counts.get(m, 0)} botol"
        for m in range(total_minutes)
    ]
    if not block_lines:
        block_lines.append("  (belum ada botol terhitung)")

    summary_lines = [
        f"=== RINGKASAN BENCHMARK VIDEO ({backend.upper()}) ===",
        f"Folder sesi      : {session_dir}",
        "",
        "--- Waktu ---",
        f"Mulai            : {start_iso}",
        f"Selesai          : {end_iso}",
        f"Durasi           : {elapsed:.1f} detik ({elapsed / 60.0:.2f} menit)",
        "",
        "--- Konfigurasi ---",
        f"Video            : {video_path}",
        f"Backend          : {backend}",
        f"Hardware         : {hw_name}",
        f"frame_skip       : {frame_skip}",
        f"line_x           : {line_x}",
        f"conf / imgsz     : {CONF_THRESHOLD} / {IMGSZ}",
        f"Tracker          : {TRACKER_NAME} (persist={PERSIST})",
        "",
        "--- Performa ---",
        f"Total frame video    : {frames_read}",
        f"Total frame diproses : {processed_frames}",
        f"FPS Video            : {fps_video_eff:.2f}",
        f"FPS Proses (avg)     : {fps_process_avg:.2f}",
        f"FPS Proses (min)     : {fps_min_out:.2f}",
        f"FPS Proses (max)     : {fps_max:.2f}",
        "",
        "--- Hitungan ---",
        f"Crossed (dihitung) : {total_count}",
        f"Ignored (kanan)    : {len(ignored_after_line)}",
        f"Unique track ID    : {len(all_track_ids)}",
        f"Laju produksi      : {rate_per_min:.1f} botol/menit",
        "",
        "--- Botol per menit ---",
        *block_lines,
        "",
        "--- File tersimpan ---",
    ]

    summary_path = session_dir / "summary.txt"
    session_files = sorted(
        p.name for p in session_dir.iterdir()
        if p.is_file() and p.name != summary_path.name
    )
    summary_lines += [f"  {name}" for name in session_files]
    summary_lines.append(f"  {summary_path.name}")
    summary_lines.append("=========================================")

    try:
        summary_path.write_text(
            "\n".join(summary_lines) + "\n", encoding="utf-8"
        )
    except Exception as exc:
        print(f"[!] Gagal menulis summary.txt: {exc}")

    for line in summary_lines:
        print(line)

    return 0


if __name__ == "__main__":
    sys.exit(main(parse_args()))