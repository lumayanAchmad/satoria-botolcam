"""eval_finetuned.py

Evaluasi model hasil fine-tuning (OpenVINO INT8) pada segmen 0-120 detik,
memakai logika yang identik dengan eval_segment.py / counting_int8.py
sehingga hasilnya apple-to-apple dengan baseline INT8 COCO.

Alur:
  1. Tracking + counting pada frame 0..5348 (garis x = 580, ByteTrack
     track_buffer=90, tanpa dedup spasial).
  2. Tulis outputs/eval_finetuned_events.csv
     (jenis, varian, frame, detik, track_id, cx).
  3. Otomatis cocokkan event 'crossed' dengan outputs/manual_marks.csv
     memakai Hungarian matching toleransi 0.5 s (logika sama dengan
     compare_manual.py), lalu cetak Manual/Sistem/Cocok/Terlewat/Berlebih/
     Recall/Presisi.

Catatan pemilihan video:
  outputs/prod_seg0_120.mp4 adalah video ANOTASI (box, garis, teks total
  sudah tergambar). Memakainya sebagai input model akan mengubah piksel.
  Karena itu sumber asli konveyor_sample.mp4 (frame 0..5348) dipakai lebih
  dulu; video segmen hanya fallback bila sumber asli tidak ada.

Pemakaian:
  python eval_finetuned.py
"""

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

MODEL_CANDIDATES = ["best_openvino_model", "best_int8_openvino_model"]
TRACKER_NAME = "bytetrack_buffer90.yaml"

VIDEO_ORIGINAL = BASE / "konveyor_sample.mp4"
VIDEO_SEGMENT = BASE / "outputs" / "prod_seg0_120.mp4"
OUTPUT_DIR = BASE / "outputs"
OUT_CSV = OUTPUT_DIR / "eval_finetuned_events.csv"
MANUAL_CSV = OUTPUT_DIR / "manual_marks.csv"

VARIAN = "finetuned_int8"

# --- parameter inferensi (sama dengan eval_segment.py varian a_default) ---
CONF = 0.5
IMGSZ = 640
PROC_WIDTH = 640
PROC_HEIGHT = 360
LINE_OFFSET_FROM_RIGHT = 60
PERSIST = True

# --- batas segmen ---
START_FRAME = 0
PROCESS_FRAMES = 5349          # frame 0..5348  (~0-120 s)
FPS_SOURCE = 44.56787788427653

# --- pencocokan manual ---
TOL_SEC = 0.5
FORBIDDEN_COST = 1e6


def find_model():
    for name in MODEL_CANDIDATES:
        path = BASE / name
        if path.is_dir():
            return path
    found = sorted(BASE.glob("best*_openvino_model"))
    if found:
        return found[0]
    return None


def pick_video():
    """Utamakan sumber asli bersih; segmen hasil anotasi hanya fallback."""
    if VIDEO_ORIGINAL.is_file():
        return VIDEO_ORIGINAL, "sumber asli (frame 0..5348), bersih"
    if VIDEO_SEGMENT.is_file():
        return VIDEO_SEGMENT, "outputs/prod_seg0_120.mp4 (ANOTASI, box/garis ikut tergambar)"
    return None, None


def pick_class_ids(model):
    """Tentukan index kelas 'bottle' sesuai metadata model (COCO=39, custom=0)."""
    names = model.names
    if isinstance(names, dict):
        pairs = sorted((int(k), str(v)) for k, v in names.items())
    else:
        pairs = [(i, str(v)) for i, v in enumerate(names)]

    bottle_ids = [idx for idx, name in pairs if "bottle" in name.lower()]
    if not bottle_ids and len(pairs) == 1:
        bottle_ids = [pairs[0][0]]
    if not bottle_ids:
        bottle_ids = [0]
        print("[!] Nama 'bottle' tidak ditemukan di metadata; memakai class 0.")
    return bottle_ids, {idx: name for idx, name in pairs}


def format_bar(done, total, suffix="", width=30):
    frac = (done / total) if total else 0.0
    filled = int(round(width * frac))
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {done}/{total} ({frac * 100:5.1f}%) {suffix}"


def show_progress(done, total, suffix, last_tty):
    line = format_bar(done, total, suffix)
    if sys.stdout.isatty():
        sys.stdout.write("\r" + line + "   ")
        sys.stdout.flush()
        return True
    if done % 500 == 0 or done == total:
        print(line)
    return False


def load_manual(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            try:
                detik = float(row["detik"])
            except (TypeError, ValueError):
                detik = frame / FPS_SOURCE
            rows.append({"frame": frame, "detik": detik})
    return rows


def load_system(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("jenis") != "crossed":
                continue
            try:
                detik = float(row["detik"])
            except (TypeError, ValueError):
                detik = int(row["frame"]) / FPS_SOURCE
            rows.append({"frame": int(row["frame"]), "detik": detik})
    return rows


def match_hungarian(manual, system, tol=TOL_SEC):
    """Satu-ke-satu, maksimalkan jumlah pasangan dalam toleransi.

    Identik dengan compare_manual.py: biaya |dt|, pasangan di luar toleransi
    diberi biaya 1e6 agar Hungarian memprioritaskan jumlah pasangan valid.
    """
    n, m = len(manual), len(system)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))

    mt = np.array([r["detik"] for r in manual], dtype=float)
    st = np.array([r["detik"] for r in system], dtype=float)
    cost = np.abs(mt[:, None] - st[None, :])
    valid = cost <= tol
    cost = np.where(valid, cost, FORBIDDEN_COST)

    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if valid[r, c]]

    used_manual = {r for r, _ in pairs}
    used_system = {c for _, c in pairs}
    missed = [i for i in range(n) if i not in used_manual]
    extra = [j for j in range(m) if j not in used_system]
    return pairs, missed, extra


def print_accuracy():
    if not MANUAL_CSV.is_file():
        print(f"\n[MATCH] {MANUAL_CSV} belum ada -> pencocokan manual dilewati.")
        return

    manual = sorted(load_manual(MANUAL_CSV), key=lambda r: r["detik"])
    system = sorted(load_system(OUT_CSV), key=lambda r: r["detik"])
    pairs, missed_idx, extra_idx = match_hungarian(manual, system)

    n_manual = len(manual)
    n_system = len(system)
    matched = len(pairs)
    recall = matched / n_manual * 100.0 if n_manual else 0.0
    precision = matched / n_system * 100.0 if n_system else 0.0
    deltas = [abs(manual[r]["detik"] - system[c]["detik"]) for r, c in pairs]

    print("\n=== AKURASI vs MANUAL (Hungarian, 1-ke-1) ===")
    print(f"Toleransi : {TOL_SEC:.2f} s")
    print(f"Manual    : {n_manual} tanda")
    print(f"Sistem    : {n_system} botol")
    print(f"Cocok     : {matched}")
    print(f"Terlewat  : {len(missed_idx)} (manual tanpa pasangan sistem)")
    print(f"Berlebih  : {len(extra_idx)} (sistem tanpa pasangan manual)")
    print(f"Recall    : {recall:.1f}%")
    print(f"Presisi   : {precision:.1f}%")
    if deltas:
        print(f"Selisih waktu saat cocok: rata-rata {np.mean(deltas):.3f} s, "
              f"maks {max(deltas):.3f} s")
    print("==============================================")


def main():
    model_dir = find_model()
    if model_dir is None:
        print("[!] Folder model fine-tuning tidak ditemukan.")
        print(f"[!] Dicari: {', '.join(MODEL_CANDIDATES)} atau best*_openvino_model di {BASE}")
        return 1

    video_path, video_note = pick_video()
    if video_path is None:
        print("[!] Video tidak ditemukan (konveyor_sample.mp4 / outputs/prod_seg0_120.mp4).")
        return 1

    tracker_path = BASE / TRACKER_NAME
    if not tracker_path.is_file():
        print(f"[!] Tracker tidak ditemukan: {tracker_path}")
        return 1

    print(f"[MODEL] {model_dir}")
    print(f"[VIDEO] {video_path}")
    print(f"[VIDEO] {video_note}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[!] Gagal membuka video: {video_path}")
        return 1

    fps_video = cap.get(cv2.CAP_PROP_FPS)
    total_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not fps_video or fps_video <= 0:
        fps_video = FPS_SOURCE
    fps_time = FPS_SOURCE if abs(fps_video - FPS_SOURCE) <= 0.01 else fps_video

    proc_w = PROC_WIDTH if PROC_WIDTH and w > PROC_WIDTH else w
    proc_h = int(h * proc_w / w)
    line_x = proc_w - LINE_OFFSET_FROM_RIGHT

    total = PROCESS_FRAMES
    if total_video > 0:
        total = min(total, total_video)

    print(f"[VIDEO] {w}x{h} @ {fps_video:.4f} FPS | {total_video} frame | "
          f"proses {total} frame (0..{total - 1})")
    print(f"[SETUP] preprocess {proc_w}x{proc_h} INTER_LINEAR | garis x={line_x} | "
          f"conf={CONF} | imgsz={IMGSZ} | tracker={tracker_path.name}")

    print(f"[MODEL] Memuat {model_dir.name} ...")
    model = YOLO(str(model_dir), task="detect")
    bottle_ids, name_map = pick_class_ids(model)
    bottle_set = set(bottle_ids)
    print(f"[MODEL] names={name_map} -> classes={bottle_ids}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prev_centroid_x = {}
    counted_ids = set()
    ignored_after_line = set()
    all_track_ids = set()
    total_count = 0

    start_time = time.perf_counter()
    tty = sys.stdout.isatty()

    csv_file = open(OUT_CSV, "w", encoding="utf-8", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["jenis", "varian", "frame", "detik", "track_id", "cx"])

    frame_idx = 0
    try:
        while frame_idx < total:
            ret, frame = cap.read()
            if not ret:
                break

            # Preprocess identik counting_int8.py
            pf = cv2.resize(
                frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR
            )

            results = model.track(
                pf,
                tracker=str(tracker_path),
                persist=PERSIST,
                conf=CONF,
                classes=bottle_ids,
                imgsz=IMGSZ,
                verbose=False,
            )

            boxes = results[0].boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxy = boxes.xyxy.cpu().tolist()
                cls = boxes.cls.int().cpu().tolist()

                for track_id, box, c in zip(ids, xyxy, cls):
                    if int(c) not in bottle_set:
                        continue

                    all_track_ids.add(track_id)
                    x1, y1, x2, y2 = box
                    cx = (x1 + x2) / 2.0
                    detik = frame_idx / fps_time

                    # Anti-double-count: ID lahir di kanan garis
                    if (
                        track_id not in prev_centroid_x
                        and track_id not in ignored_after_line
                        and cx >= line_x
                    ):
                        ignored_after_line.add(track_id)
                        prev_centroid_x[track_id] = cx
                        writer.writerow(
                            ["born_right_ignored", VARIAN, frame_idx,
                             f"{detik:.3f}", track_id, f"{cx:.2f}"]
                        )
                        continue

                    # Crossing kiri -> kanan
                    if track_id in prev_centroid_x:
                        prev_x = prev_centroid_x[track_id]
                        if prev_x < line_x <= cx and track_id not in counted_ids:
                            counted_ids.add(track_id)
                            total_count += 1
                            writer.writerow(
                                ["crossed", VARIAN, frame_idx,
                                 f"{detik:.3f}", track_id, f"{cx:.2f}"]
                            )
                            csv_file.flush()

                    prev_centroid_x[track_id] = cx

            frame_idx += 1
            if tty or frame_idx % 25 == 0 or frame_idx == total:
                elapsed = time.perf_counter() - start_time
                fps_now = frame_idx / elapsed if elapsed > 0 else 0.0
                tty = show_progress(
                    frame_idx, total,
                    f"| crossed {len(counted_ids)} | ignored {len(ignored_after_line)}"
                    f" | {fps_now:4.1f} FPS",
                    tty,
                )
    finally:
        cap.release()
        csv_file.close()

    elapsed = time.perf_counter() - start_time
    fps_avg = frame_idx / elapsed if elapsed > 0 else 0.0
    minutes = int(elapsed // 60)
    seconds = elapsed % 60

    if tty:
        print()

    print("\n=== HASIL MODEL FINE-TUNED (segmen 0-120 s) ===")
    print(f"Frame diproses   : {frame_idx}")
    print(f"Total tracks     : {len(all_track_ids)}")
    print(f"Total crossed    : {len(counted_ids)}")
    print(f"Total ignored    : {len(ignored_after_line)}")
    print(f"Durasi           : {minutes} menit {seconds:.1f} detik")
    print(f"FPS rata-rata    : {fps_avg:.2f}")
    print(f"CSV              : {OUT_CSV}")
    print("===============================================")

    print_accuracy()
    return 0


if __name__ == "__main__":
    sys.exit(main())