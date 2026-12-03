"""eval_frame_skip.py

Uji dampak frame skipping terhadap akurasi (Recall/Presisi) dan kecepatan
(FPS) memakai model fine-tuning INT8 (best_int8_openvino_model).

Skenario: skip = 1 (semua frame), 2 (tiap 2 frame), 3 (tiap 3 frame).

Metode skipping: baca sekuensial + cap.grab() untuk frame yang dibuang
(tidak ada seek CAP_PROP_POS_FRAMES). Cara ini stabil untuk H.264 dan
nomor frame asli tetap eksak, sekaligus lebih cepat karena frame yang
dibuang tidak dikonversi ke BGR (tidak perlu retrieve).

Event 'crossed' SELALU dicatat dengan nomor frame asli video dan
detik = frame_asli / 44.56787788427653, bukan indeks iterasi, agar tetap
valid untuk dicocokkan dengan outputs/manual_marks.csv.

Output:
  outputs/eval_skip1_events.csv
  outputs/eval_skip2_events.csv
  outputs/eval_skip3_events.csv
  + ringkasan akurasi per skenario (Hungarian, toleransi 0.5 s, 1-ke-1)
  + tabel perbandingan Skip / FPS / Recall / Presisi.

Pemakaian:
  python eval_frame_skip.py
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

MODEL_CANDIDATES = ["best_int8_openvino_model", "best_openvino_model"]
VIDEO_PATH = BASE / "konveyor_sample.mp4"
TRACKER_PATH = BASE / "bytetrack_buffer90.yaml"
OUTPUT_DIR = BASE / "outputs"
MANUAL_CSV = OUTPUT_DIR / "manual_marks.csv"

SKIPS = [1, 2, 3]

# --- parameter identik dengan produksi / eval_segment.py ---
CONF = 0.5
IMGSZ = 640
PROC_WIDTH = 640
PROC_HEIGHT = 360
LINE_OFFSET_FROM_RIGHT = 60
PERSIST = True
CLASSES = [0]                  # model fine-tuning 1 class: bottle

PROCESS_FRAMES = 5349          # frame 0..5348 (~0-120 s)
FPS_SOURCE = 44.56787788427653

TOL_SEC = 0.5
FORBIDDEN_COST = 1e6           # sama dengan compare_manual.py


def find_model():
    for name in MODEL_CANDIDATES:
        path = BASE / name
        if path.is_dir():
            return path
    found = sorted(BASE.glob("best*_openvino_model"))
    return found[0] if found else None


def format_bar(done, total, suffix="", width=30):
    frac = (done / total) if total else 0.0
    filled = int(round(width * frac))
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {done}/{total} ({frac * 100:5.1f}%) {suffix}"


def show_progress(done, total, suffix, tty):
    line = format_bar(done, total, suffix)
    if tty:
        sys.stdout.write("\r" + line + "   ")
        sys.stdout.flush()
        return
    if done % 500 == 0 or done == total:
        print(line)


# ===================== pencocokan (identik compare_manual.py) =====================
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


# ===================== satu skenario =====================
def run_scenario(skip, model, manual, video_path, output_dir, proc_w, proc_h, line_x):
    label = f"skip={skip}"
    total_proc_target = (PROCESS_FRAMES + skip - 1) // skip
    print(f"\n=== SKENARIO {label} "
          f"({'setiap frame' if skip == 1 else 'setiap ' + str(skip) + ' frame'}) ===")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[!] Gagal membuka video: {video_path}")
        return None

    csv_path = output_dir / f"eval_skip{skip}_events.csv"
    # Tulis ke file sementara lalu replace di akhir, agar file final tidak
    # pernah setengah jadi (mis. proses lain/duplikat mati di tengah run).
    tmp_path = csv_path.with_name(csv_path.name + ".tmp")
    csv_file = open(tmp_path, "w", encoding="utf-8", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["jenis", "varian", "frame", "detik", "track_id", "cx"])

    # State tracking/counting baru + reset tracker ByteTrack
    model.predictor = None
    prev_centroid_x = {}
    counted_ids = set()
    ignored_after_line = set()
    all_track_ids = set()

    tty = sys.stdout.isatty()
    t0 = time.perf_counter()
    frame_idx = 0
    processed = 0

    try:
        while frame_idx < PROCESS_FRAMES:
            ok = cap.grab()
            if not ok:
                break

            if frame_idx % skip == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break

                pf = cv2.resize(
                    frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR
                )
                results = model.track(
                    pf,
                    tracker=str(TRACKER_PATH),
                    persist=PERSIST,
                    conf=CONF,
                    classes=CLASSES,
                    imgsz=IMGSZ,
                    verbose=False,
                )

                boxes = results[0].boxes
                if boxes is not None and boxes.id is not None:
                    ids = boxes.id.int().cpu().tolist()
                    xyxy = boxes.xyxy.cpu().tolist()
                    cls = boxes.cls.int().cpu().tolist()

                    for track_id, box, c in zip(ids, xyxy, cls):
                        if int(c) != CLASSES[0]:
                            continue

                        all_track_ids.add(track_id)
                        x1, y1, x2, y2 = box
                        cx = (x1 + x2) / 2.0
                        detik = frame_idx / FPS_SOURCE  # frame ASLI

                        if (
                            track_id not in prev_centroid_x
                            and track_id not in ignored_after_line
                            and cx >= line_x
                        ):
                            ignored_after_line.add(track_id)
                            prev_centroid_x[track_id] = cx
                            writer.writerow(
                                ["born_right_ignored", f"skip{skip}", frame_idx,
                                 f"{detik:.3f}", track_id, f"{cx:.2f}"]
                            )
                            continue

                        if track_id in prev_centroid_x:
                            prev_x = prev_centroid_x[track_id]
                            if prev_x < line_x <= cx and track_id not in counted_ids:
                                counted_ids.add(track_id)
                                writer.writerow(
                                    ["crossed", f"skip{skip}", frame_idx,
                                     f"{detik:.3f}", track_id, f"{cx:.2f}"]
                                )
                                csv_file.flush()

                        prev_centroid_x[track_id] = cx

                processed += 1
                if tty or processed % 25 == 0 or processed >= total_proc_target:
                    elapsed = time.perf_counter() - t0
                    fps_now = processed / elapsed if elapsed > 0 else 0.0
                    show_progress(
                        processed, total_proc_target,
                        f"| crossed {len(counted_ids)} | ignored {len(ignored_after_line)}"
                        f" | {fps_now:4.1f} FPS",
                        tty,
                    )

            frame_idx += 1
    finally:
        cap.release()
        csv_file.close()

    tmp_path.replace(csv_path)

    elapsed = time.perf_counter() - t0
    fps_avg = processed / elapsed if elapsed > 0 else 0.0
    if tty:
        print()

    print(f"Total Tracks  : {len(all_track_ids)}")
    print(f"Total Crossed : {len(counted_ids)}")
    print(f"Total Ignored : {len(ignored_after_line)}")
    print(f"Frame diproses: {processed} (dari {frame_idx} frame dibaca)")
    print(f"Durasi        : {elapsed:.1f} s | FPS proses: {fps_avg:.2f}")
    print(f"Throughput    : {(frame_idx / elapsed) if elapsed > 0 else 0.0:.2f} frame video/s")
    print(f"CSV           : {csv_path}")

    result = {
        "skip": skip,
        "fps": fps_avg,
        "tracks": len(all_track_ids),
        "crossed": len(counted_ids),
        "ignored": len(ignored_after_line),
        "processed": processed,
        "elapsed": elapsed,
        "fps_video": (frame_idx / elapsed) if elapsed > 0 else 0.0,
        "recall": None,
        "precision": None,
        "matched": None,
        "missed": None,
        "extra": None,
    }

    if manual is None:
        print("[MATCH] manual_marks.csv tidak ada -> akurasi dilewati.")
        return result

    system = sorted(load_system(csv_path), key=lambda r: r["detik"])
    pairs, missed_idx, extra_idx = match_hungarian(manual, system)
    n_manual = len(manual)
    n_system = len(system)
    matched = len(pairs)
    recall = matched / n_manual * 100.0 if n_manual else 0.0
    precision = matched / n_system * 100.0 if n_system else 0.0

    print(f"\nAkurasi {label} (Hungarian 1-ke-1, tol {TOL_SEC:.2f} s):")
    print(f"  Manual   : {n_manual}")
    print(f"  Sistem   : {n_system}")
    print(f"  Cocok    : {matched}")
    print(f"  Terlewat : {len(missed_idx)} (manual tanpa pasangan)")
    print(f"  Berlebih : {len(extra_idx)} (sistem tanpa pasangan)")
    print(f"  Recall   : {recall:.1f}%")
    print(f"  Presisi  : {precision:.1f}%")
    if pairs:
        deltas = [abs(manual[r]["detik"] - system[c]["detik"]) for r, c in pairs]
        print(f"  Selisih waktu: rata-rata {np.mean(deltas):.3f} s, "
              f"maks {max(deltas):.3f} s")

    result.update({
        "recall": recall,
        "precision": precision,
        "matched": matched,
        "missed": len(missed_idx),
        "extra": len(extra_idx),
    })
    return result


def print_comparison_table(results):
    print("\n=== TABEL PERBANDINGAN RINGKAS (segmen 0-120 s) ===")
    header = (
        f"{'Skip':<6}{'Waktu(s)':>10}{'FPS':>8}{'FPSvid':>9}{'Crossed':>9}"
        f"{'Tracks':>8}{'Ignored':>9}{'Cocok':>8}{'Recall':>9}{'Presisi':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        recall = "-" if r["recall"] is None else f"{r['recall']:.1f}%"
        precision = "-" if r["precision"] is None else f"{r['precision']:.1f}%"
        matched = "-" if r["matched"] is None else str(r["matched"])
        print(
            f"{r['skip']:<6}{r['elapsed']:>10.1f}{r['fps']:>8.2f}{r['fps_video']:>9.2f}"
            f"{r['crossed']:>9}{r['tracks']:>8}{r['ignored']:>9}{matched:>8}"
            f"{recall:>9}{precision:>9}"
        )
    print("=" * len(header))


def main():
    model_dir = find_model()
    if model_dir is None:
        print(f"[!] Model tidak ditemukan di {BASE} "
              f"({', '.join(MODEL_CANDIDATES)} / best*_openvino_model).")
        return 1
    if not VIDEO_PATH.is_file():
        print(f"[!] Video tidak ditemukan: {VIDEO_PATH}")
        return 1
    if not TRACKER_PATH.is_file():
        print(f"[!] Tracker tidak ditemukan: {TRACKER_PATH}")
        return 1

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"[!] Gagal membuka video: {VIDEO_PATH}")
        return 1
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not fps_video or fps_video <= 0:
        fps_video = FPS_SOURCE

    proc_w = PROC_WIDTH if PROC_WIDTH and w > PROC_WIDTH else w
    proc_h = int(h * proc_w / w)
    line_x = proc_w - LINE_OFFSET_FROM_RIGHT

    print(f"[MODEL] {model_dir}")
    print(f"[VIDEO] {VIDEO_PATH} | {w}x{h} @ {fps_video:.4f} FPS | {total_video} frame")
    print(f"[SETUP] proses frame 0..{PROCESS_FRAMES - 1} | preprocess {proc_w}x{proc_h} "
          f"INTER_LINEAR | garis x={line_x}")
    print(f"[SETUP] conf={CONF} | imgsz={IMGSZ} | classes={CLASSES} | "
          f"tracker={TRACKER_PATH.name} | skenario skip={SKIPS}")

    print(f"[MODEL] Memuat {model_dir.name} ...")
    model = YOLO(str(model_dir), task="detect")
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    print(f"[MODEL] names={names}")

    manual = None
    if MANUAL_CSV.is_file():
        manual = sorted(load_manual(MANUAL_CSV), key=lambda r: r["detik"])
        print(f"[MATCH] manual: {MANUAL_CSV} ({len(manual)} tanda)")
    else:
        print(f"[MATCH] {MANUAL_CSV} tidak ditemukan; akurasi akan dilewati.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for skip in SKIPS:
        result = run_scenario(
            skip, model, manual, VIDEO_PATH, OUTPUT_DIR, proc_w, proc_h, line_x
        )
        if result is not None:
            results.append(result)

    if results:
        print_comparison_table(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())