"""Evaluasi per-segmen: 4 varian, catat event ke CSV + snapshot frame.

Konfigurasi mengikuti counting_int8.py (final):
  - model INT8 OpenVINO, custom tracker bytetrack_buffer90.yaml (track_buffer=90)
  - garis virtual x = proc_w - 60  (x=580 pada frame 640px)
  - anti-double-count: track yang lahir di kanan garis diabaikan
  - TANPA dedup spasial

Hanya segmen START_SEC..END_SEC yang diproses.

Varian:
  (a) default      : conf=0.5, imgsz=640, model INT8
  (b) conf=0.15    : conf=0.15, imgsz=640, model INT8
  (c) imgsz=960    : conf=0.5, imgsz=960, model INT8
  (d) model FP     : conf=0.5, imgsz=640, model FP (OpenVINO FP16)

Output:
  outputs/eval_events.csv   : jenis,varian,frame,detik,track_id,cx
  outputs/eval_snaps/       : snapshot untuk born_right_ignored & lost_before_line
"""

import csv
import os
import sys
import time

import cv2
from ultralytics import YOLO

# ===================== KONFIGURASI (sama seperti counting_int8.py) =====================
VIDEO_PATH = "konveyor_sample.mp4"
MODEL_INT8 = "yolov8n_int8_openvino_model/"
MODEL_FP = "yolov8n_openvino_model/"  # OpenVINO FP16 (tanpa kuantisasi INT8)

OUTPUT_DIR = "outputs"
RUN_TS = time.strftime("%Y%m%d_%H%M%S")
# Nama unik per run agar dua proses paralel tidak saling menimpa.
CSV_PATH = os.path.join(OUTPUT_DIR, f"eval_events_{RUN_TS}.csv")
SNAP_DIR = os.path.join(OUTPUT_DIR, "eval_snaps")

PROC_WIDTH = 640
LINE_OFFSET_FROM_RIGHT = 60

TRACKER_NAME = "bytetrack_buffer90.yaml"
TRACK_BUFFER = 90
PERSIST = True

# Lost = track benar-benar mati (absen > track_buffer, minimal 30 frame).
LOST_AFTER_FRAMES = max(TRACK_BUFFER, 30)

# ===================== SEGMEN =====================
# Ubah dua nilai ini sesuai segmen yang dihitung manual.
START_SEC = 0.0
END_SEC = 120.0

# ===================== VARIAN =====================
# (label, conf, imgsz, path_model)
VARIANTS = [
    ("a_default", 0.50, 640, MODEL_INT8),
    ("b_conf015", 0.15, 640, MODEL_INT8),
    ("c_imgsz960", 0.50, 960, MODEL_INT8),
    ("d_model_fp", 0.50, 640, MODEL_FP),
]


def get_bottle_id(model):
    names = model.names
    if isinstance(names, dict):
        name_to_id = {v: k for k, v in names.items()}
    else:
        name_to_id = {name: i for i, name in enumerate(names)}
    bottle_id = name_to_id.get("bottle")
    if bottle_id is None:
        print("[!] Kelas 'bottle' tidak ditemukan:", names)
        sys.exit(1)
    return bottle_id


def make_tracker_yaml(work_dir):
    """Buat bytetrack_buffer90.yaml dari bytetrack.yaml bawaan (track_buffer=90)."""
    import yaml
    from ultralytics.utils.checks import check_yaml

    path = os.path.join(work_dir, TRACKER_NAME)
    if os.path.exists(path):
        return path
    with open(check_yaml("bytetrack.yaml"), encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["track_buffer"] = TRACK_BUFFER
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg, f)
    print(f"[EVAL] Tracker custom dibuat: {path} (track_buffer={TRACK_BUFFER})")
    return path


def snapshot(annotated, saved, variant, event, track_id):
    """Simpan satu snapshot per (event, track_id) per varian."""
    key = (event, track_id)
    if key in saved:
        return
    saved.add(key)
    path = os.path.join(SNAP_DIR, f"{variant}__{event}__id{track_id}.jpg")
    cv2.imwrite(path, annotated)

def run_variant(label, conf, imgsz, model_path, bottle_id, tracker_path,
                start_frame, end_frame, fps_video, proc_w, proc_h, line_x):
    """Jalankan satu varian pada segmen. Return (ringkasan, list event)."""
    model = YOLO(model_path, task="detect")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[!] Gagal buka video untuk varian {label}")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    events = []
    saved_snaps = set()

    prev_centroid_x = {}
    counted_ids = set()
    ignored_after_line = set()
    all_track_ids = set()
    lost_reported = set()
    missed = {}
    last_centroid = {}

    frame_idx = start_frame
    t0 = time.perf_counter()

    def emit(jenis, tid, cx):
        sec = (frame_idx - start_frame) / fps_video
        events.append({
            "jenis": jenis,
            "varian": label,
            "frame": frame_idx,
            "detik": f"{sec:.3f}",
            "track_id": tid,
            "cx": f"{cx:.2f}",
        })

    while frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        pf = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
        results = model.track(
            pf,
            tracker=tracker_path,
            persist=PERSIST,
            conf=conf,
            classes=[bottle_id],
            imgsz=imgsz,
            verbose=False,
        )

        boxes = results[0].boxes
        detections = []
        if boxes is not None and boxes.id is not None:
            detections = list(zip(
                boxes.id.int().cpu().tolist(),
                boxes.xyxy.cpu().tolist(),
                boxes.cls.int().cpu().tolist(),
            ))

        annotated = pf.copy()
        cv2.line(annotated, (line_x, 0), (line_x, proc_h), (0, 255, 255), 3)

        # Gambar dulu semua box (hijau = counted, biru = belum)
        for track_id, box, c in detections:
            if c != bottle_id:
                continue
            x1, y1, x2, y2 = box
            color = (0, 255, 0) if track_id in counted_ids else (255, 0, 0)
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(annotated, f"ID {track_id}", (int(x1), int(y1) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        current_ids = set()
        for track_id, box, c in detections:
            if c != bottle_id:
                continue
            current_ids.add(track_id)
            all_track_ids.add(track_id)

            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            missed[track_id] = 0

            # --- Anti-double-count: lahir di kanan garis ---
            if (track_id not in prev_centroid_x
                    and track_id not in ignored_after_line
                    and cx >= line_x):
                ignored_after_line.add(track_id)
                prev_centroid_x[track_id] = cx
                last_centroid[track_id] = (cx, cy)
                emit("born_right_ignored", track_id, cx)
                snapshot(annotated, saved_snaps, label, "born_right_ignored", track_id)
                continue

            # --- Crossing kiri -> kanan (tanpa dedup spasial) ---
            if track_id in prev_centroid_x:
                prev_x = prev_centroid_x[track_id]
                if prev_x < line_x <= cx and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    emit("crossed", track_id, cx)

            prev_centroid_x[track_id] = cx
            last_centroid[track_id] = (cx, cy)

        # --- Lost: absen > LOST_AFTER_FRAMES frame berturut-turut ---
        for tid in list(all_track_ids):
            if tid in current_ids or tid in lost_reported:
                continue
            missed[tid] = missed.get(tid, 0) + 1
            if missed[tid] > LOST_AFTER_FRAMES:
                lost_reported.add(tid)
                if tid not in counted_ids:
                    cx, _ = last_centroid.get(tid, (float("nan"), float("nan")))
                    emit("lost_before_line", tid, cx)
                    snapshot(annotated, saved_snaps, label, "lost_before_line", tid)

        frame_idx += 1

        if (frame_idx - start_frame) % 1000 == 0:
            print(f"   [{label}] frame {frame_idx}/{end_frame} | "
                  f"cross {len(counted_ids)} | ignored {len(ignored_after_line)}")

    cap.release()
    elapsed = time.perf_counter() - t0
    n_frames = frame_idx - start_frame

    result = {
        "varian": label,
        "frames": n_frames,
        "crossed": len(counted_ids),
        "born_right_ignored": len(ignored_after_line),
        "lost_before_line": sum(1 for e in events if e["jenis"] == "lost_before_line"),
        "tracks": len(all_track_ids),
        "sec": elapsed,
        "fps": n_frames / elapsed if elapsed > 0 else 0.0,
        "conf": conf,
        "imgsz": imgsz,
        "model": "INT8" if model_path == MODEL_INT8 else "FP16",
    }
    return result, events

def write_csv(events, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(
            f, fieldnames=["jenis", "varian", "frame", "detik", "track_id", "cx"])
        wcsv.writeheader()
        wcsv.writerows(events)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SNAP_DIR, exist_ok=True)

    probe = cv2.VideoCapture(VIDEO_PATH)
    if not probe.isOpened():
        print("[!] Gagal buka video:", VIDEO_PATH)
        sys.exit(1)
    fps_video = probe.get(cv2.CAP_PROP_FPS)
    w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    probe.release()

    proc_w = PROC_WIDTH if PROC_WIDTH and w > PROC_WIDTH else w
    proc_h = int(h * proc_w / w)
    line_x = proc_w - LINE_OFFSET_FROM_RIGHT

    start_frame = max(0, int(round(START_SEC * fps_video)))
    end_frame = min(total, int(round(END_SEC * fps_video)))
    if end_frame <= start_frame:
        print("[!] Segmen tidak valid: END_SEC harus > START_SEC")
        sys.exit(1)

    print(f"[EVAL] Video: {w}x{h} @ {fps_video:.1f} FPS | total {total} frame")
    print(f"[EVAL] Segmen: {START_SEC}s..{END_SEC}s = frame {start_frame}..{end_frame} "
          f"({end_frame - start_frame} frame)")
    print(f"[EVAL] Resize: {proc_w}x{proc_h} | garis x={line_x} | "
          f"lost threshold > {LOST_AFTER_FRAMES} frame | tanpa dedup spasial")

    tracker_path = make_tracker_yaml(os.getcwd())

    # bottle_id sama untuk INT8 maupun FP (keduanya COCO)
    bottle_id = get_bottle_id(YOLO(MODEL_INT8, task="detect"))

    results = []
    all_events = []
    for label, conf, imgsz, model_path in VARIANTS:
        print(f"\n[EVAL] === Varian {label} | conf={conf} imgsz={imgsz} "
              f"model={model_path.rstrip('/')} ===")
        res, evts = run_variant(
            label, conf, imgsz, model_path, bottle_id, tracker_path,
            start_frame, end_frame, fps_video, proc_w, proc_h, line_x,
        )
        results.append(res)
        all_events.extend(evts)
        print(f"   [{label}] crossed={res['crossed']} "
              f"born_right_ignored={res['born_right_ignored']} "
              f"lost_before_line={res['lost_before_line']} "
              f"({res['sec']:.1f}s, {res['fps']:.2f} FPS)")

        # Simpan progres per varian (agar hasil tidak hilang bila run terhenti).
        write_csv(all_events, CSV_PATH)
        print(f"   [{label}] CSV diperbarui: {CSV_PATH} "
              f"({len(all_events)} baris)", flush=True)

    header = (f"{'Varian':<14}{'conf':>6}{'imgsz':>7}{'model':>7}"
              f"{'Crossed':>9}{'Ignored':>9}{'LostBefore':>11}{'Tracks':>8}{'FPS':>7}")
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['varian']:<14}{r['conf']:>6}{r['imgsz']:>7}{r['model']:>7}"
              f"{r['crossed']:>9}{r['born_right_ignored']:>9}"
              f"{r['lost_before_line']:>11}{r['tracks']:>8}{r['fps']:>7.2f}")
    print("=" * len(header))
    print(f"[EVAL] CSV   : {CSV_PATH} ({len(all_events)} baris)")
    print(f"[EVAL] Snaps : {SNAP_DIR}")


if __name__ == "__main__":
    main()
