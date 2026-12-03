import os
import sys
import time

import cv2
from ultralytics import YOLO

# ===================== KONFIGURASI =====================
VIDEO_PATH = "konveyor_sample.mp4"
MODEL_PATH = "yolov8n_int8_openvino_model/"
CONF_THRESHOLD = 0.5
OUTPUT_DIR = "outputs"
LOG_PATH = os.path.join(OUTPUT_DIR, "tracking_debug_exp.log")

PROC_WIDTH = 640  # resize lebar sebelum inferensi (performa CPU)
IMGSZ = 640
MAX_FRAMES = 500

TRACKER_NAME = "bytetrack_buffer90.yaml"  # file turunan (track_buffer=90 di dalamnya)
TRACK_BUFFER = 90                         # frame track "mati" dipertahankan (default 30)
PERSIST = True

LINE_OFFSET_FROM_RIGHT = 60  # garis virtual = lebar_frame - 60 (x=580 di frame 640px)
NEAR_LINE_THRESHOLD = 15     # px: dianggap "dekat garis"
# Lost = track benar-benar mati. Patokannya = track_buffer yang aktif.
# Bila track_buffer lebih kecil dari 30, pakai 30 sebagai batas minimum.
LOST_AFTER_FRAMES = max(TRACK_BUFFER, 30)

# Mode eksperimen: A = tanpa spatial dedup, B = dedup spatial 12 px.
EXPERIMENTS = [
    ("A", None),  # tanpa dedup
    ("B", 12),    # dedup 12 px
]

PROGRESS_EVERY = 100

# ===================== LOGGER (console + file) =====================
_log_file = None


def log(msg):
    """Cetak ke console dan tulis ke file log."""
    print(msg)
    if _log_file is not None:
        _log_file.write(msg + "\n")
        _log_file.flush()


def get_bottle_id(model):
    names = model.names
    if isinstance(names, dict):
        name_to_id = {v: k for k, v in names.items()}
    else:
        name_to_id = {name: i for i, name in enumerate(names)}
    bottle_id = name_to_id.get("bottle")
    if bottle_id is None:
        print("[!] Kelas 'bottle' tidak ditemukan di model.names:", names)
        sys.exit(1)
    return bottle_id


def make_tracker_yaml(work_dir):
    """Salin bytetrack.yaml bawaan Ultralytics lalu override track_buffer.

    Ultralytics TIDAK menerima parameter tracker (track_buffer) lewat
    model.track(); nilainya hanya dibaca dari file tracker YAML. Jadi kita
    buat file turunan supaya logika tracker lain tetap identik.
    """
    import yaml
    from ultralytics.utils.checks import check_yaml

    with open(check_yaml("bytetrack.yaml"), encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["track_buffer"] = TRACK_BUFFER
    path = os.path.join(work_dir, TRACKER_NAME)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg, f)
    return path

def run_test(mode, dedup_dist, model, bottle_id, tracker_path, cap, line_x,
             proc_w, proc_h, total_frames_video):
    """Satu pass tracking + counting untuk satu mode eksperimen.

    dedup_dist=None berarti tanpa spatial dedup (hanya set counted_ids
    berdasarkan ID unik).
    """
    # Tracker baru per mode: state ByteTrack tidak boleh dibawa antar test.
    model.predictor = None

    dedup_label = "none" if dedup_dist is None else f"{dedup_dist}px"
    log("")
    log("#" * 60)
    log(f"### MODE {mode} | spatial dedup = {dedup_label}")
    log("#" * 60)

    # ===================== STATE =====================
    prev_centroid_x = {}      # track_id -> cx frame sebelumnya (logika counting)
    counted_ids = set()       # ID yang hitungannya diterima
    total_count = 0
    counted_cx = {}           # track_id -> cx saat crossing (dedup)

    seen_ids = set()          # semua track id yang pernah muncul
    lost_reported = set()     # track id yang sudah dilaporkan mati
    missed_counts = {}        # track_id -> frame berturut-turut tidak terdeteksi
    last_centroid = {}        # track_id -> (cx, cy) terakhir
    near_line_reported = set()

    skipped_after_line = 0    # ID baru yang lahir di kanan garis
    duplicate_skips = 0       # crossing yang ditolak dedup
    dedup_rejected = []       # (track_id, cx, frame) untuk audit salah-dedup

    lost_before_count = 0
    total_lost = 0
    active_prev = set()

    frame_idx = 0
    start_time = time.perf_counter()

    try:
        while True:
            if MAX_FRAMES and frame_idx >= MAX_FRAMES:
                break
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            pf = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)

            results = model.track(
                pf,
                tracker=tracker_path,
                persist=PERSIST,
                conf=CONF_THRESHOLD,
                classes=[bottle_id],
                imgsz=IMGSZ,
                verbose=False,
            )

            boxes = results[0].boxes
            current_ids = set()

            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxy = boxes.xyxy.cpu().tolist()
                cls = boxes.cls.int().cpu().tolist()

                for track_id, box, c in zip(ids, xyxy, cls):
                    if c != bottle_id:
                        continue

                    current_ids.add(track_id)

                    x1, y1, x2, y2 = box
                    centroid_x = (x1 + x2) / 2.0
                    centroid_y = (y1 + y2) / 2.0

                    if track_id not in seen_ids:
                        seen_ids.add(track_id)
                        log(
                            f"[TRACK] New track ID: {track_id} at frame {frame_idx}, "
                            f"position ({centroid_x:.1f}, {centroid_y:.1f})"
                        )

                    missed_counts[track_id] = 0  # terlihat lagi

                    # --- Anti-double-count: ID baru yang lahir di kanan garis ---
                    if track_id not in prev_centroid_x and centroid_x >= line_x:
                        skipped_after_line += 1
                        log(
                            f"[DEBUG] Track ID {track_id} born after line "
                            f"(frame {frame_idx}, cx={centroid_x:.1f}, "
                            f"line_x={line_x}) -> not counted"
                        )

                    # --- Counting: kiri -> kanan ---
                    if track_id in prev_centroid_x:
                        prev_x = prev_centroid_x[track_id]
                        if prev_x < line_x and centroid_x >= line_x:
                            duplicate_of = None
                            if dedup_dist is not None:
                                for cid in counted_cx:
                                    if abs(counted_cx[cid] - centroid_x) <= dedup_dist:
                                        duplicate_of = cid
                                        break
                            if duplicate_of is not None:
                                duplicate_skips += 1
                                dedup_rejected.append((track_id, centroid_x, frame_idx))
                                log(
                                    f"[DEBUG] Track ID {track_id} crossed line at frame {frame_idx} "
                                    f"but dedup of ID {duplicate_of} "
                                    f"(cx={centroid_x:.1f}, tol={dedup_dist}px), not counted"
                                )
                            elif track_id not in counted_ids:
                                counted_ids.add(track_id)
                                counted_cx[track_id] = centroid_x
                                total_count += 1
                                log(
                                    f"[COUNT] Track ID {track_id} crossed line at frame {frame_idx}, "
                                    f"total count: {total_count}"
                                )

                    # --- Debug: dekat garis tapi belum terhitung ---
                    if (
                        track_id not in counted_ids
                        and track_id not in near_line_reported
                        and abs(centroid_x - line_x) <= NEAR_LINE_THRESHOLD
                    ):
                        near_line_reported.add(track_id)
                        log(
                            f"[DEBUG] Track ID {track_id} near line but not counted, "
                            f"cx={centroid_x:.1f}, line_x={line_x}"
                        )

                    prev_centroid_x[track_id] = centroid_x
                    last_centroid[track_id] = (centroid_x, centroid_y)

            # --- Lost: hanya jika absen > LOST_AFTER_FRAMES frame berturut-turut ---
            for tid in seen_ids:
                if tid in current_ids or tid in lost_reported:
                    continue
                missed_counts[tid] = missed_counts.get(tid, 0) + 1
                if missed_counts[tid] > LOST_AFTER_FRAMES:
                    lost_reported.add(tid)
                    total_lost += 1
                    counted = tid in counted_ids
                    if not counted:
                        lost_before_count += 1
                    cx, cy = last_centroid.get(tid, (float("nan"), float("nan")))
                    log(
                        f"[TRACK] Lost track ID: {tid} at frame {frame_idx}, "
                        f"last position ({cx:.1f}, {cy:.1f}), counted: {counted}, "
                        f"missed {missed_counts[tid]} frame"
                    )

            active_prev = current_ids

            if frame_idx % PROGRESS_EVERY == 0:
                target = MAX_FRAMES if MAX_FRAMES else total_frames_video
                log(
                    f"   [progress] mode {mode} frame {frame_idx}/{target} | "
                    f"total cross {total_count} | track unik {len(seen_ids)} | "
                    f"mati {total_lost}"
                )
    finally:
        cap.release()

    elapsed = time.perf_counter() - start_time

    # Track yang masih aktif / masih di buffer tracker saat video berhenti
    # tidak dianggap lost (belum tentu mati).
    alive_at_end = len(active_prev)
    # Belum dinilai: masih hidup di akhir, atau absen <= LOST_AFTER_FRAMES.
    unjudged = len(seen_ids) - len(lost_reported | counted_ids)

    result = {
        "mode": mode,
        "frames": frame_idx,
        "elapsed": elapsed,
        "fps": frame_idx / elapsed if elapsed > 0 else 0.0,
        "created": len(seen_ids),
        "crossed": len(counted_ids),
        "lost": total_lost,
        "lost_before": lost_before_count,
        "lost_after": total_lost - lost_before_count,
        "unjudged": unjudged,
        "alive_at_end": alive_at_end,
        "skipped_after_line": skipped_after_line,
        "dedup_rejected": dedup_rejected,
        "dedup_rejected_count": duplicate_skips,
        "lost_rate": (lost_before_count / len(seen_ids) * 100.0) if seen_ids else 0.0,
    }

    log("")
    log(f"--- RINGKASAN MODE {mode} (dedup={dedup_label}) ---")
    log(f"Frame diproses                : {frame_idx}")
    log(f"Durasi / FPS                  : {elapsed:.1f} s / {result['fps']:.2f} FPS")
    log(f"Total track ID dibuat         : {result['created']}")
    log(f"TOTAL UNIQUE ID CROSS GARIS   : {result['crossed']}")
    log(f"Track mati (absen > {LOST_AFTER_FRAMES} frame) : {result['lost']}")
    log(f"  - mati sebelum garis        : {result['lost_before']}")
    log(f"  - mati setelah terhitung    : {result['lost_after']}")
    log(f"Belum dinilai (masih hidup / absen <= {LOST_AFTER_FRAMES} frame) : {result['unjudged']}")
    log(f"ID lahir di kanan garis (diabaikan) : {result['skipped_after_line']}")
    log(f"Crossing ditolak dedup        : {result['dedup_rejected_count']}")
    for tid, cx, fr in dedup_rejected:
        log(f"   [AUDIT] ditolak: ID {tid} cx={cx:.1f} frame {fr}")
    log(f"Lost rate (mati sebelum garis / track dibuat) : {result['lost_rate']:.1f}%")
    return result

def main():
    global _log_file

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    _log_file = open(LOG_PATH, "w", encoding="utf-8")

    try:
        log("[DEBUG] Memuat model INT8: " + MODEL_PATH)
        model = YOLO(MODEL_PATH, task="detect")
        bottle_id = get_bottle_id(model)
        log(f"[DEBUG] Filter kelas: hanya 'bottle' (id={bottle_id})")

        # Info video diambil sekali, lalu dibuka ulang per mode.
        probe = cv2.VideoCapture(VIDEO_PATH)
        if not probe.isOpened():
            log("[!] Gagal buka video: " + VIDEO_PATH)
            return
        fps_video = probe.get(cv2.CAP_PROP_FPS)
        w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames_video = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        probe.release()
        log(f"[DEBUG] Video: {w}x{h} @ {fps_video:.1f} FPS | total ~{total_frames_video} frame")

        proc_w = PROC_WIDTH if PROC_WIDTH and w > PROC_WIDTH else w
        proc_h = int(h * proc_w / w)
        line_x = proc_w - LINE_OFFSET_FROM_RIGHT
        log(f"[DEBUG] Resize proses: {proc_w}x{proc_h} | garis virtual di x={line_x} "
            f"({LINE_OFFSET_FROM_RIGHT} px dari tepi kanan)")

        tracker_path = make_tracker_yaml(os.getcwd())
        log(f"[DEBUG] Tracker: {tracker_path} (track_buffer={TRACK_BUFFER}, "
            f"lost threshold > {LOST_AFTER_FRAMES} frame)")
        log(f"[DEBUG] MAX_FRAMES={MAX_FRAMES}")

        results = {}
        for mode, dedup_dist in EXPERIMENTS:
            cap = cv2.VideoCapture(VIDEO_PATH)
            if not cap.isOpened():
                log("[!] Gagal buka video untuk mode " + mode)
                return
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            results[mode] = run_test(
                mode, dedup_dist, model, bottle_id, tracker_path, cap,
                line_x, proc_w, proc_h, total_frames_video,
            )

        a, b = results["A"], results["B"]
        log("")
        log("=== HASIL EKSPERIMEN (500 Frame) ===")
        log(f"Mode A (Tanpa Dedup): Total Cross = {a['crossed']}, Lost Rate = {a['lost_rate']:.1f}%")
        log(f"Mode B (Dedup 12px) : Total Cross = {b['crossed']}, Lost Rate = {b['lost_rate']:.1f}%")
        log("====================================")
        log("")
        log("Detail pendukung:")
        log(f"{'Metrik':<38}{'Mode A':>10}{'Mode B':>10}")
        rows = [
            ("Track ID dibuat", "created"),
            ("Cross garis (counted)", "crossed"),
            ("Track mati (absen > %d frame)" % LOST_AFTER_FRAMES, "lost"),
            ("  mati sebelum garis", "lost_before"),
            ("  mati setelah terhitung", "lost_after"),
            ("Belum dinilai (hidup/absen singkat)", "unjudged"),
            ("Lahir di kanan garis (diabaikan)", "skipped_after_line"),
            ("Crossing ditolak dedup", "dedup_rejected_count"),
        ]
        for label, key in rows:
            log(f"{label:<38}{a[key]:>10}{b[key]:>10}")
        log(f"{'Lost rate %':<38}{a['lost_rate']:>10.1f}{b['lost_rate']:>10.1f}")
        log("")
        log(f"Mode A duration/FPS: {a['elapsed']:.1f}s / {a['fps']:.2f} FPS")
        log(f"Mode B duration/FPS: {b['elapsed']:.1f}s / {b['fps']:.2f} FPS")
        log(f"Log detail: {LOG_PATH}")

    finally:
        if _log_file is not None:
            _log_file.close()
            _log_file = None


if __name__ == "__main__":
    main()
