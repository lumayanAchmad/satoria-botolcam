"""extract_frames.py

Ekstrak frame dari konveyor_sample.mp4 untuk dataset fine-tuning, lalu
buat pra-label YOLO memakai model INT8 (conf=0.15, kelas bottle).

Frame yang diambil:
  1. Reguler  : detik > 120 s/d akhir video, interval ~0.6 detik.
  2. Kesalahan: frame yang terlewat pada evaluasi manual, +/- 2 frame konteks.

Semua frame di-resize ke 640x360 dengan INTER_LINEAR (identik dengan
pipeline counting_int8.py) sebelum disimpan dan di-inferensi.

Output:
  dataset/images/frame_XXXXX.jpg
  dataset/labels/frame_XXXXX.txt   (class 0 = bottle, ternormalisasi)
  dataset/frames_map.csv           (file, source_frame, detik, jenis)
  dataset.yaml

Pemakaian:
  python extract_frames.py            # aman: batal jika dataset sudah berisi
  python extract_frames.py --force    # hapus images/labels lalu build ulang
"""

import csv
import math
import os
import shutil
import sys
import time

import cv2
from ultralytics import YOLO

# ===================== KONFIGURASI =====================
VIDEO_PATH = "konveyor_sample.mp4"
MODEL_PATH = "yolov8n_int8_openvino_model/"

# FPS sumber (dipakai juga oleh eval_segment.py / prod_events_seg0_120.csv)
FPS = 44.56787788427653

PROC_WIDTH = 640
PROC_HEIGHT = 360

REGULAR_START_SEC = 120.0     # frame reguler hanya setelah detik ini
REGULAR_INTERVAL_SEC = 0.6    # jarak antar frame reguler

# Frame pusat yang terlewat (Langkah 1). Untuk tiap frame diambil -2..+2.
ERROR_FRAMES = [
    8, 284, 308, 2005, 2019, 2188, 2200, 2351,
    2554, 2633, 3781, 3885, 4088, 4104, 5348,
]
ERROR_CONTEXT = 2

CONF = 0.15
CLASSES = [39]        # COCO bottle
BOTTLE_OUT = 0        # class index di dataset.yaml
IMG_SIZE = 640        # sama dengan counting_int8.py

DATASET_DIR = "dataset"
IMG_DIR = os.path.join(DATASET_DIR, "images")
LBL_DIR = os.path.join(DATASET_DIR, "labels")
MAP_CSV = os.path.join(DATASET_DIR, "frames_map.csv")
DATA_YAML = os.path.join(DATASET_DIR, "dataset.yaml")

TRAIN_RATIO = 0.85
JPEG_QUALITY = 95


def build_targets(total_frames):
    """Kembalikan (dict frame->jenis, daftar frame urut, info)."""
    step = max(1, int(round(REGULAR_INTERVAL_SEC * FPS)))
    start = int(math.floor(REGULAR_START_SEC * FPS)) + 1

    regular = list(range(start, total_frames, step))

    kinds = {}
    centers = []
    contexts = 0
    for fr in ERROR_FRAMES:
        if 0 <= fr < total_frames:
            kinds[fr] = "error_center"
            centers.append(fr)
    for fr in centers:
        # Hanya -2 dan +2 (bukan -1/+1): total 3 frame per kejadian.
        for d in (-ERROR_CONTEXT, ERROR_CONTEXT):
            idx = fr + d
            if not (0 <= idx < total_frames):
                continue
            if kinds.get(idx) != "error_center":
                kinds[idx] = "error_context"
                contexts += 1

    for fr in regular:
        if fr not in kinds:
            kinds[fr] = "regular"

    order = sorted(kinds)
    info = {
        "step": step,
        "start": start,
        "regular": len(regular),
        "centers": centers,
        "contexts": contexts,
        "total_unique": len(order),
    }
    return kinds, order, info


def prepare_dirs(force):
    existing = []
    if os.path.isdir(IMG_DIR):
        for root, _dirs, files in os.walk(IMG_DIR):
            existing += [f for f in files if f.lower().endswith(".jpg")]
    if existing:
        if not force:
            print(f"[!] {IMG_DIR} sudah berisi {len(existing)} gambar.")
            print("[!] Jalankan dengan --force untuk menghapus images/ dan labels/ lalu build ulang.")
            return False
        print(f"[EXTRACT] --force: menghapus {IMG_DIR} dan {LBL_DIR}")
        shutil.rmtree(IMG_DIR, ignore_errors=True)
        shutil.rmtree(LBL_DIR, ignore_errors=True)

    for d in (
        IMG_DIR, LBL_DIR,
        os.path.join(IMG_DIR, "train"), os.path.join(IMG_DIR, "val"),
        os.path.join(LBL_DIR, "train"), os.path.join(LBL_DIR, "val"),
    ):
        os.makedirs(d, exist_ok=True)
    return True


def extract(targets, order, total_video_frames):
    """Satu pass decode sekuensial; simpan frame target + mapping CSV."""
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")

    saved = {}
    t0 = time.perf_counter()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kind = targets.get(idx)
        if kind is not None:
            small = cv2.resize(
                frame, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_LINEAR
            )
            name = f"frame_{len(saved) + 1:05d}.jpg"
            path = os.path.join(IMG_DIR, name)
            if not cv2.imwrite(
                path, small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            ):
                cap.release()
                raise RuntimeError(f"Gagal menulis {path}")
            saved[idx] = name
            if len(saved) % 50 == 0:
                print(f"[EXTRACT] {len(saved)} frame disimpan (decode frame {idx})")
        idx += 1
        if idx % 2000 == 0:
            print(f"[EXTRACT] decode {idx}/{total_video_frames} frame...")

    cap.release()
    elapsed = time.perf_counter() - t0

    missing = [fr for fr in order if fr not in saved]
    if missing:
        raise RuntimeError(
            "Frame target tidak ditemukan di video: " + ", ".join(map(str, missing))
        )

    with open(MAP_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "source_frame", "detik", "jenis"])
        for fr in order:
            w.writerow([saved[fr], fr, f"{fr / FPS:.3f}", targets[fr]])

    print(
        f"[EXTRACT] Selesai: {len(saved)} frame dalam {elapsed:.1f} s "
        f"({len(saved) / elapsed:.1f} frame/s decode+simpan)"
    )
    return [saved[fr] for fr in order]


def relabel(names):
    """Inferensi per gambar tersimpan, tulis label YOLO class 0."""
    print(f"[LABEL] Memuat model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH, task="detect")

    total_boxes = 0
    empty = 0
    per_frame = {}
    t0 = time.perf_counter()

    for i, name in enumerate(names, 1):
        img_path = os.path.join(IMG_DIR, name)
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Gagal membaca gambar: {img_path}")
        h, w = img.shape[:2]

        results = model.predict(
            img, conf=CONF, classes=CLASSES, imgsz=IMG_SIZE, verbose=False
        )
        boxes = results[0].boxes
        lines = []
        n_box = 0
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.int().cpu().tolist()
            for box, c in zip(xyxy, cls):
                if int(c) != CLASSES[0]:
                    continue
                x1 = min(max(float(box[0]), 0.0), w)
                y1 = min(max(float(box[1]), 0.0), h)
                x2 = min(max(float(box[2]), 0.0), w)
                y2 = min(max(float(box[3]), 0.0), h)
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 1.0 or bh <= 1.0:
                    continue
                xc = (x1 + x2) / 2.0 / w
                yc = (y1 + y2) / 2.0 / h
                lines.append(
                    f"{BOTTLE_OUT} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}"
                )
                n_box += 1

        label_path = os.path.join(
            LBL_DIR, os.path.splitext(name)[0] + ".txt"
        )
        with open(label_path, "w", encoding="utf-8", newline="") as f:
            if lines:
                f.write("\n".join(lines) + "\n")

        total_boxes += n_box
        per_frame[name] = n_box
        if n_box == 0:
            empty += 1
        if i % 50 == 0 or i == len(names):
            print(f"[LABEL] {i}/{len(names)} gambar | total box: {total_boxes}")

    elapsed = time.perf_counter() - t0
    print(
        f"[LABEL] Selesai: {total_boxes} box pada {len(names)} gambar "
        f"({empty} gambar tanpa botol) dalam {elapsed:.1f} s"
    )
    return per_frame


def split_and_write_yaml(names):
    """85% pertama (urut waktu) -> train, sisanya -> val. Tanpa shuffle."""
    n = len(names)
    n_train = int(n * TRAIN_RATIO + 0.5)
    split = {"train": names[:n_train], "val": names[n_train:]}

    for part, part_names in split.items():
        for name in part_names:
            stem = os.path.splitext(name)[0]
            src_img = os.path.join(IMG_DIR, name)
            src_lbl = os.path.join(LBL_DIR, stem + ".txt")
            dst_img = os.path.join(IMG_DIR, part, name)
            dst_lbl = os.path.join(LBL_DIR, part, stem + ".txt")
            shutil.move(src_img, dst_img)
            if os.path.exists(src_lbl):
                shutil.move(src_lbl, dst_lbl)
            else:
                open(dst_lbl, "w", encoding="utf-8").close()

    print(
        f"[SPLIT] train={len(split['train'])} | val={len(split['val'])} "
        f"(85/15, urut waktu, tanpa shuffle)"
    )
    return split


def write_dataset_yaml():
    root = os.path.abspath(DATASET_DIR).replace("\\", "/")
    content = (
        f"path: {root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: bottle\n"
    )
    with open(DATA_YAML, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    print(f"[YAML] Ditulis: {DATA_YAML}")
    return content


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"[!] Video tidak ditemukan: {VIDEO_PATH}")
        return 1
    if not os.path.isdir(MODEL_PATH.rstrip("/\\")):
        print(f"[!] Model tidak ditemukan: {MODEL_PATH}")
        return 1

    force = "--force" in sys.argv[1:]

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[!] Gagal membuka video: {VIDEO_PATH}")
        return 1
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    print(f"[PLAN] Video: {VIDEO_PATH} | {total_video_frames} frame | "
          f"FPS lapor={fps_video:.3f} | FPS pakai={FPS:.9f}")
    print(f"[PLAN] Resize: {PROC_WIDTH}x{PROC_HEIGHT} INTER_LINEAR | "
          f"conf={CONF} | classes={CLASSES} | imgsz={IMG_SIZE}")

    targets, order, info = build_targets(total_video_frames)
    print(
        f"[PLAN] Reguler: {info['regular']} frame, mulai frame {info['start']} "
        f"(t={info['start'] / FPS:.2f} s), step {info['step']} frame "
        f"({info['step'] / FPS:.3f} s)"
    )
    print(
        f"[PLAN] Error center: {len(info['centers'])} | konteks +/-{ERROR_CONTEXT}: "
        f"{info['contexts']} | total unik: {info['total_unique']}"
    )

    if not prepare_dirs(force):
        return 1

    names = extract(targets, order, total_video_frames)
    per_frame = relabel(names)
    split = split_and_write_yaml(names)
    yaml_text = write_dataset_yaml()

    centers = info["centers"]
    map_rows = {}
    with open(MAP_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            map_rows[int(row["source_frame"])] = row["file"]

    print("\n=== RINGKASAN DATASET ===")
    print(f"Total frame : {len(names)} (unik, urut waktu)")
    print(f"Train       : {len(split['train'])} | Val: {len(split['val'])}")
    print(f"Label       : {sum(1 for v in per_frame.values() if v > 0)} gambar berisi botol, "
          f"{sum(1 for v in per_frame.values() if v == 0)} kosong")
    print(f"Total box   : {sum(per_frame.values())}")
    print("Deteksi pada frame error center (sebelum augmentasi manual):")
    for fr in centers:
        name = map_rows.get(fr)
        print(f"  frame {fr:>5} -> {name} : {per_frame.get(name, '?')} box")
    print(f"Peta frame  : {MAP_CSV}")
    print(f"dataset.yaml:\n{yaml_text}")
    print("=========================")
    return 0


if __name__ == "__main__":
    sys.exit(main())