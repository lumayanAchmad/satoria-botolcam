import os
import sys

import cv2
import numpy as np

# ===================== KONFIGURASI =====================
INT8_VIDEO = "outputs/smoke_int8.mp4"
FP_VIDEO = "outputs/smoke_fp.mp4"
OUTPUT_DIR = "outputs"
FRAME_INDICES = [30, 90, 150, 210, 270, 330, 390, 450, 510, 570]
GRID_COLS = 5
GRID_ROWS = 2
LABEL_HEIGHT = 40  # tinggi area label teks di atas tiap frame (px)
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE = 0.9
LABEL_THICKNESS = 2
LABEL_COLOR = (255, 255, 255)       # teks putih
LABEL_BG_INT8 = (0, 120, 255)       # oranye untuk INT8
LABEL_BG_FP = (0, 200, 100)         # hijau untuk FP
BORDER = 8                          # jarak antar gambar saat disandingkan (px)


def read_frame_at(cap, index, label):
    """Ambil frame pada indeks tertentu. Return None jika gagal."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ret, frame = cap.read()
    if not ret:
        print(f"[!] Gagal baca frame ke-{index} dari {label}")
        return None
    return frame


def add_label(frame, text, bg_color):
    """Tambahkan bar label teks di atas frame (memperlebar tinggi frame)."""
    h, w = frame.shape[:2]
    canvas = cv2.copyMakeBorder(
        frame, LABEL_HEIGHT, 0, 0, 0, cv2.BORDER_CONSTANT, value=bg_color
    )
    (tw, th), _ = cv2.getTextSize(text, LABEL_FONT, LABEL_SCALE, LABEL_THICKNESS)
    tx = (w - tw) // 2
    ty = LABEL_HEIGHT - (LABEL_HEIGHT - th) // 2
    cv2.putText(
        canvas, text, (tx, ty), LABEL_FONT, LABEL_SCALE, LABEL_COLOR, LABEL_THICKNESS
    )
    return canvas


def build_combined(left_frame, right_frame, idx):
    """Buat gambar perbandingan [INT8 | FP] dengan label."""
    left_labeled = add_label(left_frame, f"INT8  (frame {idx})", LABEL_BG_INT8)
    right_labeled = add_label(right_frame, f"FP  (frame {idx})", LABEL_BG_FP)

    # Samakan tinggi kedua sisi (label membuat tinggi = h + LABEL_HEIGHT)
    h = max(left_labeled.shape[0], right_labeled.shape[0])
    left_labeled = cv2.copyMakeBorder(
        left_labeled, 0, h - left_labeled.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    right_labeled = cv2.copyMakeBorder(
        right_labeled, 0, h - right_labeled.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

    # Kolom pemisah hitam selebar BORDER
    divider = np.zeros((h, BORDER, 3), dtype=np.uint8)

    return cv2.hconcat([left_labeled, divider, right_labeled])


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cap_int8 = cv2.VideoCapture(INT8_VIDEO)
    cap_fp = cv2.VideoCapture(FP_VIDEO)
    if not cap_int8.isOpened():
        print("[!] Gagal buka:", INT8_VIDEO)
        sys.exit(1)
    if not cap_fp.isOpened():
        print("[!] Gagal buka:", FP_VIDEO)
        sys.exit(1)

    n_int8 = int(cap_int8.get(cv2.CAP_PROP_FRAME_COUNT))
    n_fp = int(cap_fp.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[COMPARE] INT8: {n_int8} frame | FP: {n_fp} frame")

    # Validasi indeks frame masih dalam jangkauan
    max_frames = min(n_int8, n_fp)
    valid_indices = [i for i in FRAME_INDICES if i < max_frames]
    if len(valid_indices) != len(FRAME_INDICES):
        skipped = [i for i in FRAME_INDICES if i >= max_frames]
        print(f"[!] Frame di luar jangkauan ({skipped}) dilewati (maks frame: {max_frames})")

    combined_images = []  # untuk contact sheet
    saved_paths = []

    for idx in valid_indices:
        print(f"[COMPARE] frame ke-{idx} ...")
        left = read_frame_at(cap_int8, idx, "INT8")
        right = read_frame_at(cap_fp, idx, "FP")
        if left is None or right is None:
            continue

        # Pastikan dimensi sama (resize sisi yang lebih besar ke yang lebih kecil)
        if left.shape[:2] != right.shape[:2]:
            th = min(left.shape[0], right.shape[0])
            tw = min(left.shape[1], right.shape[1])
            left = cv2.resize(left, (tw, th))
            right = cv2.resize(right, (tw, th))

        combined = build_combined(left, right, idx)
        out_path = os.path.join(OUTPUT_DIR, f"compare_{idx:03d}.png")
        cv2.imwrite(out_path, combined)
        saved_paths.append(out_path)
        combined_images.append(combined)
        print(f"   -> disimpan: {out_path} ({combined.shape[1]}x{combined.shape[0]})")

    cap_int8.release()
    cap_fp.release()

    # ===================== CONTACT SHEET =====================
    if combined_images:
        # Samakan ukuran semua cell agar grid rapi
        cell_h = max(img.shape[0] for img in combined_images)
        cell_w = max(img.shape[1] for img in combined_images)
        cells = []
        for img in combined_images:
            canvas = cv2.copyMakeBorder(
                img,
                0,
                cell_h - img.shape[0],
                0,
                cell_w - img.shape[1],
                cv2.BORDER_CONSTANT,
                value=(20, 20, 20),
            )
            cells.append(canvas)

        # Susun grid 2x5 (GRID_ROWS x GRID_COLS)
        rows = []
        for r in range(GRID_ROWS):
            row_cells = cells[r * GRID_COLS : (r + 1) * GRID_COLS]
            # Pad baris jika kurang
            while len(row_cells) < GRID_COLS:
                pad = np.full_like(row_cells[0], 20)
                row_cells.append(pad)
            rows.append(cv2.hconcat(row_cells))

        grid = cv2.vconcat(rows)
        grid_path = os.path.join(OUTPUT_DIR, "compare_grid.png")
        cv2.imwrite(grid_path, grid)
        print(f"\n[COMPARE] Contact sheet -> {grid_path} ({grid.shape[1]}x{grid.shape[0]})")
    else:
        print("\n[COMPARE] Tidak ada gambar yang berhasil dibuat, contact sheet dilewati.")

    print("\n" + "=" * 60)
    print("[SELESAI] File yang dihasilkan:")
    for p in saved_paths:
        print(f"   - {p}")
    if combined_images:
        print(f"   - {os.path.join(OUTPUT_DIR, 'compare_grid.png')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
