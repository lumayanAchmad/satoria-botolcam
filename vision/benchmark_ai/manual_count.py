"""manual_count.py

Penandaan manual (ground truth) botol pada video hasil jalur produksi
(outputs/prod_seg0_120.mp4), memakai OpenCV.

Kontrol:
  SPACE        : jeda / lanjut
  + / =        : percepat  (0.1 0.25 0.5 1 2 4 x)
  - / _        : perlambat
  a / d        : mundur / maju 1 frame (hanya saat jeda)
  b            : tandai 1 botol (menyimpan nomor frame saat ini)
  u            : batalkan tanda terakhir
  q / ESC      : keluar (CSV tetap disimpan)

Output:
  outputs/manual_marks.csv  ->  frame,detik
"""

import csv
import os
import sys

import cv2

VIDEO_PATH = os.path.join("outputs", "prod_seg0_120.mp4")
OUTPUT_CSV = os.path.join("outputs", "manual_marks.csv")

LINE_X = 580

# FPS sumber (konveyor_sample.mp4) yang dipakai prod_events_seg0_120.csv.
# Video keluaran melaporkan 44.568 (dibulatkan), jadi konstanta ini dipakai
# supaya kolom 'detik' kedua CSV konsisten.
FPS_SYSTEM = 44.56787788427653

SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
DEFAULT_SPEED_INDEX = 2  # 0.5x

WINDOW_NAME = "Manual Count - Bottle"

COLOR_LINE = (0, 255, 255)     # cyan
COLOR_TEXT = (255, 255, 255)   # putih
COLOR_MARK = (0, 220, 255)     # kuning-oranye untuk tick tanda
COLOR_BG = (0, 0, 0)


def annotate(frame, frame_idx, total, marks, speed, paused):
    """Buat frame tampilan: garis x=580, panel info, tick tanda."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Garis virtual vertikal
    cv2.line(out, (LINE_X, 0), (LINE_X, h - 1), COLOR_LINE, 2)
    cv2.putText(
        out, f"x={LINE_X}", (LINE_X + 4, 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_LINE, 1, cv2.LINE_AA,
    )

    # Panel info kiri atas
    panel_w, panel_h = 252, 104
    cv2.rectangle(out, (6, 6), (6 + panel_w, 6 + panel_h), COLOR_BG, -1)
    state = "PAUSE" if paused else "PLAY"
    lines = [
        f"Frame : {frame_idx} / {max(total - 1, 0)}",
        f"Waktu : {frame_idx / FPS_SYSTEM:.2f} s",
        f"Tanda : {len(marks)}",
        f"Speed : {speed:g}x  [{state}]",
    ]
    for i, text in enumerate(lines):
        cv2.putText(
            out, text, (14, 26 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1, cv2.LINE_AA,
        )

    # Bar petunjuk di bawah
    hint = "SPACE play/pause | +/- speed | a/d step | b=mark | u=undo | q=quit"
    cv2.rectangle(out, (0, h - 20), (w, h), COLOR_BG, -1)
    cv2.putText(
        out, hint, (6, h - 6),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_TEXT, 1, cv2.LINE_AA,
    )

    # Tick posisi tanda pada timeline
    for fr in marks:
        x = int(round(fr / max(total - 1, 1) * (w - 1)))
        cv2.line(out, (x, h - 26), (x, h - 20), COLOR_MARK, 1)
    return out


def save_marks(marks, path=None):
    """Tulis CSV frame,detik (urut sesuai urutan penandaan)."""
    path = path or OUTPUT_CSV
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "detik"])
        for fr in marks:
            writer.writerow([fr, f"{fr / FPS_SYSTEM:.3f}"])
    print(f"[MANUAL] {len(marks)} tanda disimpan ke {path}")
    return path


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"[!] Video tidak ditemukan: {VIDEO_PATH}")
        return 1

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[!] Gagal membuka video: {VIDEO_PATH}")
        return 1

    fps_play = cap.get(cv2.CAP_PROP_FPS)
    if not fps_play or fps_play <= 0:
        fps_play = FPS_SYSTEM
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[MANUAL] Video: {VIDEO_PATH} ({w}x{h} @ {fps_play:.3f} FPS, {total} frame)")
    print(f"[MANUAL] Kecepatan awal: {SPEEDS[DEFAULT_SPEED_INDEX]:g}x | garis x={LINE_X}")
    print("[MANUAL] SPACE jeda/lanjut | +/- kecepatan | a/d 1 frame saat jeda")
    print("[MANUAL] b tandai botol | u batalkan tanda terakhir | q keluar")

    ok, frame = cap.read()
    if not ok:
        print("[!] Gagal membaca frame pertama.")
        cap.release()
        return 1

    frame_idx = 0
    marks = []
    speed_index = DEFAULT_SPEED_INDEX
    paused = False
    last_idx = max(total - 1, 0)

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    except cv2.error:
        pass

    try:
        while True:
            speed = SPEEDS[speed_index]
            cv2.imshow(
                WINDOW_NAME,
                annotate(frame, frame_idx, total, marks, speed, paused),
            )
            delay = 30 if paused else max(1, int(round(1000.0 / (fps_play * speed))))
            raw = cv2.waitKey(delay)
            key = raw & 0xFF if raw >= 0 else -1

            if key in (ord("q"), 27):
                break

            if key == ord(" "):
                paused = not paused

            elif key in (43, ord("+"), ord("=")):  # '+' / '='
                if speed_index < len(SPEEDS) - 1:
                    speed_index += 1
                    print(f"[SPEED] {SPEEDS[speed_index]:g}x")

            elif key in (45, ord("-"), ord("_")):
                if speed_index > 0:
                    speed_index -= 1
                    print(f"[SPEED] {SPEEDS[speed_index]:g}x")

            elif key == ord("b"):
                if frame_idx not in marks:
                    marks.append(frame_idx)
                    print(
                        f"[MARK] frame {frame_idx} "
                        f"({frame_idx / FPS_SYSTEM:.3f} s) | total tanda: {len(marks)}"
                    )
                else:
                    print(f"[MARK] frame {frame_idx} sudah ditandai, dilewati")

            elif key == ord("u"):
                if marks:
                    removed = marks.pop()
                    print(f"[UNDO] batalkan frame {removed} | total tanda: {len(marks)}")
                else:
                    print("[UNDO] belum ada tanda")

            elif key == ord("a") and paused:
                if frame_idx > 0:
                    frame_idx -= 1
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok_seek, f_seek = cap.read()
                    if ok_seek:
                        frame = f_seek

            elif key == ord("d") and paused:
                if frame_idx < last_idx:
                    frame_idx += 1
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok_seek, f_seek = cap.read()
                    if ok_seek:
                        frame = f_seek

            if paused:
                continue

            ok_next, next_frame = cap.read()
            if not ok_next or frame_idx >= last_idx:
                frame_idx = last_idx
                paused = True
                print("[MANUAL] Mencapai frame terakhir.")
                continue
            frame = next_frame
            frame_idx += 1

    except KeyboardInterrupt:
        print("\n[MANUAL] Dihentikan (Ctrl+C).")
    finally:
        cv2.destroyAllWindows()
        cap.release()
        save_marks(marks)

    print(f"[MANUAL] Selesai. Total tanda manual: {len(marks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())