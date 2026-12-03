"""label_custom.py

Alat labeling manual ringan berbasis OpenCV untuk merevisi pra-label YOLO.
Output langsung berupa file .txt format YOLO di folder --labels
(class selalu 0 / "bottle", koordinat ternormalisasi 0-1).

Contoh:
  python label_custom.py --images dataset/images/train --labels dataset/labels/train
  python label_custom.py --images dataset/images/train --labels dataset/labels/train ^
      --priority priority.txt --classes classes.txt

Kontrol:
  Normal : klik box = pilih | W = add | D = hapus box terpilih (tanpa pilihan: mode del)
           Space/kanan = next | A/kiri = prev | S = save | R = reset ke pra-label
           Q/Esc = quit
  Add    : klik kiri 1 = pojok kiri-atas, klik kiri 2 = pojok kanan-bawah, Esc = batal
  Del    : klik kiri dekat box (radius 30 px dari center) = hapus, Esc = kembali

Backup:
  Saat pertama kali dijalankan untuk satu split, semua file .txt di folder
  --labels disalin ke <dataset>/labels_backup/<split>/ dan tidak pernah ditimpa.

Progress:
  <labels>/.label_progress.json  ->  {nama_gambar: timestamp_save_terakhir}

Catatan: gambar tidak pernah diubah/di-resize saat disimpan; hanya file .txt.
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

WINDOW = "Label Custom"
FONT = cv2.FONT_HERSHEY_SIMPLEX

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

BOX_COLOR = (0, 220, 0)      # hijau  : label existing / tersimpan
ADD_COLOR = (220, 150, 0)    # biru   : box yang sedang dibuat
SEL_COLOR = (0, 0, 220)      # merah  : box terpilih
TEXT_COLOR = (255, 255, 255)
BAR_COLOR = (0, 0, 0)

DELETE_RADIUS = 30           # px, jarak cursor ke center box saat mode del
MIN_BOX_PX = 2               # box lebih kecil dari ini dibatalkan

HELP_TEXT = "Space=next  A=prev  W=add  D=del  S=save  Q=quit  R=reset_to_prelabel"

# Kode tombol panah berbeda antar backend (Windows / GTK / macOS)
LEFT_KEYS = {2424832, 65361, 63234}
RIGHT_KEYS = {2555904, 65363, 63235}


def _dashed_line(img, p1, p2, color, thickness=1, dash=6, gap=4):
    x1, y1 = p1
    x2, y2 = p2
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist <= 0:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    t = 0.0
    while t < dist:
        t2 = min(t + dash, dist)
        cv2.line(
            img,
            (int(round(x1 + dx * t)), int(round(y1 + dy * t))),
            (int(round(x1 + dx * t2)), int(round(y1 + dy * t2))),
            color,
            thickness,
            cv2.LINE_AA,
        )
        t += dash + gap


def _dashed_rect(img, p1, p2, color, thickness=1):
    x1, y1 = p1
    x2, y2 = p2
    _dashed_line(img, (x1, y1), (x2, y1), color, thickness)
    _dashed_line(img, (x2, y1), (x2, y2), color, thickness)
    _dashed_line(img, (x2, y2), (x1, y2), color, thickness)
    _dashed_line(img, (x1, y2), (x1, y1), color, thickness)


def prepare_backup(labels_dir):
    """Salin semua .txt ke labels_backup/<split>/ sekali saja."""
    if labels_dir.parent.name.lower() == "labels":
        backup_dir = labels_dir.parent.parent / "labels_backup" / labels_dir.name
    elif labels_dir.name.lower() == "labels":
        backup_dir = labels_dir.parent / "labels_backup"
    else:
        backup_dir = labels_dir.parent / "labels_backup" / labels_dir.name

    if backup_dir.exists():
        return backup_dir, 0, False

    backup_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in labels_dir.glob("*.txt"):
        dst = backup_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
            copied += 1
    return backup_dir, copied, True


class Labeler:
    def __init__(self, images_dir, labels_dir, priority_names, classes):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.classes = classes

        self.progress_path = labels_dir / ".label_progress.json"
        self.progress = self._load_progress()

        self.priority_input = list(priority_names)
        self.items, self.priority_found = self._build_items()

        self.prelabel_cache = {}
        self.session = {}
        self.index = -1
        self.image = None
        self.w = 0
        self.h = 0
        self.boxes = []
        self.prelabel = []
        self.selected = -1
        self.mode = "normal"
        self.add_first = None
        self.mouse = None
        self._window_size = (0, 0)

    # ------------------------- data / IO -------------------------
    def _load_progress(self):
        if not self.progress_path.exists():
            return {}
        try:
            data = json.loads(self.progress_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[!] Gagal membaca progress ({exc}), mulai dari kosong.")
            return {}
        if not isinstance(data, dict):
            print("[!] Format progress bukan dict, mulai dari kosong.")
            return {}
        return {str(k): str(v) for k, v in data.items()}

    def _write_progress(self):
        self.progress_path.write_text(
            json.dumps(self.progress, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _build_items(self):
        files = sorted(
            [
                p
                for p in self.images_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMG_EXTS
            ],
            key=lambda p: p.name.lower(),
        )
        by_lower = {p.name.lower(): p for p in files}

        ordered = []
        found = []
        missing = []
        for name in self.priority_input:
            path = by_lower.get(name.lower())
            if path is None:
                missing.append(name)
                continue
            if path not in ordered:
                ordered.append(path)
                found.append(path.name)

        if missing:
            print(f"[!] {len(missing)} nama priority tidak ditemukan: "
                  + ", ".join(missing[:5])
                  + ("..." if len(missing) > 5 else ""))

        rest = [p for p in files if p not in ordered]
        return ordered + rest, found

    def _label_path(self, image_path):
        return self.labels_dir / (image_path.stem + ".txt")

    def _read_labels(self, image_path):
        """Baca label YOLO; class diabaikan (selalu ditulis 0 saat save)."""
        path = self._label_path(image_path)
        boxes = []
        if not path.exists():
            return boxes
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
            except ValueError:
                continue
            if bw <= 0 or bh <= 0:
                continue
            boxes.append([
                min(max(cx, 0.0), 1.0),
                min(max(cy, 0.0), 1.0),
                min(max(bw, 1e-6), 1.0),
                min(max(bh, 1e-6), 1.0),
            ])
        return boxes

    # ------------------------- frame state -------------------------
    def _load_frame(self, index):
        path = self.items[index]
        image = cv2.imread(str(path))
        if image is None:
            print(f"[!] Gagal membaca gambar: {path}")
            return False

        self.index = index
        self.image = image
        self.h, self.w = image.shape[:2]

        name = path.name
        if name not in self.prelabel_cache:
            self.prelabel_cache[name] = self._read_labels(path)

        self.prelabel = [list(b) for b in self.prelabel_cache[name]]
        self.boxes = [list(b) for b in self.prelabel]
        self.selected = -1
        self.mode = "normal"
        self.add_first = None
        self.mouse = None
        return True

    def go_to(self, index):
        if not self.items:
            return False
        if index < 0 or index >= len(self.items):
            return False
        step = 1 if index >= self.index else -1
        i = index
        while 0 <= i < len(self.items):
            if self._load_frame(i):
                return True
            i += step
        return False

    def _navigate(self, delta):
        target = self.index + delta
        if target < 0 or target >= len(self.items):
            print("[NAV] sudah di ujung daftar")
            return
        self.save()
        self.go_to(target)

    # ------------------------- simpan -------------------------
    def save(self, quiet=False):
        if self.image is None or self.index < 0:
            return
        path = self.items[self.index]
        lines = []
        for box in self.boxes:
            cx = min(max(float(box[0]), 0.0), 1.0)
            cy = min(max(float(box[1]), 0.0), 1.0)
            bw = min(max(float(box[2]), 1e-6), 1.0)
            bh = min(max(float(box[3]), 1e-6), 1.0)
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        text = ("\n".join(lines) + "\n") if lines else ""
        self._label_path(path).write_text(text, encoding="utf-8")

        name = path.name
        pre = len(self.prelabel_cache.get(name, []))
        self.session[name] = (len(self.boxes), pre)
        self.progress[name] = datetime.now().isoformat(timespec="seconds")
        self._write_progress()

        if not quiet:
            print(f"[SAVE] {name}: {len(self.boxes)} box")

    # ------------------------- geometri -------------------------
    def _box_px(self, box):
        cx, cy, bw, bh = box
        x1 = (cx - bw / 2.0) * self.w
        y1 = (cy - bh / 2.0) * self.h
        x2 = (cx + bw / 2.0) * self.w
        y2 = (cy + bh / 2.0) * self.h
        return (
            int(round(x1)), int(round(y1)),
            int(round(x2)), int(round(y2)),
        )

    def _box_center(self, box):
        cx, cy, _bw, _bh = box
        return cx * self.w, cy * self.h

    def _hit_box(self, x, y):
        for idx in range(len(self.boxes) - 1, -1, -1):
            x1, y1, x2, y2 = self._box_px(self.boxes[idx])
            if x1 <= x <= x2 and y1 <= y <= y2:
                return idx
        return -1

    def _nearest_box(self, x, y, radius):
        best = -1
        best_dist = float(radius)
        for idx, box in enumerate(self.boxes):
            bx, by = self._box_center(box)
            dist = float(np.hypot(bx - x, by - y))
            if dist <= best_dist:
                best_dist = dist
                best = idx
        return best

    # ------------------------- mouse -------------------------
    def _to_image(self, x, y):
        """Map koordinat window -> koordinat gambar (window boleh di-resize)."""
        w, h = self.w, self.h
        try:
            rect = cv2.getWindowImageRect(WINDOW)
            rw, rh = int(rect[2]), int(rect[3])
        except cv2.error:
            rw, rh = w, h
        if rw <= 0 or rh <= 0:
            rw, rh = w, h

        scale = min(rw / float(w), rh / float(h))
        if scale <= 0:
            scale = 1.0
        off_x = (rw - w * scale) / 2.0
        off_y = (rh - h * scale) / 2.0

        ix = (x - off_x) / scale
        iy = (y - off_y) / scale
        ix = int(round(min(max(ix, 0.0), w - 1)))
        iy = int(round(min(max(iy, 0.0), h - 1)))
        return ix, iy

    def _on_mouse(self, event, x, y, flags, param):
        if self.image is None:
            return

        ix, iy = self._to_image(x, y)
        self.mouse = (ix, iy)

        if event == cv2.EVENT_MOUSEMOVE:
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.mode == "add":
            if self.add_first is None:
                self.add_first = (ix, iy)
            else:
                self._finish_add(ix, iy)
            return

        if self.mode == "del":
            idx = self._nearest_box(ix, iy, DELETE_RADIUS)
            if idx >= 0:
                self.boxes.pop(idx)
                self.selected = -1
                print(f"[DEL] box dihapus, sisa {len(self.boxes)} box")
            return

        self.selected = self._hit_box(ix, iy)

    def _finish_add(self, ix, iy):
        x1, y1 = self.add_first
        self.add_first = None
        self.mode = "normal"

        x1, x2 = sorted((x1, ix))
        y1, y2 = sorted((y1, iy))
        if (x2 - x1) < MIN_BOX_PX or (y2 - y1) < MIN_BOX_PX:
            print("[ADD] box terlalu kecil, dibatalkan")
            return

        self.boxes.append([
            ((x1 + x2) / 2.0) / self.w,
            ((y1 + y2) / 2.0) / self.h,
            (x2 - x1) / float(self.w),
            (y2 - y1) / float(self.h),
        ])
        self.selected = len(self.boxes) - 1
        print(f"[ADD] box ditambahkan, total {len(self.boxes)} box")

    # ------------------------- render -------------------------
    def _priority_remaining(self):
        if not self.priority_found:
            return 0
        return sum(1 for name in self.priority_found if name not in self.progress)

    def _render(self):
        canvas = self.image.copy()

        for idx, box in enumerate(self.boxes):
            x1, y1, x2, y2 = self._box_px(box)
            if idx == self.selected:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), SEL_COLOR, 3)
            else:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, 2)

        if self.mode == "add" and self.add_first is not None and self.mouse is not None:
            _dashed_rect(canvas, self.add_first, self.mouse, ADD_COLOR, 1)
            cv2.circle(canvas, self.add_first, 3, ADD_COLOR, -1)

        h, w = canvas.shape[:2]
        info = (
            f"File: {self.items[self.index].name} | "
            f"Frame: {self.index + 1}/{len(self.items)} | "
            f"Box: {len(self.boxes)} | "
            f"Mode: {self.mode} | "
            f"Priority: {self._priority_remaining()}"
        )
        (tw, th), tb = cv2.getTextSize(info, FONT, 0.45, 1)
        cv2.rectangle(canvas, (0, 0), (min(w - 1, tw + 12), th + tb + 8), BAR_COLOR, -1)
        cv2.putText(
            canvas, info, (6, th + 2), FONT, 0.45, TEXT_COLOR, 1, cv2.LINE_AA
        )

        (hw, hh), hb = cv2.getTextSize(HELP_TEXT, FONT, 0.36, 1)
        bar_top = h - (hh + hb + 8)
        cv2.rectangle(canvas, (0, bar_top), (min(w - 1, hw + 12), h - 1), BAR_COLOR, -1)
        cv2.putText(
            canvas, HELP_TEXT, (6, h - 5), FONT, 0.36, TEXT_COLOR, 1, cv2.LINE_AA
        )
        return canvas

    def _apply_window_size(self):
        if (self.w, self.h) != self._window_size:
            cv2.resizeWindow(WINDOW, self.w, self.h)
            self._window_size = (self.w, self.h)

    # ------------------------- keyboard -------------------------
    def _handle_key(self, key):
        if key in LEFT_KEYS:
            if self.mode == "normal":
                self._navigate(-1)
            return True
        if key in RIGHT_KEYS:
            if self.mode == "normal":
                self._navigate(1)
            return True

        c = key & 0xFF

        if c in (ord("q"), ord("Q")):
            return False

        if c == 27:  # Esc
            if self.mode == "add":
                self.mode = "normal"
                self.add_first = None
                print("[ADD] dibatalkan")
            elif self.mode == "del":
                self.mode = "normal"
            else:
                return False
            return True

        if self.mode == "add":
            return True

        if c == ord(" "):
            if self.mode == "normal":
                self._navigate(1)
        elif c in (ord("a"), ord("A")):
            if self.mode == "normal":
                self._navigate(-1)
        elif c in (ord("w"), ord("W")):
            if self.mode == "normal":
                self.mode = "add"
                self.add_first = None
                print("[ADD] klik pojok kiri-atas, lalu pojok kanan-bawah")
        elif c in (ord("d"), ord("D")):
            if self.mode == "normal":
                if self.selected >= 0:
                    self.boxes.pop(self.selected)
                    self.selected = -1
                    print(f"[DEL] box terpilih dihapus, sisa {len(self.boxes)} box")
                else:
                    self.mode = "del"
                    print("[DEL] klik dekat box (radius 30 px), Esc kembali")
        elif c in (ord("s"), ord("S")):
            if self.mode == "normal":
                self.save()
        elif c in (ord("r"), ord("R")):
            if self.mode == "normal":
                self.boxes = [list(b) for b in self.prelabel]
                self.selected = -1
                print("[RESET] label dikembalikan ke pra-label (belum disimpan)")
        return True

    # ------------------------- ringkasan -------------------------
    def _print_summary(self):
        n_frames = len(self.session)
        total_boxes = sum(v[0] for v in self.session.values())
        zero = sum(1 for v in self.session.values() if v[0] == 0)
        changed = sum(1 for v in self.session.values() if v[0] != v[1])

        print("\n=== RINGKASAN ===")
        print(f"Frame dilabeling (sesi ini)     : {n_frames}")
        print(f"Total box                       : {total_boxes}")
        print(f"Frame dengan 0 box              : {zero}")
        print(f"Box count berubah dari pra-label: {changed}")
        print(f"Progress                        : {self.progress_path}")
        print("=================")

    # ------------------------- loop -------------------------
    def run(self):
        if not self.items:
            print("[!] Tidak ada gambar .jpg/.png di folder --images.")
            return

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, self._on_mouse)

        if not self.go_to(0):
            print("[!] Tidak ada gambar yang bisa dibaca.")
            cv2.destroyAllWindows()
            return

        self._apply_window_size()
        try:
            while True:
                self._apply_window_size()
                cv2.imshow(WINDOW, self._render())
                key = cv2.waitKeyEx(30)
                if key == -1:
                    try:
                        visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
                    except cv2.error:
                        visible = 1
                    if visible < 1:
                        print("[INFO] Window ditutup.")
                        break
                    continue
                if not self._handle_key(key):
                    break
        finally:
            self.save(quiet=True)
            cv2.destroyAllWindows()
            self._print_summary()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="label_custom.py",
        description=(
            "Labeling manual ringan untuk merevisi pra-label YOLO. "
            "Output: file .txt (class 0 = bottle) di folder --labels."
        ),
        epilog=(
            "Kontrol: Space/kanan=next, A/kiri=prev, W=add, D=del, S=save, "
            "Q=quit, R=reset_to_prelabel. Mode add/del: Esc untuk kembali. "
            "Backup pra-label dibuat sekali di <dataset>/labels_backup/<split>/."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--images", required=True,
        help="folder gambar, mis. dataset/images/train",
    )
    parser.add_argument(
        "--labels", required=True,
        help="folder label YOLO .txt, mis. dataset/labels/train",
    )
    parser.add_argument(
        "--priority", default=None,
        help="file teks berisi nama file (tanpa path) yang didahulukan, satu per baris",
    )
    parser.add_argument(
        "--classes", default=None,
        help=(
            "file teks nama class, satu per baris "
            "(default: classes.txt; dibuat otomatis berisi 'bottle' bila belum ada)"
        ),
    )
    args = parser.parse_args(argv)

    images_dir = Path(args.images)
    labels_dir = Path(args.labels)

    if not images_dir.is_dir():
        print(f"[!] Folder gambar tidak ditemukan: {images_dir}")
        return 1
    if not labels_dir.is_dir():
        print(f"[!] Folder label tidak ditemukan: {labels_dir}")
        return 1

    if args.classes:
        classes_path = Path(args.classes)
        if not classes_path.is_file():
            print(f"[!] File class tidak ditemukan: {classes_path}")
            return 1
    else:
        classes_path = Path("classes.txt")
        if not classes_path.exists():
            classes_path.write_text("bottle\n", encoding="utf-8")
            print(f"[CLASSES] {classes_path} dibuat otomatis (1 class: bottle)")

    classes = [
        line.strip()
        for line in classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not classes:
        classes = ["bottle"]
        print("[CLASSES] File class kosong, memakai default: bottle")
    preview = ", ".join(classes[:5]) + ("..." if len(classes) > 5 else "")
    print(f"[CLASSES] {len(classes)} class: {preview}")

    priority_names = []
    if args.priority:
        priority_path = Path(args.priority)
        if not priority_path.is_file():
            print(f"[!] File priority tidak ditemukan: {priority_path}")
            return 1
        priority_names = [
            line.strip()
            for line in priority_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    backup_dir, copied, created = prepare_backup(labels_dir)
    if created:
        print(f"[BACKUP] {backup_dir} dibuat, {copied} file pra-label disalin")
    else:
        print(f"[BACKUP] {backup_dir} sudah ada, tidak diubah")

    app = Labeler(images_dir, labels_dir, priority_names, classes)
    if not app.items:
        print(f"[!] Tidak ada gambar di folder --images: {images_dir}")
        return 1

    print(f"[INFO] Images: {images_dir} ({len(app.items)} file)")
    print(f"[INFO] Labels: {labels_dir}")
    print(
        f"Priority frames: {len(app.priority_found)}, "
        f"Regular frames: {len(app.items) - len(app.priority_found)}"
    )

    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())