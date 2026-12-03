"""compare_manual.py

Mencocokkan tanda manual (outputs/manual_marks.csv) dengan event sistem
jenis 'crossed' (outputs/prod_events_seg0_120.csv) memakai Hungarian
assignment satu-ke-satu dalam toleransi 0.5 detik.

Laporan:
  - jumlah manual, jumlah sistem, cocok, terlewat, berlebih
  - akurasi (recall) & presisi per blok 30 detik
  - snapshot frame untuk setiap botol terlewat -> outputs/missed_snaps/
"""

import csv
import os
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

MANUAL_CSV = os.path.join("outputs", "manual_marks.csv")
SYSTEM_CSV = os.path.join("outputs", "prod_events_seg0_120.csv")
VIDEO_PATH = os.path.join("outputs", "prod_seg0_120.mp4")
SNAP_DIR = os.path.join("outputs", "missed_snaps")
REPORT_PATH = os.path.join("outputs", "manual_compare_report.txt")

TOL_SEC = 0.5        # toleransi pencocokan (detik)
BLOCK_SEC = 30.0     # blok akurasi (detik)
FORBIDDEN_COST = 1e6  # biaya untuk pasangan di luar toleransi
LINE_X = 580
FPS_SYSTEM = 44.56787788427653


def load_manual(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            try:
                detik = float(row["detik"])
            except (TypeError, ValueError):
                detik = frame / FPS_SYSTEM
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
                detik = int(row["frame"]) / FPS_SYSTEM
            rows.append({
                "frame": int(row["frame"]),
                "detik": detik,
                "track_id": row.get("track_id", ""),
                "cx": row.get("cx", ""),
            })
    return rows


def match_hungarian(manual, system, tol=TOL_SEC):
    """Satu-ke-satu, maksimalkan jumlah pasangan dalam toleransi."""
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


def block_label(start):
    return f"{int(start)}-{int(start + BLOCK_SEC)} s"


def save_missed_snapshots(missed_manual):
    """Snapshot frame untuk tiap tanda manual tanpa pasangan sistem."""
    if not missed_manual:
        print("[SNAP] Tidak ada botol terlewat, snapshot tidak dibuat.")
        return []

    if not os.path.exists(VIDEO_PATH):
        print(f"[SNAP] [!] Video tidak ditemukan: {VIDEO_PATH}")
        return []

    os.makedirs(SNAP_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[SNAP] [!] Gagal membuka video: {VIDEO_PATH}")
        return []

    saved = []
    for item in missed_manual:
        fr = item["frame"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, frame = cap.read()
        if not ok:
            print(f"[SNAP] [!] Gagal baca frame {fr}, snapshot dilewati.")
            continue

        vis = frame.copy()
        h, _ = vis.shape[:2]
        cv2.line(vis, (LINE_X, 0), (LINE_X, h - 1), (0, 255, 255), 2)
        cv2.rectangle(vis, (4, 4), (330, 40), (0, 0, 0), -1)
        cv2.putText(
            vis,
            f"MISSED frame {fr} ({item['detik']:.2f} s)",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA,
        )

        name = f"missed_f{fr:05d}_t{item['detik']:07.2f}.jpg"
        path = os.path.join(SNAP_DIR, name)
        if cv2.imwrite(path, vis):
            saved.append(path)
        else:
            print(f"[SNAP] [!] Gagal menulis {path}")

    cap.release()
    return saved


def main():
    if not os.path.exists(MANUAL_CSV):
        print(f"[!] File tanda manual belum ada: {MANUAL_CSV}")
        print("[!] Jalankan dulu: python manual_count.py")
        return 1
    if not os.path.exists(SYSTEM_CSV):
        print(f"[!] File event sistem tidak ditemukan: {SYSTEM_CSV}")
        return 1

    manual = sorted(load_manual(MANUAL_CSV), key=lambda r: r["detik"])
    system = sorted(load_system(SYSTEM_CSV), key=lambda r: r["detik"])

    pairs, missed_idx, extra_idx = match_hungarian(manual, system)
    missed = [manual[i] for i in missed_idx]
    extra = [system[j] for j in extra_idx]

    matched = len(pairs)
    n_manual = len(manual)
    n_system = len(system)
    recall = matched / n_manual * 100.0 if n_manual else 0.0
    precision = matched / n_system * 100.0 if n_system else 0.0
    deltas = [abs(manual[r]["detik"] - system[c]["detik"]) for r, c in pairs]
    mae = float(np.mean(deltas)) if deltas else 0.0
    max_err = max(deltas) if deltas else 0.0

    # Akurasi per blok 30 detik (pasangan dihitung pada blok waktu manual)
    max_t = max([r["detik"] for r in manual] + [r["detik"] for r in system] + [0.0])
    n_blocks = max(int(np.ceil(max_t / BLOCK_SEC)), 1)
    blocks = []
    for b in range(n_blocks):
        start = b * BLOCK_SEC
        end = start + BLOCK_SEC
        man_b = sum(1 for r in manual if start <= r["detik"] < end)
        sys_b = sum(1 for r in system if start <= r["detik"] < end)
        matched_b = sum(1 for r, _ in pairs if start <= manual[r]["detik"] < end)
        blocks.append({
            "label": block_label(start),
            "manual": man_b,
            "sistem": sys_b,
            "cocok": matched_b,
            "terlewat": man_b - matched_b,
            "berlebih": sys_b - matched_b,
            "recall": matched_b / man_b * 100.0 if man_b else 0.0,
            "presisi": matched_b / sys_b * 100.0 if sys_b else 0.0,
        })

    lines = []
    add = lines.append
    add("=== PERBANDINGAN MANUAL vs SISTEM (event 'crossed') ===")
    add(f"Manual      : {n_manual} tanda")
    add(f"Sistem      : {n_system} botol")
    add(f"Cocok       : {matched}")
    add(f"Terlewat    : {len(missed)} (manual tanpa pasangan sistem)")
    add(f"Berlebih    : {len(extra)} (sistem tanpa pasangan manual)")
    add(f"Toleransi   : {TOL_SEC:.2f} s (Hungarian, satu-ke-satu)")
    add(f"Akurasi     : {recall:.1f}%  (cocok / manual = recall)")
    add(f"Presisi     : {precision:.1f}%  (cocok / sistem)")
    if deltas:
        add(f"Selisih waktu saat cocok: rata-rata {mae:.3f} s | maks {max_err:.3f} s")

    add("")
    add("--- Botol terlewat (manual tanpa pasangan) ---")
    if missed:
        for r in missed:
            add(f"  frame {r['frame']}  (t={r['detik']:.2f} s)")
    else:
        add("  (tidak ada)")

    add("")
    add("--- Berlebih (sistem tanpa pasangan manual) ---")
    if extra:
        for r in extra:
            add(
                f"  frame {r['frame']}  (t={r['detik']:.2f} s)  "
                f"track_id={r['track_id']}  cx={r['cx']}"
            )
    else:
        add("  (tidak ada)")

    add("")
    add("--- Akurasi per blok 30 detik ---")
    add(f"{'Blok':<10}{'Manual':>8}{'Sistem':>8}{'Cocok':>8}{'Terlewat':>10}"
        f"{'Berlebih':>10}{'Recall':>9}{'Presisi':>9}")
    for b in blocks:
        add(
            f"{b['label']:<10}{b['manual']:>8}{b['sistem']:>8}{b['cocok']:>8}"
            f"{b['terlewat']:>10}{b['berlebih']:>10}"
            f"{b['recall']:>8.1f}%{b['presisi']:>8.1f}%"
        )

    saved = save_missed_snapshots(missed)
    add("")
    add(f"Snapshot terlewat: {len(saved)} file -> {SNAP_DIR}")

    report = "\n".join(lines)
    print(report)

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n[REPORT] Disimpan ke {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())