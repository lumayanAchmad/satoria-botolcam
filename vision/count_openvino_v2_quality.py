#!/usr/bin/env python3
"""count_openvino_v2.py - Penghitung objek (botol) melewati garis, OpenVINO (Intel iGPU/CPU).

Peningkatan dibanding versi sebelumnya
  Performa  : preprocessing dijalankan DI DALAM model OpenVINO (kirim uint8 NHWC, konversi
              float/skala/BGR->RGB/transpose oleh device), cache kompilasi GPU, pembaca
              kamera di thread terpisah (selalu frame terbaru), NMS hanya untuk model klasik.
  Akurasi   : tracker 2 tahap ala ByteTrack (deteksi confidence rendah menyelamatkan track),
              asosiasi Hungarian (scipy bila ada), prediksi kecepatan yang dihaluskan,
              hitungan berbasis sisi + hysteresis, mode --one-way (lepas ID yang "dicuri"),
              filter ROI & ukuran box, penggabungan box botol terpotong.
  Operasional: folder sesi (events.csv, summary.txt, state.json, video, snapshot),
              statistik botol/menit, MQTT opsional, pemilih garis interaktif (--pick-line).
  Dashboard : vision_config.json menjadi default (garis/arah/verdict-delay/MQTT), payload
              vision/botol/count lengkap (total, in/out, GOOD/NOTGOOD, rate, fps, latensi,
              timestamp +07:00), auto-reconnect MQTT non-blocking.
  Bukti QC  : foto frame + bounding box + ID botol NOTGOOD disimpan otomatis ke
              <folder sesi>/notgood_snapshots/ (matikan dengan --no-notgood-snapshot).

Contoh
  python count_openvino_v2.py --model best_openvino_model --source 0 --show
  python count_openvino_v2.py --model best_openvino_model --source 0 --pick-line --show
  python count_openvino_v2.py --model best_openvino_model --source video.mp4 --save --show
  python count_openvino_v2.py --model best_openvino_model --source http://IP:8080/video \\
         --line 0.5,0,0.5,1 --one-way --direction in --show

Hotkey (saat --show): q/Esc = berhenti, s = snapshot

MODE KUALITAS (opsional) - hasil: hitungan GOOD dan NOTGOOD terpisah
  A) ADA/TIDAK ADA LABEL (disarankan; tidak perlu kelas 'notgood' saat melatih):
       --bottle-class botol --label-class label
     Model mendeteksi 'botol' dan 'label' (nama atau id kelas). Hanya botol yang dilacak/dihitung;
     label dipakai sebagai bukti. Botol GOOD bila label terlihat di dalam kotaknya pada
     >= --label-min-frames (default 2) frame dalam --label-window (default 30) frame terakhir, selain itu NOTGOOD.
     --verdict-delay N menunda vonis N frame setelah menyeberang garis agar bukti label lebih lengkap.
  B) KELAS LANGSUNG (model punya kelas good/notgood per botol):
       --ng-names notgood        (atau --ng-classes <id>)     bobot sensitivitas: --ng-weight
     Vonis dari jumlah conf kelas selama botol terlacak.
  Tanpa opsi di atas perilaku sama seperti biasa. Hasil: kolom 'kelas' di events.csv, kotak merah
  untuk NOTGOOD, GOOD/NOTGOOD di HUD, state.json, ringkasan, dan MQTT.
"""
import argparse
import csv
import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

try:  # opsional; tanpa scipy dipakai asosiasi greedy
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None


# ============================================================ konfigurasi
WIB = timezone(timedelta(hours=7))   # zona waktu lokal lini produksi (UTC+7)
CONFIG_NAME = "vision_config.json"
DEFAULT_CONFIG = {
    "mqtt_broker": "192.168.232.196",
    "mqtt_port": 1883,
    "mqtt_topic": "vision/botol/count",
    "line": "0.6,0,0.6,1",
    "direction": "out",
    "verdict_delay": 3,
}


def load_config(path):
    """Baca vision_config.json; nilai yang tidak ada memakai DEFAULT_CONFIG."""
    cfg = dict(DEFAULT_CONFIG)
    p = Path(path)
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                cfg.update(data)
        except Exception as e:
            print(f"[warn] gagal membaca config '{p}': {e}; memakai default")
    return cfg


# ============================================================ pre-processing
def letterbox(img, new_hw, color=(114, 114, 114)):
    h, w = img.shape[:2]
    nh, nw = new_hw
    if (w, h) == (nw, nh):
        return img, 1.0, 0, 0
    r = min(nh / h, nw / w)
    rw, rh = int(round(w * r)), int(round(h * r))
    if (w, h) != (rw, rh):
        img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (nw - rw) / 2, (nh - rh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    if img.shape[:2] != (nh, nw):
        img = cv2.resize(img, (nw, nh))
    return img, r, left, top


# ============================================================ filter & merge
def filter_dets(dets, roi, min_h, max_w, max_h):
    """Buang deteksi di luar ROI atau dengan ukuran tidak masuk akal."""
    if roi is None and not (min_h or max_w or max_h):
        return dets
    out = []
    for d in dets:
        w, h = d[2] - d[0], d[3] - d[1]
        if min_h and h < min_h:
            continue
        if max_w and w > max_w:
            continue
        if max_h and h > max_h:
            continue
        if roi is not None:
            cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
            if not (roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]):
                continue
        out.append(d)
    return out


def merge_x_overlap(dets, min_overlap=0.4, max_w_ratio=1.4, max_gap=0.0):
    """Gabungkan box yang sejajar horizontal (potongan botol yang terdeteksi terpisah).
    dets: list (x1,y1,x2,y2,conf,cls). min_overlap<=0 -> nonaktif."""
    if min_overlap <= 0 or len(dets) <= 1:
        return dets
    boxes = sorted((list(d) for d in dets), key=lambda d: d[0])
    changed = True
    while changed:
        changed = False
        merged = []
        for d in boxes:
            for m in merged:
                inter = min(m[2], d[2]) - max(m[0], d[0])
                min_w = max(1e-6, min(m[2] - m[0], d[2] - d[0]))
                max_w = max(m[2] - m[0], d[2] - d[0])
                new_w = max(m[2], d[2]) - min(m[0], d[0])
                gap = max(m[1], d[1]) - min(m[3], d[3])
                max_h = max(m[3] - m[1], d[3] - d[1])
                ok_gap = max_gap <= 0 or gap <= max_gap * max_h
                if inter / min_w >= min_overlap and new_w <= max_w_ratio * max_w and ok_gap:
                    if d[4] > m[4]:
                        m[4], m[5] = d[4], d[5]
                    m[0], m[1] = min(m[0], d[0]), min(m[1], d[1])
                    m[2], m[3] = max(m[2], d[2]), max(m[3], d[3])
                    changed = True
                    break
            else:
                merged.append(d)
        boxes = sorted(merged, key=lambda d: d[0])
    return [tuple(b) for b in boxes]


# ============================================================ detektor async
class AsyncDetector:
    def __init__(self, model_path, device="AUTO", conf_min=0.15, iou=0.5, classes=None,
                 imgsz=None, num_requests=2, perf_hint="LATENCY", cache_dir=None):
        p = Path(model_path)
        xml = next(p.glob("*.xml")) if p.is_dir() else p
        self.core = ov.Core()
        if cache_dir:
            try:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                self.core.set_property({"CACHE_DIR": str(cache_dir)})
            except Exception as e:
                print(f"[warn] CACHE_DIR gagal: {e}")

        self.n_out = 1

        def load():
            m = self.core.read_model(str(xml))
            self.n_out = len(m.outputs)
            if len(m.outputs) > 1:   # model segmentasi: mask tidak dipakai -> pangkas cabangnya
                try:
                    m = ov.Model([m.output(0)], m.get_parameters(), "det_only")
                except Exception as e:
                    print(f"[warn] gagal memangkas output mask ({e}); pakai model penuh")
            if imgsz:
                try:
                    shp = m.input(0).shape
                    if len(shp) == 4 and shp[1] == 3:
                        m.reshape({0: [1, 3, imgsz, imgsz]})
                except Exception as e:
                    print(f"[warn] reshape gagal ({e}); pakai ukuran asli model")
            return m

        model = load()
        try:
            shp = model.input(0).shape
            self.h, self.w = int(shp[2]), int(shp[3])
        except Exception:  # model dinamis
            self.h = self.w = int(imgsz or 640)
            model.reshape({0: [1, 3, self.h, self.w]})

        # Preprocessing di dalam model: u8 NHWC -> f32 NCHW, BGR->RGB, /255 (dikerjakan device)
        self.ov_preproc = False
        try:
            from openvino.preprocess import PrePostProcessor
            ppp = PrePostProcessor(model)
            ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC"))
            ppp.input().model().set_layout(ov.Layout("NCHW"))
            ppp.input().preprocess().reverse_channels().convert_element_type(
                ov.Type.f32).scale(255.0)
            model = ppp.build()
            self.ov_preproc = True
        except Exception as e:
            print(f"[warn] preprocessing-in-model gagal ({e}); pakai preprocessing CPU")
            model = load()

        config = {"PERFORMANCE_HINT": perf_hint}
        try:
            self.compiled = self.core.compile_model(model, device, config)
        except Exception as e:
            print(f"[error] gagal compile ke '{device}': {e}")
            print(f"[info] device tersedia: {self.core.available_devices}")
            print("[info] fallback ke CPU...")
            self.compiled = self.core.compile_model(model, "CPU", config)
            device = "CPU"
        try:
            self.exec_device = str(self.compiled.get_property("EXECUTION_DEVICES"))
        except Exception:
            self.exec_device = device

        self.conf_min, self.iou = conf_min, iou
        self.classes = set(classes) if classes else None
        self.names = self._load_names(xml.parent)

        self.queue = ov.AsyncInferQueue(self.compiled, jobs=num_requests)
        self.queue.set_callback(self._on_done)
        self._results = {}

        dummy = self._blob(np.zeros((self.h, self.w, 3), np.uint8))
        for _ in range(3):  # warmup
            try:
                self.compiled(dummy)
            except Exception:
                break
        print(f"[info] device={self.exec_device} | input {self.w}x{self.h} | "
              f"jobs={num_requests} | hint={perf_hint} | preproc-in-model={self.ov_preproc}")

    @staticmethod
    def _load_names(folder):
        meta = folder / "metadata.yaml"
        if meta.exists():
            try:
                import yaml
                names = yaml.safe_load(meta.read_text(encoding="utf-8")).get("names", {})
                return {int(k): str(v) for k, v in names.items()}
            except Exception:
                pass
        return {}

    def _blob(self, img):
        if self.ov_preproc:
            return np.ascontiguousarray(img)[None]                 # (1,H,W,3) uint8
        return cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)  # (1,3,H,W) float32

    def submit(self, frame_id, frame):
        img, r, px, py = letterbox(frame, (self.h, self.w))
        self.queue.start_async({0: self._blob(img)},
                               userdata=(frame_id, r, px, py, frame.shape[:2]))

    def try_get(self, frame_id):
        return self._results.pop(frame_id, None)

    def wait_all(self):
        self.queue.wait_all()

    def _on_done(self, request, userdata):
        frame_id, r, px, py, hw = userdata
        try:
            out = request.get_output_tensor(0).data
            self._results[frame_id] = self._post(out, r, px, py, hw)
        except Exception as e:  # tanpa ini hasil tak pernah ada & antrean macet
            print(f"[warn] post-process frame {frame_id} gagal: {e}")
            self._results[frame_id] = []

    def _post(self, out, r, px, py, hw):
        out = np.squeeze(out, 0)
        # NMS-free (YOLO26/v10): baris = deteksi [x1,y1,x2,y2,conf,cls, (koef mask...)]
        e2e = out.shape[0] > out.shape[1] and out.shape[1] >= 6
        if e2e:
            xyxy, conf, cls = out[:, :4].copy(), out[:, 4], out[:, 5].astype(int)
            keep = conf >= self.conf_min
            xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
        else:
            if out.shape[0] < out.shape[1]:
                out = out.T
            nc = len(self.names) if self.names else out.shape[1] - 4 - (32 if self.n_out >= 2 else 0)
            scores = out[:, 4:4 + nc]
            cls = scores.argmax(1)
            conf = scores[np.arange(len(scores)), cls]
            keep = conf >= self.conf_min
            out, conf, cls = out[keep], conf[keep], cls[keep]
            cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
            xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        if self.classes is not None and len(cls):
            m = np.isin(cls, list(self.classes))
            xyxy, conf, cls = xyxy[m], conf[m], cls[m]
        if len(conf) == 0:
            return []
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - px) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - py) / r
        H, W = hw
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, W - 1)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, H - 1)
        if e2e:
            idx = range(len(conf))
        else:
            # NMS PER KELAS: kotak kelas berbeda (mis. botol vs label) tidak saling menekan
            tl = [[float(b[0]) + 10000.0 * int(c), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
                  for b, c in zip(xyxy, cls)]
            idx = cv2.dnn.NMSBoxes(tl, conf.astype(float).tolist(), self.conf_min, self.iou)
            idx = np.array(idx).flatten().astype(int) if len(idx) else []
        return [(*xyxy[i].tolist(), float(conf[i]), int(cls[i])) for i in idx]


# ============================================================ pelacak 2 tahap
class Tracker:
    """Pelacak ala ByteTrack yang ringan.
    Tahap 1: track <-> deteksi confidence tinggi. Tahap 2: track yang tersisa <-> deteksi
    confidence rendah (botol terhalang/terpotong). Track baru hanya lahir dari conf tinggi.
    Asosiasi Hungarian bila scipy ada, kalau tidak greedy."""
    def __init__(self, max_dist=80.0, max_age=15, point="center", conf_high=0.35):
        self.max_dist, self.max_age, self.point = max_dist, max_age, point
        self.conf_high = conf_high
        self.tracks, self.next_id = {}, 1

    def _pt(self, d):
        cy = {"center": (d[1] + d[3]) / 2, "bottom": d[3], "top": d[1]}[self.point]
        return ((d[0] + d[2]) / 2, cy)

    def _cost(self, t, d, c, gate):
        k = t["miss"] + 1
        px, py = t["pos"][0] + t["vel"][0] * k, t["pos"][1] + t["vel"][1] * k
        dist = math.hypot(px - c[0], py - c[1])
        limit = self.max_dist * (1 + 0.5 * t["miss"]) * gate
        if dist > limit:
            return None
        h1, h2 = max(t["det"][3] - t["det"][1], 1.0), max(d[3] - d[1], 1.0)
        w1, w2 = max(t["det"][2] - t["det"][0], 1.0), max(d[2] - d[0], 1.0)
        pen = 0.25 * abs(math.log(h2 / h1)) + 0.25 * abs(math.log(w2 / w1))
        return dist / limit + pen

    def _match(self, tids, det_idx, dets, cents, gate):
        if not tids or not det_idx:
            return [], list(tids), list(det_idx)
        INF = 1e6
        cost = np.full((len(tids), len(det_idx)), INF)
        for i, tid in enumerate(tids):
            for j, di in enumerate(det_idx):
                c = self._cost(self.tracks[tid], dets[di], cents[di], gate)
                if c is not None:
                    cost[i, j] = c
        if linear_sum_assignment is not None:
            ri, ci = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(ri, ci) if cost[i, j] < INF]
        else:
            flat = sorted((cost[i, j], i, j) for i in range(len(tids))
                          for j in range(len(det_idx)) if cost[i, j] < INF)
            ui, uj, pairs = set(), set(), []
            for _, i, j in flat:
                if i in ui or j in uj:
                    continue
                ui.add(i)
                uj.add(j)
                pairs.append((i, j))
        mt = {tids[i] for i, _ in pairs}
        md = {det_idx[j] for _, j in pairs}
        return ([(tids[i], det_idx[j]) for i, j in pairs],
                [t for t in tids if t not in mt],
                [d for d in det_idx if d not in md])

    def _apply(self, tid, d, c):
        t = self.tracks[tid]
        frames = t["miss"] + 1
        t["prev"], t["pos"] = t["pos"], c
        nv = ((c[0] - t["prev"][0]) / frames, (c[1] - t["prev"][1]) / frames)
        if t["hits"] > 1:   # haluskan agar tidak berisik
            nv = (0.5 * t["vel"][0] + 0.5 * nv[0], 0.5 * t["vel"][1] + 0.5 * nv[1])
        t["vel"] = nv
        t["miss"], t["hits"], t["det"] = 0, t["hits"] + 1, d
        t["votes"][d[5]] = t["votes"].get(d[5], 0.0) + d[4]   # suara kelas (conf)

    def update(self, dets):
        cents = [self._pt(d) for d in dets]
        high = [i for i, d in enumerate(dets) if d[4] >= self.conf_high]
        low = [i for i, d in enumerate(dets) if d[4] < self.conf_high]
        m1, ut, ud = self._match(list(self.tracks), high, dets, cents, 1.0)
        m2, ut2, _ = self._match(ut, low, dets, cents, 0.7)
        active = set()
        for tid, di in m1 + m2:
            self._apply(tid, dets[di], cents[di])
            active.add(tid)
        for tid in ut2:
            self.tracks[tid]["miss"] += 1
            if self.tracks[tid]["miss"] > self.max_age:
                del self.tracks[tid]
        for di in ud:   # track baru hanya dari deteksi conf tinggi
            self.tracks[self.next_id] = dict(pos=cents[di], prev=cents[di], vel=(0.0, 0.0),
                                             miss=0, hits=1, counted=False, det=dets[di],
                                             votes={dets[di][5]: dets[di][4]})
            active.add(self.next_id)
            self.next_id += 1
        return {tid: self.tracks[tid] for tid in active}


# ============================================================ geometri & penghitung garis
def side(p, a, b):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def parse_line(text, w, h):
    v = [float(x) for x in text.split(",")]
    if len(v) != 4:
        raise SystemExit("--line harus 4 angka: x1,y1,x2,y2")
    if all(0 <= x <= 1 for x in v):
        v = [v[0] * w, v[1] * h, v[2] * w, v[3] * h]
    return (v[0], v[1]), (v[2], v[3])


def parse_roi(text, w, h):
    if not text:
        return None
    v = [float(x) for x in text.split(",")]
    if len(v) != 4:
        raise SystemExit("--roi harus 4 angka: x1,y1,x2,y2")
    if all(0 <= x <= 1 for x in v):
        v = [v[0] * w, v[1] * h, v[2] * w, v[3] * h]
    return tuple(v)


class LineCounter:
    """Hitungan berbasis sisi + hysteresis.
    - Setiap track mengingat sisi awalnya (ref). Dihitung saat sudah di seberang garis
      lebih dari `hyst` piksel -> kebal jitter, dan tidak hilang walau umur track < min_hits
      saat melintas (dihitung begitu min_hits terpenuhi).
    - Track yang lahir di seberang garis tidak pernah dihitung (ID baru setelah garis aman).
    - one_way: track yang sudah dihitung lalu kembali ke sisi awal (mis. ID-nya "dicuri"
      botol baru di belakang) dilepas, sehingga botol baru itu bisa dihitung."""
    def __init__(self, a, b, hyst=10.0, direction="any", min_hits=3, one_way=False):
        self.a, self.b, self.hyst = a, b, hyst
        self.direction, self.min_hits, self.one_way = direction, min_hits, one_way
        self.len = max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-6)
        self.n_in = self.n_out = self.releases = 0

    @property
    def total(self):
        return self.n_in + self.n_out

    def update(self, active):
        events = []
        for tid, t in active.items():
            d = side(t["pos"], self.a, self.b) / self.len   # jarak bertanda (piksel)
            if "ref" not in t:
                t["ref"] = -1 if d < 0 else 1
            on_ref_side = (d < 0) == (t["ref"] < 0)
            if t["counted"]:
                if self.one_way and abs(d) >= self.hyst and on_ref_side:
                    t["counted"] = False
                    self.releases += 1
                continue
            if t["hits"] < self.min_hits:
                continue
            if abs(d) >= self.hyst and not on_ref_side:
                going_in = t["ref"] < 0
                direction = "in" if going_in else "out"
                t["counted"] = True
                if self.direction in ("any", direction):
                    self.n_in += int(going_in)
                    self.n_out += int(not going_in)
                    events.append(dict(tid=tid, direction=direction, cx=t["pos"][0],
                                       cy=t["pos"][1], conf=t["det"][4],
                                       votes=dict(t["votes"])))
        return events


def quality_verdict(votes, ng_set, ng_weight=1.0):
    """Mode B: vonis 'notgood'/'good' dari suara kelas (jumlah conf per kelas)."""
    if not ng_set:
        return None
    ng = sum(v for c, v in votes.items() if c in ng_set) * ng_weight
    ok = sum(v for c, v in votes.items() if c not in ng_set)
    return "notgood" if ng > ok else "good"


def label_verdict(hist, min_ratio=0.0, min_frames=2):
    """Mode A: GOOD bila label terlihat di >= min_frames frame (dan >= min_ratio bila > 0) pada
    jendela riwayat track. Berbasis JUMLAH frame agar botol yang labelnya baru terlihat setelah
    masuk penuh ke layar (awalnya terpotong/terhalang) tidak salah dinilai NOTGOOD.
    None bila belum ada data."""
    if not hist:
        return None
    seen = sum(hist)
    return "good" if seen >= min_frames and seen / len(hist) >= min_ratio else "notgood"


def resolve_cls(spec, names):
    """'botol' atau '0' -> id kelas (nama dicocokkan tanpa peduli huruf besar/kecil)."""
    spec = str(spec).strip()
    if spec.lstrip("-").isdigit():
        return int(spec)
    for k, v in names.items():
        if v.lower() == spec.lower():
            return int(k)
    raise SystemExit(f"Kelas '{spec}' tidak ada di model. Kelas yang ada: {names}")


def assign_labels(active, label_dets, window, margin=0.0):
    """Catat per track (tiap frame) apakah ada label di dalam kotak botolnya.
    margin = pelebaran kotak botol (fraksi lebar/tinggi) saat memeriksa pusat label.
    Satu label hanya dimiliki satu botol: yang kotaknya memuat pusat label dan pusatnya terdekat."""
    owner = set()
    for ld in label_dets:
        lx, ly = (ld[0] + ld[2]) / 2, (ld[1] + ld[3]) / 2
        best, bd = None, None
        for tid, t in active.items():
            x1, y1, x2, y2 = t["det"][:4]
            mx, my = (x2 - x1) * margin, (y2 - y1) * margin
            if x1 - mx <= lx <= x2 + mx and y1 - my <= ly <= y2 + my:
                d = abs(lx - (x1 + x2) / 2)
                if bd is None or d < bd:
                    best, bd = tid, d
        if best is not None:
            owner.add(best)
    for tid, t in active.items():
        t.setdefault("lblh", deque(maxlen=window)).append(tid in owner)



# ============================================================ sumber video
class LiveReader:
    """Baca kamera/stream di thread terpisah; selalu simpan frame TERBARU (anti-lag)."""
    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.new = threading.Event()
        self.frame, self.ts, self.n = None, 0.0, 0
        self.ok, self.stop = True, False
        self.t0 = time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        fails = 0
        while not self.stop:
            ok, f = self.cap.read()
            if not ok:
                fails += 1
                if fails > 30:
                    self.ok = False
                    self.new.set()
                    return
                time.sleep(0.05)
                continue
            fails = 0
            with self.lock:
                self.frame, self.ts, self.n = f, time.time() - self.t0, self.n + 1
            self.new.set()

    def read(self, timeout=2.0):
        if not self.new.wait(timeout):
            return None
        self.new.clear()
        if not self.ok:
            return None
        with self.lock:
            return self.frame, self.ts, self.n


def pick_line(frame):
    """Klik 2 titik pada frame untuk menentukan garis. Mengembalikan 'x1,y1,x2,y2' (0-1)."""
    h, w = frame.shape[:2]
    scale = min(1.0, 1000.0 / w)
    disp = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame.copy()
    pts = []

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            if len(pts) >= 2:
                pts.clear()
            pts.append((x, y))

    win = "Pilih garis: klik 2 titik | Enter=OK | r=ulang | Esc=batal"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = disp.copy()
        for p in pts:
            cv2.circle(view, p, 5, (0, 0, 255), -1)
        if len(pts) == 2:
            cv2.line(view, pts[0], pts[1], (0, 0, 255), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10) and len(pts) == 2:
            break
        if k == ord("r"):
            pts.clear()
        if k == 27:
            pts.clear()
            break
    cv2.destroyWindow(win)
    if len(pts) != 2:
        return None
    dh, dw = disp.shape[:2]
    (x1, y1), (x2, y2) = pts
    return f"{x1 / dw:.4f},{y1 / dh:.4f},{x2 / dw:.4f},{y2 / dh:.4f}"


# ============================================================ MQTT (opsional)
def mqtt_payload(device_id, total, n_in, n_out, good, notgood, verdict, bottle_id,
                 rate_per_min, fps, latency_ms, timestamp=None):
    """Payload standar untuk dashboard: satu event = satu botol yang sudah divonis."""
    return {
        "device_id": device_id,
        "total_count": int(total),
        "in_count": int(n_in),
        "out_count": int(n_out),
        "good_count": int(good),
        "notgood_count": int(notgood),
        "verdict": (verdict or "UNKNOWN").upper(),
        "bottle_id": int(bottle_id),
        "rate_per_min": round(float(rate_per_min), 2),
        "fps": round(float(fps), 2),
        "latency_ms": round(float(latency_ms), 2),
        "timestamp": timestamp or datetime.now(WIB).isoformat(timespec="seconds"),
    }


class Mqtt:
    """Publisher MQTT non-blocking + auto-reconnect.

    connect_async()/loop_start() membuat percobaan koneksi (dan reconnect) berjalan di thread
    paho, jadi loop kamera tidak pernah menunggu broker. Payload masuk antrean kecil; saat
    koneksi pulih antrean dikirim ulang tanpa menghentikan pipeline.
    """
    def __init__(self, broker, port, topic, device_id, print_payload=False):
        self.client, self.topic, self.device_id = None, topic, device_id
        self.print_payload = print_payload
        self.connected = False
        self._closed = False
        self._queue = queue.Queue(maxsize=200)
        if not broker:
            print("[info] MQTT nonaktif (broker kosong)")
            return
        try:
            import paho.mqtt.client as mqtt
            try:
                c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            except AttributeError:   # paho 1.x
                c = mqtt.Client()
            c.on_connect = self._on_connect
            c.on_disconnect = self._on_disconnect
            try:
                c.reconnect_delay_set(min_delay=1, max_delay=30)
            except Exception:
                pass
            c.connect_async(broker, port, keepalive=60)
            c.loop_start()
            self.client = c
            threading.Thread(target=self._worker, name="mqtt-publisher", daemon=True).start()
            print(f"[mqtt] auto-connect {broker}:{port} topik '{topic}' (non-blocking)")
        except Exception as e:
            print(f"[warn] MQTT nonaktif: {e}")

    @staticmethod
    def _rc_value(reason_code):
        return getattr(reason_code, "value", reason_code)

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        try:
            ok = int(self._rc_value(reason_code)) == 0
        except Exception:
            ok = not getattr(reason_code, "is_failure", False)
        if ok:
            self.connected = True
            print(f"[mqtt] terhubung, topik '{self.topic}'")
        else:
            self.connected = False
            print(f"[warn] MQTT ditolak broker: {reason_code}")

    def _on_disconnect(self, client, userdata, *args):
        was_connected = self.connected
        self.connected = False
        if was_connected:
            print("[warn] MQTT terputus; mencoba menyambung ulang di background...")

    def _worker(self):
        while not self._closed:
            try:
                payload = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            # Tunggu koneksi tanpa menahan loop utama; reconnect ditangani paho.
            while not self._closed and not self.connected:
                time.sleep(0.2)
            if self._closed:
                break
            try:
                self.client.publish(self.topic, json.dumps(payload, ensure_ascii=False), qos=1)
            except Exception as e:
                print(f"[warn] publish MQTT gagal: {e}")

    def publish(self, payload):
        if self.print_payload:
            print(f"[mqtt] payload: {json.dumps(payload, ensure_ascii=False)}")
        if self.client is None:
            return
        try:
            self._queue.put_nowait(payload)
        except queue.Full:   # broker lama mati: buang payload tertua, jaga memori tetap kecil
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(payload)
            except Exception:
                pass

    def close(self):
        # beri kesempatan singkat mengirim antrean terakhir bila broker sedang terhubung
        deadline = time.time() + 1.5
        while self.connected and not self._queue.empty() and time.time() < deadline:
            time.sleep(0.05)
        self._closed = True
        if self.client is not None:
            try:
                self.client.loop_stop()
                self.client.disconnect()
            except Exception:
                pass


# ============================================================ CLI
def parse_args(argv=None):
    # Baca --config lebih dulu agar nilai file menjadi default argumen lain.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(Path(__file__).with_name(CONFIG_NAME)))
    known, _ = pre.parse_known_args(argv)
    cfg = load_config(known.config)

    ap = argparse.ArgumentParser(description="Penghitung objek melewati garis (OpenVINO)")
    ap.add_argument("--config", default=known.config,
                    help=f"file konfigurasi default (bawaan: {CONFIG_NAME})")
    ap.add_argument("--model", required=True, help="folder *_openvino_model atau file .xml")
    ap.add_argument("--source", required=True, help="path video | 0 (webcam) | URL stream")
    ap.add_argument("--device", default="AUTO", help="AUTO / GPU / CPU / NPU")
    ap.add_argument("--conf", type=float, default=0.35, help="conf deteksi 'tinggi'")
    ap.add_argument("--conf-low", type=float, default=0.15,
                    help="conf deteksi 'rendah' untuk tahap-2 tracker (0 = nonaktif)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--classes", type=int, nargs="*")
    ap.add_argument("--line", default=cfg["line"],
                    help="x1,y1,x2,y2 (0-1 atau piksel); default dari vision_config.json")
    ap.add_argument("--pick-line", action="store_true", help="pilih garis dengan klik mouse")
    ap.add_argument("--direction", choices=["any", "in", "out"], default=cfg["direction"],
                    help="arah hitung; default dari vision_config.json")
    ap.add_argument("--one-way", action="store_true",
                    help="konveyor satu arah: lepas ID yang kembali ke sisi awal setelah dihitung")
    ap.add_argument("--hyst", type=float, default=10.0, help="zona mati di sekitar garis (px)")
    ap.add_argument("--roi", help="x1,y1,x2,y2; hanya deteksi dengan pusat di dalam ROI")
    ap.add_argument("--min-box-h", type=float, default=0, help="abaikan box lebih pendek (px)")
    ap.add_argument("--max-box-w", type=float, default=0, help="abaikan box lebih lebar (px)")
    ap.add_argument("--max-box-h", type=float, default=0, help="abaikan box lebih tinggi (px)")
    ap.add_argument("--max-dist", type=float, default=80.0)
    ap.add_argument("--max-age", type=int, default=15)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--ref-point", choices=["center", "bottom", "top"], default="center")
    ap.add_argument("--merge-x", type=float, default=0.4,
                    help="gabung box overlap horizontal >= nilai ini (0 = nonaktif)")
    ap.add_argument("--merge-ratio", type=float, default=1.4)
    ap.add_argument("--merge-gap", type=float, default=0.0)
    ap.add_argument("--imgsz", type=int, help="reshape model ke NxN (model harus dinamis)")
    ap.add_argument("--num-requests", type=int, default=2)
    ap.add_argument("--perf-hint", choices=["LATENCY", "THROUGHPUT"], default="LATENCY")
    ap.add_argument("--cache-dir", default="ov_cache", help="cache kompilasi (kosong = off)")
    ap.add_argument("--cam-width", type=int, default=640)
    ap.add_argument("--cam-height", type=int, default=480)
    ap.add_argument("--cam-fps", type=int, default=30)
    ap.add_argument("--no-cam-tuning", action="store_true")
    ap.add_argument("--out-dir", default="outputs", help="folder induk sesi")
    ap.add_argument("--save", action="store_true", help="simpan video beranotasi")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="berhenti setelah N frame (0 = tanpa batas; berguna untuk uji singkat)")
    ap.add_argument("--mqtt-broker", default=cfg["mqtt_broker"],
                    help="broker MQTT (default dari vision_config.json; '' = nonaktif)")
    ap.add_argument("--mqtt-port", type=int, default=int(cfg["mqtt_port"]))
    ap.add_argument("--mqtt-topic", default=cfg["mqtt_topic"])
    ap.add_argument("--device-id", default="cam_01")
    ap.add_argument("--mqtt-print-payload", action="store_true",
                    help="cetak payload JSON ke konsol (untuk uji/audit tanpa broker)")
    ap.add_argument("--no-notgood-snapshot", action="store_true",
                    help="matikan penyimpanan foto otomatis botol NOTGOOD (default: aktif)")
    ap.add_argument("--bottle-class", help="[mode label] kelas botol (nama/id)")
    ap.add_argument("--label-class", help="[mode label] kelas label (nama/id)")
    ap.add_argument("--label-min-frames", type=int, default=2,
                    help="[mode label] minimal jumlah frame berlabel agar GOOD")
    ap.add_argument("--label-ratio", type=float, default=0.0,
                    help="[mode label] (opsional) minimal porsi frame berlabel; 0 = tidak dipakai")
    ap.add_argument("--label-margin", type=float, default=0.08,
                    help="[mode label] pelebaran kotak botol saat memeriksa letak label (fraksi)")
    ap.add_argument("--verdict-delay", type=int, default=int(cfg["verdict_delay"]),
                    help="[mode kualitas] tunda vonis N frame setelah menyeberang garis "
                         "(default dari vision_config.json; 0 = langsung)")
    ap.add_argument("--label-window", type=int, default=30,
                    help="[mode label] jumlah frame terakhir yang dinilai")
    ap.add_argument("--label-conf", type=float, default=0.3,
                    help="[mode label] conf minimal deteksi label")
    ap.add_argument("--ng-classes", type=int, nargs="*", default=[],
                    help="[mode kelas] id kelas NOTGOOD")
    ap.add_argument("--ng-names", nargs="*", default=[],
                    help="[mode kelas] nama kelas NOTGOOD, mis. notgood")
    ap.add_argument("--ng-weight", type=float, default=1.0,
                    help="[mode kelas] pengali suara NOTGOOD (>1 = lebih sensitif)")
    args = ap.parse_args(argv)
    args.config_path = known.config
    args.config_data = cfg
    return args


# ============================================================ main
def main():
    args = parse_args()
    cfg_file = Path(args.config_path)
    print(f"[info] config: {cfg_file} {'(ditemukan)' if cfg_file.exists() else '(tidak ada, memakai default)'}")
    print(f"[info] default operasional: line={args.line} direction={args.direction} "
          f"verdict_delay={args.verdict_delay} mqtt={args.mqtt_broker}:{args.mqtt_port}/{args.mqtt_topic}")
    try:
        cv2.ocl.setUseOpenCL(False)   # jangan rebutan iGPU dengan OpenVINO
    except Exception:
        pass

    conf_min = min(args.conf, args.conf_low) if args.conf_low > 0 else args.conf
    det = AsyncDetector(args.model, args.device, conf_min, args.iou, args.classes, args.imgsz,
                        args.num_requests, args.perf_hint, args.cache_dir or None)

    print(f"[info] kelas model: {det.names or '(tidak ada metadata)'}")
    ng_set = set(args.ng_classes or [])
    for nm in args.ng_names or []:
        ng_set.add(resolve_cls(nm, det.names))
    label_mode = args.label_class is not None or args.bottle_class is not None
    bottle_cls = label_cls = None
    if label_mode:
        if args.label_class is None or args.bottle_class is None:
            raise SystemExit("Mode label butuh --bottle-class DAN --label-class")
        if ng_set:
            raise SystemExit("Pilih satu: mode label (--label-class) ATAU mode kelas (--ng-*)")
        bottle_cls = resolve_cls(args.bottle_class, det.names)
        label_cls = resolve_cls(args.label_class, det.names)
        print(f"[info] mode LABEL | botol=id {bottle_cls} | label=id {label_cls} | "
              f"GOOD bila label terlihat >= {args.label_min_frames} frame dalam {args.label_window} frame terakhir"
              f"{f' (rasio >= {args.label_ratio:.0%})' if args.label_ratio > 0 else ''}")
    elif ng_set:
        print(f"[info] mode KELAS | kelas NOTGOOD = {sorted(ng_set)} | bobot = {args.ng_weight}")
    quality_on = label_mode or bool(ng_set)

    def track_verdict(t):
        if label_mode:
            return label_verdict(t.get("lblh"), args.label_ratio, args.label_min_frames)
        return quality_verdict(t["votes"], ng_set, args.ng_weight)

    # ---- sumber
    is_usb = args.source.isdigit()
    is_stream = args.source.lower().startswith(("http://", "https://", "rtsp://", "rtmp://", "udp://"))
    is_live = is_usb or is_stream
    if is_usb:
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(args.source), backend)
    elif is_stream:
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")
        cap = cv2.VideoCapture(args.source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Tidak bisa membuka sumber: {args.source}")
    if is_live and not args.no_cam_tuning:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if is_usb:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)
            cap.set(cv2.CAP_PROP_FPS, args.cam_fps)

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    f0 = None
    for _ in range(5 if is_live else 1):   # kamera butuh beberapa frame untuk "bangun"
        ok0, f0 = cap.read()
        if ok0:
            break
    if f0 is not None and ok0:
        H, W = f0.shape[:2]
        if not is_live:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    W, H = W or 640, H or 480
    fps_src = cap.get(cv2.CAP_PROP_FPS) or float(args.cam_fps)
    print(f"[info] sumber {args.source} | {W}x{H}")

    line_text = args.line
    if args.pick_line:
        if f0 is None or not ok0:
            raise SystemExit("Tidak ada frame untuk memilih garis.")
        picked = pick_line(f0)
        if picked:
            line_text = picked
            print(f"[info] garis dipilih -> pakai: --line {picked}")
        else:
            print("[info] pemilihan garis dibatalkan; pakai --line bawaan")
    a, b = parse_line(line_text, W, H)
    roi = parse_roi(args.roi, W, H)

    tracker = Tracker(args.max_dist, args.max_age, args.ref_point, args.conf)
    counter = LineCounter(a, b, args.hyst, args.direction, args.min_hits, args.one_way)
    save_ng = not args.no_notgood_snapshot
    mqtt = Mqtt(args.mqtt_broker, args.mqtt_port, args.mqtt_topic, args.device_id,
                print_payload=args.mqtt_print_payload)

    # ---- sesi / output
    started = datetime.now(WIB)
    session = Path(args.out_dir) / f"run_{started.strftime('%Y%m%d_%H%M%S')}"
    session.mkdir(parents=True, exist_ok=True)
    ev_file = open(session / "events.csv", "w", newline="", encoding="utf-8")
    ev_log = csv.writer(ev_file)
    ev_log.writerow(["timestamp_iso", "waktu_video_detik", "frame", "id", "arah", "total",
                     "cx", "cy", "conf", "fps", "kelas"])
    writer = None
    draw = args.show or args.save
    if args.save:
        wfps = fps_src if not is_live else float(args.cam_fps)
        writer = cv2.VideoWriter(str(session / "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), wfps, (W, H))
    print(f"[info] sesi: {session}")

    per_minute = {}
    qc = {"good": 0, "notgood": 0}
    st = dict(fps=0.0, lat=0.0, t_prev=time.perf_counter(), processed=0, snaps=0,
              ng_snaps=0, last_save=time.time(), min_fps=1e9, max_fps=0.0)
    rate_times = deque()          # waktu (wall) botol-botol yang baru lewat, untuk laju 60 detik
    t_start = time.time()

    def current_rate():
        """Laju produksi saat ini: jumlah botol dalam 60 detik terakhir (per menit)."""
        now = time.time()
        while rate_times and now - rate_times[0] > 60.0:
            rate_times.popleft()
        span = min(60.0, max(now - t_start, 1.0))
        return len(rate_times) * 60.0 / span

    def save_state(final=False):
        data = dict(total=counter.total, in_count=counter.n_in, out_count=counter.n_out,
                    good=qc["good"], notgood=qc["notgood"],
                    rate_per_min=round(current_rate(), 2),
                    frames=st["processed"], updated=datetime.now(WIB).isoformat(timespec="seconds"),
                    mqtt_connected=bool(mqtt.connected), final=final)
        try:
            (session / "state.json").write_text(json.dumps(data), encoding="utf-8")
        except Exception:
            pass

    def render(f_disp, final=False):
        fw = f_disp.shape[1]
        txt = (f"TOTAL:{counter.total} in:{counter.n_in} out:{counter.n_out} "
               f"FPS:{st['fps']:.1f} lat:{st['lat']:.0f}ms")
        if quality_on:
            txt += f" GOOD:{qc['good']} NOTGOOD:{qc['notgood']}"
        cv2.rectangle(f_disp, (0, 0), (fw, 30), (255, 255, 255), -1)
        cv2.putText(f_disp, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2,
                    cv2.LINE_AA)
        if writer is not None:
            writer.write(f_disp)
        if args.show and not final:
            h_d, w_d = f_disp.shape[:2]
            small = (cv2.resize(f_disp, (1000, int(h_d * 1000 / w_d))) if w_d > 1000 else f_disp)
            cv2.imshow("Hitung botol (q = berhenti, s = snapshot)", small)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("s"):
                st["snaps"] += 1
                p = session / f"snap_{st['snaps']:03d}.jpg"
                cv2.imwrite(str(p), f_disp)
                print(f"[snap] {p.name}")
            if k in (ord("q"), 27):
                raise KeyboardInterrupt

    held = []   # vonis yang ditunda (--verdict-delay)

    def save_notgood_snapshot(base, t, frame):
        """Simpan frame + bounding box + ID botol ke <sesi>/notgood_snapshots/."""
        src = frame if frame is not None else base.get("frame")
        if src is None:
            return None
        ev = base["ev"]
        img = src.copy()
        H, W = img.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in t["det"][:4]]
        x1, x2 = max(0, min(x1, W - 1)), max(0, min(x2, W - 1))
        y1, y2 = max(0, min(y1, H - 1)), max(0, min(y2, H - 1))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        label = f"#{ev['tid']} NOTGOOD conf={ev['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 8, y1 - 8)
        cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), (0, 0, 255), -1)
        cv2.putText(img, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"NOTGOOD  ID {ev['tid']}  {base['wall']}", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        st["ng_snaps"] += 1
        folder = session / "notgood_snapshots"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(WIB).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        p = folder / f"ng_{st['ng_snaps']:04d}_id{ev['tid']}_{stamp}.jpg"
        try:
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"[ng] snapshot: {p}")
            return p
        except Exception as e:
            print(f"[warn] gagal simpan snapshot NOTGOOD: {e}")
            return None

    def finalize(base, t, frame=None):
        """Tetapkan vonis, simpan bukti NG, catat events.csv, publikasikan MQTT."""
        ev = base["ev"]
        verdict = track_verdict(t) if quality_on else None
        if verdict:
            qc[verdict] += 1
        ev_log.writerow([base["wall"], round(base["ts"], 2), base["fno"], ev["tid"],
                         ev["direction"], base["total"], round(ev["cx"], 1), round(ev["cy"], 1),
                         round(ev["conf"], 3), round(base["fps"], 1), verdict or "-"])
        ev_file.flush()
        if save_ng and verdict == "notgood":
            save_notgood_snapshot(base, t, frame)
        payload = mqtt_payload(
            args.device_id, base["total"], base["n_in"], base["n_out"],
            qc["good"], qc["notgood"], verdict, ev["tid"],
            current_rate(), st["fps"], st["lat"], timestamp=base["wall"])
        mqtt.publish(payload)

    def flush_pending():
        for p in held:
            finalize(p["base"], p["t"], None)
        held.clear()

    def handle(frame, dets, fno, ts, lat_ms, final=False):
        label_dets = []
        if label_mode:   # label hanya bukti; hanya botol yang difilter/digabung/dilacak/dihitung
            label_dets = [d for d in dets if d[5] == label_cls and d[4] >= args.label_conf]
            dets = [d for d in dets if d[5] == bottle_cls]
        dets = filter_dets(dets, roi, args.min_box_h, args.max_box_w, args.max_box_h)
        dets = merge_x_overlap(dets, args.merge_x, args.merge_ratio, args.merge_gap)
        active = tracker.update(dets)
        if label_mode:
            assign_labels(active, label_dets, args.label_window, args.label_margin)
        for ev in counter.update(active):
            m = int(ts // 60)
            per_minute[m] = per_minute.get(m, 0) + 1
            rate_times.append(time.time())
            base = dict(wall=datetime.now(WIB).isoformat(timespec="milliseconds"),
                        ts=ts, fno=fno, ev=ev, total=counter.total, n_in=counter.n_in,
                        n_out=counter.n_out, fps=st["fps"])
            t_ev = active[ev["tid"]]
            if quality_on and args.verdict_delay > 0:
                # simpan frame saat melintas sebagai cadangan bila sesi berakhir sebelum vonis jatuh tempo
                base["frame"] = frame.copy() if save_ng else None
                held.append(dict(due=fno + args.verdict_delay, base=base, t=t_ev))
            else:
                finalize(base, t_ev, frame)
        if held:   # vonis tertunda yang sudah jatuh tempo
            for p in [p for p in held if fno >= p["due"]]:
                held.remove(p)
                finalize(p["base"], p["t"], frame)

        now = time.perf_counter()
        inst = 1.0 / max(now - st["t_prev"], 1e-6)
        st["t_prev"] = now
        st["fps"] = inst if st["processed"] == 0 else 0.9 * st["fps"] + 0.1 * inst
        st["lat"] = lat_ms if st["processed"] == 0 else 0.9 * st["lat"] + 0.1 * lat_ms
        if st["processed"] > 30:
            st["min_fps"], st["max_fps"] = min(st["min_fps"], inst), max(st["max_fps"], inst)
        st["processed"] += 1
        if time.time() - st["last_save"] > 5:
            save_state()
            st["last_save"] = time.time()

        if draw:
            for tid, t in active.items():
                x1, y1, x2, y2, cf, cl = t["det"]
                color = (0, 200, 0) if t["counted"] else (255, 160, 0)
                is_ng = quality_on and track_verdict(t) == "notgood"
                if is_ng:
                    color = (0, 0, 255)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(frame, f"#{tid} {det.names.get(cl, cl)} {cf:.2f}" + (" NOTGOOD" if is_ng else ""),
                            (int(x1), max(15, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            color, 1, cv2.LINE_AA)
            for ld in label_dets:   # kotak tipis kuning = label terdeteksi
                cv2.rectangle(frame, (int(ld[0]), int(ld[1])), (int(ld[2]), int(ld[3])),
                              (0, 220, 255), 1)
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 0, 255), 2)
            if roi is not None:
                cv2.rectangle(frame, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])),
                              (255, 255, 0), 1)
            render(frame, final)

    # ---- loop utama
    pending, order = {}, []

    def drain(final=False):
        while order:
            fid = order[0]
            res = det.try_get(fid)
            if res is None:
                break
            order.pop(0)
            frame, ts, t_sub = pending.pop(fid)
            handle(frame, res, fid, ts, (time.perf_counter() - t_sub) * 1000.0, final)

    reader = LiveReader(cap) if is_live else None
    next_id = 0
    try:
        while True:
            if args.max_frames and next_id >= args.max_frames:
                break
            if reader is not None:
                item = reader.read()
                if item is None:
                    if not reader.ok:
                        break
                    continue
                frame, ts, _ = item
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            det.submit(next_id, frame)
            pending[next_id] = (frame, ts, time.perf_counter())
            order.append(next_id)
            next_id += 1
            drain()
    except KeyboardInterrupt:
        pass
    finally:
        if reader is not None:
            reader.stop = True
        try:
            det.wait_all()
            drain(final=True)
        except Exception as e:
            print(f"[warn] drain akhir: {e}")
        flush_pending()
        cap.release()
        if writer:
            writer.release()
        ev_file.close()
        save_state(final=True)
        mqtt.close()
        cv2.destroyAllWindows()

    # ---- ringkasan
    elapsed = time.time() - t_start
    n_min = int(elapsed // 60) + (1 if elapsed % 60 > 0 else 0)
    lines = [
        "=== RINGKASAN SESI ===",
        f"Mulai        : {started.isoformat(timespec='seconds')}",
        f"Durasi       : {elapsed:.1f} detik ({elapsed / 60:.2f} menit)",
        f"Sumber       : {args.source} ({W}x{H})",
        f"Model        : {args.model}",
        f"Device       : {det.exec_device} | preproc-in-model={det.ov_preproc}",
        f"Garis        : {a} -> {b} | hyst={args.hyst} | one-way={args.one_way} | arah={args.direction}",
        f"conf/conf-low: {args.conf}/{args.conf_low} | min-hits={args.min_hits} | merge-x={args.merge_x}",
        f"Frame        : {st['processed']}",
        f"FPS rata2    : {st['processed'] / elapsed:.1f}" if elapsed > 0 else "FPS rata2    : -",
        f"FPS min/max  : {0 if st['min_fps'] > 1e8 else st['min_fps']:.1f} / {st['max_fps']:.1f}",
        f"Latensi rata2: {st['lat']:.0f} ms",
        "",
        f"TOTAL        : {counter.total} (masuk {counter.n_in}, keluar {counter.n_out})",
        f"ID dilepas   : {counter.releases}",
        (f"Kualitas     : GOOD {qc['good']} | NOTGOOD {qc['notgood']} "
         f"({'mode label' if label_mode else 'mode kelas ' + str(sorted(ng_set))})"
         if quality_on else "Kualitas     : nonaktif"),
        (f"Bukti NG     : {st['ng_snaps']} foto -> {session / 'notgood_snapshots'}"
         if save_ng else "Bukti NG     : nonaktif"),
        f"Laju         : {counter.total / (elapsed / 60):.1f} /menit" if elapsed > 0 else "",
        "",
        "--- Per menit ---",
        *[f"  menit ke-{m + 1}: {per_minute.get(m, 0)}" for m in range(n_min)],
    ]
    (session / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nFolder sesi: {session}")


if __name__ == "__main__":
    main()