#!/usr/bin/env python3
"""live_intel.py - Live counting botol untuk CPU Intel + OpenVINO.

Salinan logika live_ryzen_onnx.py dengan default backend OpenVINO
(best_openvino_model). Backend pytorch (best.pt) dan onnx (best.onnx)
tetap tersedia sebagai alternatif.
"""

import argparse
import csv
import ctypes
import json
import platform
import sys
import time
from collections import deque
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mss
import numpy as np
from ultralytics import YOLO

# ===================== PATH (pathlib) =====================
BASE = Path(__file__).resolve().parent
MODEL_OPENVINO = BASE / "best_openvino_model"
MODEL_PYTORCH = BASE / "best.pt"
MODEL_ONNX = BASE / "best.onnx"
TRACKER_PATH = BASE / "bytetrack_ryzen.yaml"

# ===================== KONFIGURASI DEFAULT =====================
CONF_THRESHOLD_DEFAULT = 0.35
IOU_THRESHOLD_DEFAULT = 0.45
CLASSES = [0]
IMGSZ_DEFAULT = 640
BACKEND_DEFAULT = "openvino"
BACKEND_CHOICES = ["openvino", "pytorch", "onnx"]
LINE_X_DEFAULT = 480

PROC_WIDTH = 640
PROC_HEIGHT = 360

WINDOW_TITLE_DEFAULT = "BotolCam"
PREVIEW_NAME = "Live Counting - Intel Optimized"

HANDOFF_LEFT_MARGIN = 80
HANDOFF_RIGHT_MARGIN = 80
IGNORED_RIGHT_MARGIN = 125
HANDOFF_LOOKBACK = 5
HANDOFF_VERT_TOL = 60

# One-Way Conveyor Lock: deteksi ID yang "dicuri" botol baru di belakang.
ONE_WAY_BACK_JUMP_PX = 60      # centroid_x turun > 60 px dari max_x (hanya lompatan nyata)
ONE_WAY_LEFT_OF_LINE_PX = 25   # atau centroid_x < line_x - 25 (dekat garis)

# One-Way Conveyor Lock: setiap track menyimpan max_x (centroid_x paling kanan).
# Jika track_id sudah counted (hijau) dan mengalami:
#   - centroid_x < max_x - 35 (mundur 35px dari posisi kanan terluas), atau
#   - centroid_x < line_x - 20 (terkunci kiri dari garis)
# ...status hitung dilepas (kembali merah) dan bisa dihitung ulang saat melintasi line_x.
# Syarat "botol lama sudah lewat line_x + 30 px" Dihapus: estafet ID di konveyor
# cepat sekarang langsung terdeteksi tanpa guard additional.
ROI_MAX_CENTROID_Y = 255
MAX_BOX_W = 175
MAX_BOX_H = 275

FPS_WINDOW = 30

MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "vision/botol/count"

LINE_COLOR = (0, 255, 255)
BOX_COLOR_COUNTED = (0, 255, 0)
BOX_COLOR_UNCOUNTED = (255, 0, 0)
TEXT_COLOR = (0, 255, 255)
TEXT_BG = (0, 0, 0)

OUTPUTS_DIR = BASE / "outputs"
RECORD_FPS = 15.0
EVENT_HEADER = [
    "timestamp_iso", "elapsed_sec", "frame_idx", "jenis",
    "track_id", "cx", "cy", "conf", "fps_saat_ini",
]


# ===================== WIN32 HELPERS =====================
user32 = ctypes.windll.user32
user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
user32.FindWindowW.restype = wintypes.HWND
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetClientRect.restype = wintypes.BOOL
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.ClientToScreen.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.SetWindowPos.argtypes = [
    wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, wintypes.UINT,
]
user32.SetWindowPos.restype = wintypes.BOOL

gdi32 = ctypes.windll.gdi32
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL

SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_SHOWWINDOW = 0x0040


def enable_dpi_awareness():
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def get_client_region(title):
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return None, None
    if user32.IsIconic(hwnd):
        return None, None
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None, None
    width = int(rect.right - rect.left)
    height = int(rect.bottom - rect.top)
    if width <= 0 or height <= 0:
        return None, None
    point = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(point)):
        return None, None
    return {
        "left": int(point.x),
        "top": int(point.y),
        "width": width,
        "height": height,
    }, hwnd


def move_window(hwnd, x=0, y=0):
    if not hwnd:
        return False
    return bool(user32.SetWindowPos(
        hwnd, None, int(x), int(y), 0, 0,
        SWP_NOSIZE | SWP_NOZORDER | SWP_SHOWWINDOW,
    ))


# ===================== UTILITAS MODEL =====================
def get_cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        try:
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if name:
                return " ".join(str(name).split())
        finally:
            winreg.CloseKey(key)
    except Exception:
        pass
    return platform.processor() or platform.machine() or "CPU"


def resolve_model_path(raw):
    """Ubah argumen --model menjadi Path absolut.

    Path relatif dicari dari current working directory lebih dulu, lalu dari
    folder skrip ini (BASE), agar aman dijalankan dari root repo maupun
    langsung dari folder benchmark_ai.
    """
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    cwd_path = Path.cwd() / p
    if cwd_path.exists():
        return cwd_path.resolve()
    return (BASE / p).resolve()


def detect_backend_from_path(path):
    """Deteksi backend dari file/folder model.

    .pt -> pytorch, .onnx -> onnx, folder/file OpenVINO (.xml/.bin atau nama
    mengandung 'openvino') -> openvino. Selain itu None.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pt":
        return "pytorch"
    if suffix == ".onnx":
        return "onnx"
    if suffix in (".xml", ".bin"):
        return "openvino"
    name = p.name.lower()
    if p.is_dir():
        if "openvino" in name or any(p.glob("*.xml")):
            return "openvino"
    elif "openvino" in name:
        return "openvino"
    return None


def read_model_metadata(model_path):
    """Baca ``task`` dan ``imgsz`` dari ``metadata.yaml`` folder model.

    Hanya berlaku untuk model berbentuk folder (OpenVINO). Folder tanpa
    metadata dianggap model deteksi (``task="detect"``). Untuk model file
    (``.pt`` / ``.onnx``) kembalikan ``None`` agar Ultralytics mendeteksi
    sendiri jenis task-nya.
    """
    p = Path(model_path)
    meta = {"task": None, "imgsz": None}
    if not p.is_dir():
        return meta

    meta["task"] = "detect"
    meta_path = p / "metadata.yaml"
    if not meta_path.is_file():
        return meta

    try:
        import yaml
        data = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        print(f"[!] Gagal membaca {meta_path}: {exc}")
        return meta

    task = data.get("task")
    if task:
        meta["task"] = str(task)

    imgsz = data.get("imgsz")
    if isinstance(imgsz, (list, tuple)) and imgsz:
        imgsz = imgsz[0]
    try:
        if imgsz is not None:
            meta["imgsz"] = int(imgsz)
    except (TypeError, ValueError):
        pass

    return meta


def load_model(backend, model_arg=None):
    if model_arg:
        model_path = resolve_model_path(model_arg)
        if not model_path.exists():
            print(f"[!] Model tidak ditemukan: {model_path}")
            return None, None, None, None, None, None
        device = None if backend == "openvino" else "cpu"
        meta = read_model_metadata(model_path)
        return (str(model_path), device, f"CPU - {get_cpu_name()}",
                model_path.name, meta["task"], meta["imgsz"])
    if backend == "pytorch":
        if not MODEL_PYTORCH.is_file():
            print(f"[!] Model PyTorch tidak ditemukan: {MODEL_PYTORCH}")
            return None, None, None, None, None, None
        return (str(MODEL_PYTORCH), "cpu", f"CPU - {get_cpu_name()}",
                MODEL_PYTORCH.name, None, None)
    elif backend == "onnx":
        if not MODEL_ONNX.is_file():
            print(f"[!] Model ONNX tidak ditemukan: {MODEL_ONNX}")
            print("[!] Pastikan file best.onnx ada di folder yang sama dengan skrip ini.")
            return None, None, None, None, None, None
        return (str(MODEL_ONNX), "cpu", f"CPU - {get_cpu_name()}",
                MODEL_ONNX.name, None, None)
    else:
        if not MODEL_OPENVINO.is_dir():
            print(f"[!] Model OpenVINO tidak ditemukan: {MODEL_OPENVINO}")
            print("[!] Folder 'best_openvino_model' belum ada. Jalankan perintah "
                  "berikut di folder ini:")
            print("    yolo export model=best.pt format=openvino imgsz=640 half=True")
            return None, None, None, None, None, None
        meta = read_model_metadata(MODEL_OPENVINO)
        return (str(MODEL_OPENVINO), None, f"CPU - {get_cpu_name()}",
                MODEL_OPENVINO.name, meta["task"], meta["imgsz"])


def warmup_model(model_path, imgsz, conf, device=None, task=None, iterations=3):
    """Warm-up 3x dummy via model.track(persist=False), lalu kembalikan model.

    Model dimuat SEKALI di sini agar loop utama tidak membuat YOLO baru tiap
    frame (sumber utama penurunan FPS pada versi sebelumnya). ``task`` diambil
    dari metadata model OpenVINO agar model segmentasi tidak salah dimuat.
    """
    dummy = np.zeros((PROC_HEIGHT, PROC_WIDTH, 3), dtype=np.uint8)
    yolo_kwargs = {}
    if task:
        yolo_kwargs["task"] = task
    model = YOLO(model_path, **yolo_kwargs)
    warmup_kwargs = dict(
        tracker=str(TRACKER_PATH),
        persist=False,
        conf=conf,
        iou=IOU_THRESHOLD_DEFAULT,
        classes=CLASSES,
        imgsz=imgsz,
        verbose=False,
    )
    if device is not None:
        warmup_kwargs["device"] = device
    for _ in range(iterations):
        model.track(dummy, **warmup_kwargs)
    print("[INIT] Warm-up model selesai (3x dummy 640x360, persist=False)")
    return model


# ===================== LOGIKA COUNTING & ANTI-RESET ID =====================

# History pencatatan per track_id (dimensi 1: centroid_x). digunakan untuk
# mencegah reset berlebihan dan membersihkan riwayat saat ID dilepasan.
track_history: dict[int, list[float]] = {}

def check_anti_id_stealing(track_id, centroid_x, prev_centroid_x,
                           max_centroid_x, counted_ids, line_x):
    """One-Way Conveyor Lock: lepaskan ID yang dicuri botol baru di belakang.

    HANYA mereset status ``counted`` jika terjadi **lompatan mundur nyata
    yang signifikan**: ``centroid_x < max_x - 60`` **MAKA** ``centroid_x <
    line_x - 25``. Kondisi AND ini mencegah reset pada pergeseran kecil atau
    saat objek terus bergerak maju dengan noise sedikit.

    Setiap kali status dihapus (kembali ke belum dihitung / merah), riwayat
    posisi lengkap dibersihkan dan ``max_centroid_x`` direset sehingga botol
    baru harus melintasi ``line_x = 480`` dari kiri ke kanan dengan sendirinya.
    """
    if track_id not in counted_ids:
        return False

    max_x = max_centroid_x.get(track_id)
    if max_x is None:
        max_x = prev_centroid_x.get(track_id)
    if max_x is None:
        return False

    # Lompatan mundur signifikan harus MEMENUHI KETUAU keduanya:
    # 1) centroid_x turun setidaknya 60 px dari max_x pernah tercapai, AND
    # 2) centroid_x berada di kiri garis minimal 25 px (dekat line_x).
    #    Gunakan AND (bukan OR) sehingga pergerakan maju murni tidak memicu reset.
    backward_jump_significant = (centroid_x < max_x - ONE_WAY_BACK_JUMP_PX
                                  and centroid_x < line_x - ONE_WAY_LEFT_OF_LINE_PX)

    if backward_jump_significant:
        # Bersihkan riwayat posisi lama sepenuhnya
        if track_id in track_history:
            track_history[track_id].clear()
        else:
            track_history[track_id] = []

        counted_ids.discard(track_id)
        print(f"[ID-RESET] Track ID {track_id} menunjukkan lompat mundur nyata "
              f"(max_x={max_x:.1f} -> cx={centroid_x:.1f}) -> reset status hitung")
        # Reset riwayat dan max_centroid_x sehingga botol baru mulai dari nol
        track_history[track_id] = [centroid_x]
        max_centroid_x[track_id] = centroid_x
        # previous centroid juga di-reset agar frame berikutnya bisa mulai baseline
        prev_centroid_x[track_id] = centroid_x
        return True
    return False


def find_handoff_candidate(track_id, centroid_x, centroid_y, frame_idx,
                           line_x, uncounted_last_pos):
    best_id = None
    best_key = None
    for other_id, (last_x, last_y, last_frame) in uncounted_last_pos.items():
        if other_id == track_id:
            continue
        age = frame_idx - last_frame
        if age < 0 or age > HANDOFF_LOOKBACK:
            continue
        if not (line_x - HANDOFF_LEFT_MARGIN <= last_x < line_x):
            continue
        dy = abs(centroid_y - last_y)
        if dy >= HANDOFF_VERT_TOL:
            continue
        key = (age, dy)
        if best_key is None or key < best_key:
            best_key = key
            best_id = other_id
    return best_id


# ===================== MQTT =====================
def setup_mqtt(args):
    use_mqtt = not args.no_mqtt
    if not use_mqtt:
        print("[MQTT] Dinonaktifkan (--no-mqtt).")
        return None
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        print("[!] paho-mqtt belum terinstall.")
        return None
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        client.loop_start()
        print(f"[MQTT] Client siap, topik '{MQTT_TOPIC}' (qos=1)")
        return client
    except Exception as e:
        print(f"[!] Gagal connect MQTT: {e}")
        return None


def publish_count(total_count, client, simulation=False):
    if simulation:
        print(f"[MQTT SIMULATION] Topic: {MQTT_TOPIC} | total_count={total_count}")
        return
    if client is None:
        return
    payload = {
        "device_id": "cam_01",
        "total_count": total_count,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    try:
        result = client.publish(MQTT_TOPIC, json.dumps(payload), qos=1)
        print(f"[MQTT] Published: {payload}")
    except Exception as e:
        print(f"[!] Gagal publish MQTT: {e}")


def cleanup_mqtt(client):
    if client is None:
        return
    try:
        client.loop_stop()
        client.disconnect()
        print("[MQTT] Koneksi ditutup bersih.")
    except Exception as e:
        print(f"[!] Error cleanup MQTT: {e}")


# ===================== SESI & OUTPUT =====================
def make_session_dir():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return OUTPUTS_DIR / f"intel_{stamp}"


def open_event_log(path):
    # Pastikan direktori induk ada
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "w", encoding="utf-8", newline="")
    writer = csv.writer(handle)
    writer.writerow(EVENT_HEADER)
    handle.flush()
    return handle, writer


def write_event(writer, handle, jenis, frame_idx, track_id, cx, cy, conf,
                fps_now, elapsed):
    writer.writerow([
        datetime.now().astimezone().isoformat(timespec="milliseconds"),
        f"{elapsed:.3f}",
        frame_idx,
        jenis,
        track_id,
        f"{cx:.2f}",
        f"{cy:.2f}",
        f"{conf:.4f}",
        f"{fps_now:.2f}",
    ])
    handle.flush()


def draw_info_panel(frame, total_count, fps, line_x, src_size, imgsz):
    lines = [
        f"Total Count: {total_count}",
        f"FPS: {fps:.1f}",
        f"Line x: {line_x}",
        f"imgsz: {imgsz}",
        f"Src: {src_size}",
    ]
    pad = 8
    line_h = 24
    box_w = 250
    box_h = pad * 2 + line_h * len(lines)
    cv2.rectangle(frame, (8, 8), (8 + box_w, 8 + box_h), TEXT_BG, -1)
    for i, text in enumerate(lines):
        color = TEXT_COLOR if i < 2 else (200, 200, 200)
        scale = 0.75 if i == 0 else 0.55
        cv2.putText(frame, text,
                    (8 + pad + 4, 8 + pad + line_h * i + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2 if i == 0 else 1)


# ===================== UTAMA =====================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Live counting botol dioptimalkan untuk CPU Intel. "
                     "Default backend OpenVINO (best_openvino_model); gunakan "
                     "--backend pytorch atau --backend onnx bila diperlukan.")
    )
    parser.add_argument("--video", default=None,
                        help="Path file video MP4 untuk memproses rekaman "
                             "(tanpa window capture). Contoh: "
                             "--video outputs/live_xxx/raw_640x360.mp4")
    parser.add_argument("--window-title", default=WINDOW_TITLE_DEFAULT,
                        help=f"Judul jendela sumber (default: '{WINDOW_TITLE_DEFAULT}').")
    parser.add_argument("--backend", choices=BACKEND_CHOICES, default=None,
                        help="Backend: openvino (default, best_openvino_model), "
                             "pytorch (FP32 best.pt), atau onnx (best.onnx). "
                             "Jika --model diisi, backend dideteksi otomatis.")
    parser.add_argument("--model", default=None,
                        help="Path model kustom (.onnx / .pt / folder OpenVINO). "
                             "Contoh: --model best1_model/best1_openvino_model. "
                             "Backend dideteksi otomatis dari ekstensi/folder "
                             "kecuali --backend diberikan eksplisit.")
    parser.add_argument("--line-x", type=int, default=LINE_X_DEFAULT,
                        help=f"Posisi garis hitung 1..639 (default: {LINE_X_DEFAULT})")
    parser.add_argument("--imgsz", type=int, default=None,
                        help=f"Ukuran inferensi (default: {IMGSZ_DEFAULT}, "
                             "atau imgsz dari metadata.yaml model OpenVINO "
                             "bila tersedia).")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD_DEFAULT,
                        help=f"Ambang confidence (default: {CONF_THRESHOLD_DEFAULT}).")
    parser.add_argument("--no-mqtt", action="store_true",
                        help="Nonaktifkan MQTT.")
    parser.add_argument("--record", action="store_true", default=False,
                        help="Rekam annotated_640x360.mp4 @ 15 FPS; mode live "
                             "juga menulis raw_640x360.mp4 (mode video tidak).")
    return parser.parse_args(argv)


def main(args):
    window_title = args.window_title
    line_x = max(1, min(int(args.line_x), PROC_WIDTH - 1))
    conf = float(args.conf)
    model_arg = args.model
    if model_arg:
        resolved_model_path = resolve_model_path(model_arg)
        detected_backend = detect_backend_from_path(resolved_model_path)
        if args.backend:
            backend = args.backend
        elif detected_backend:
            backend = detected_backend
        else:
            print(f"[!] Tidak bisa mendeteksi backend dari path model: {model_arg}")
            print("    Gunakan --backend pytorch|onnx|openvino secara eksplisit.")
            return 1
    else:
        backend = args.backend or BACKEND_DEFAULT
    use_video = args.video is not None

    frame_idx = 0

    # --- Mode Input ---
    cap = None
    region = None
    hwnd = None
    # Label ukuran sumber: dimensi region jendela (live) atau dimensi file
    # video (mode --video). Tidak pernah membaca region["width"] saat None.
    src_size = f"{PROC_WIDTH}x{PROC_HEIGHT}"

    if use_video:
        video_path = str(Path(args.video).resolve())
        if not Path(video_path).is_file():
            print(f"[!] File video tidak ditemukan: {video_path}")
            return 1
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[!] Gagal membuka video: {video_path}")
            return 1
        video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if video_w > 0 and video_h > 0:
            src_size = f"{video_w}x{video_h}"
        print(f"[VIDEO] Memproses file: {video_path}")
    else:
        enable_dpi_awareness()
        region, hwnd = get_client_region(window_title)
        if region is None:
            print(f"[!] Jendela '{window_title}' tidak ditemukan atau di-minimize.")
            print("[!] Pastikan scrcpy berjalan, terlihat, judul benar.")
            print("    (cek dengan --window-title.)")
            return 1
        print(f"[LIVE] Jendela ditemukan (hwnd={hwnd})")
        if move_window(hwnd, 0, 0):
            time.sleep(0.15)
        new_region, new_hwnd = get_client_region(window_title)
        if new_region is not None:
            region, hwnd = new_region, new_hwnd
        src_size = f"{region['width']}x{region['height']}"
        preview_x = int(region["width"]) + 10
        print(f"[LIVE] Client area: {region['width']}x{region['height']} "
              f"pada ({region['left']},{region['top']})")
        print(f"[LIVE] Tata letak: '{window_title}' di (0,0), preview di "
              f"({preview_x},0)")
        cv2.namedWindow(PREVIEW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(PREVIEW_NAME, preview_x, 0)

    # --- Model (dimuat sekali, dipakai ulang tiap frame) ---
    if not TRACKER_PATH.is_file():
        print(f"[!] Tracker tidak ditemukan: {TRACKER_PATH}")
        return 1
    model_path, model_device, hw_name, model_name, model_task, meta_imgsz = load_model(
        backend, model_arg
    )
    if model_path is None:
        return 1
    # --imgsz eksplisit menang; jika tidak, ikuti metadata OpenVINO lalu default.
    if args.imgsz is not None:
        imgsz = int(args.imgsz)
    elif meta_imgsz is not None:
        imgsz = meta_imgsz
        print(f"[INIT] imgsz otomatis dari metadata.yaml: {imgsz}")
    else:
        imgsz = IMGSZ_DEFAULT
    if model_task:
        print(f"[INIT] Task model dari metadata: {model_task}")
    model = warmup_model(model_path, imgsz, conf, device=model_device,
                         task=model_task)

    print(f"[LIVE] Tracker: {TRACKER_PATH.name} (persist=True)")

    mqtt_client = setup_mqtt(args)

    # --- State counting (SEBELUM loop) ---
    total_count = 0
    counted_ids = set()
    ignored_after_line = set()
    prev_centroid_x = {}
    max_centroid_x = {}
    track_history = {}
    all_track_ids = set()
    uncounted_last_pos = {}
    fps_rolling = 0.0
    fps_list = deque(maxlen=FPS_WINDOW)

    # --- Sesi ---
    session_dir = make_session_dir()
    start_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[SESI] Folder: {session_dir}")

    events_path = session_dir / "events.csv"
    events_handle, events_writer = open_event_log(events_path)
    raw_writer = None
    ann_writer = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        ann_path = session_dir / "annotated_640x360.mp4"
        ann_writer = cv2.VideoWriter(str(ann_path), fourcc, RECORD_FPS,
                                     (PROC_WIDTH, PROC_HEIGHT))
        if not ann_writer.isOpened():
            print("[!] Gagal membuat annotated VideoWriter -> rekaman dinonaktifkan.")
            ann_writer = None
        elif use_video:
            # Mode video: frame sumber sudah tersedia, jadi raw tidak perlu ditulis ulang.
            print(f"[REKAM] {ann_path.name} @ {RECORD_FPS:.1f} FPS "
                  "(mode video: raw_640x360.mp4 dilewati)")
        else:
            raw_path = session_dir / "raw_640x360.mp4"
            raw_writer = cv2.VideoWriter(str(raw_path), fourcc, RECORD_FPS,
                                         (PROC_WIDTH, PROC_HEIGHT))
            if not raw_writer.isOpened():
                print("[!] Gagal membuat raw VideoWriter -> raw dilewati.")
                raw_writer = None
            else:
                print(f"[REKAM] {raw_path.name}, {ann_path.name} "
                      f"@ {RECORD_FPS:.1f} FPS")

    # Siapkan window preview sebelum timer agar inisialisasi GUI tidak
    # masuk ke statistik FPS frame pertama.
    try:
        cv2.namedWindow(PREVIEW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.waitKey(1)
    except Exception as exc:
        print(f"[!] Gagal menyiapkan window preview: {exc}")

    # Timer dimulai tepat setelah warm-up & VideoWriter selesai diinisialisasi
    start_time = time.perf_counter()
    last_t = start_time

    fps_min = float("inf")
    fps_max = 0.0
    block_counts = {}
    snap_note_until = 0.0
    snapshot_count = 0

    # mss hanya dipakai pada mode live (region tidak None)
    sct = None if use_video else mss.MSS()

    try:
        # --- Loop utama ---
        while True:
            frame_idx += 1
            elapsed = time.perf_counter() - start_time

            # --- Ambil frame ---
            if use_video:
                ret = cap.grab()
                if not ret:
                    print("[VIDEO] Selesai membaca video.")
                    break
                success, frame = cap.retrieve()
                if not success:
                    print("[!] Gagal retrieve frame.")
                    break
                frame = cv2.resize(frame, (PROC_WIDTH, PROC_HEIGHT),
                                   interpolation=cv2.INTER_LINEAR)
            else:
                if frame_idx % 60 == 0:
                    region, hwnd = get_client_region(window_title)
                    if region is None:
                        print("[!] Jendela hilang/minimize -> berhenti.")
                        break
                    src_size = f"{region['width']}x{region['height']}"
                shot = sct.grab(region)
                frame = np.asarray(shot)
                if frame.size == 0:
                    print("[!] Tangkapan kosong.")
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                frame = cv2.resize(frame, (PROC_WIDTH, PROC_HEIGHT),
                                   interpolation=cv2.INTER_LINEAR)

            # Rekaman raw hanya mode live (video mode: raw tidak ditulis ulang)
            if raw_writer is not None:
                raw_writer.write(frame)

            # --- Pipeline ---
            track_kwargs = dict(
                tracker=str(TRACKER_PATH), persist=True, conf=conf,
                iou=IOU_THRESHOLD_DEFAULT,
                classes=CLASSES, imgsz=imgsz, verbose=False,
            )
            if model_device is not None:
                track_kwargs["device"] = model_device
            results = model.track(
                frame, **track_kwargs,
            )

            annotated = frame.copy()
            cv2.line(annotated, (line_x, 0), (line_x, PROC_HEIGHT),
                     LINE_COLOR, 3)

            boxes = results[0].boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxy = boxes.xyxy.cpu().tolist()
                cls = boxes.cls.int().cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                elapsed_now = time.perf_counter() - start_time

                for track_id, box, c, cf in zip(ids, xyxy, cls, confs):
                    if c not in CLASSES:
                        continue
                    x1, y1, x2, y2 = box
                    box_w = x2 - x1
                    box_h = y2 - y1
                    centroid_x = (x1 + x2) / 2.0
                    centroid_y = (y1 + y2) / 2.0

                    # Filter ROI & geometri: abaikan panel kontrol bawah dan
                    # box palsu yang terlalu besar / terlalu lebar.
                    if (centroid_y >= ROI_MAX_CENTROID_Y
                            or box_w > MAX_BOX_W
                            or box_h > MAX_BOX_H
                            or box_h <= 0):
                        continue

                    all_track_ids.add(track_id)

                    # Anti-ID-Stealing (One-Way Conveyor Lock)
                    check_anti_id_stealing(
                        track_id, centroid_x, prev_centroid_x,
                        max_centroid_x, counted_ids, line_x,
                    )

                    is_new = track_id not in prev_centroid_x
                    handled = False

                    # Zona ignored
                    if (is_new
                            and track_id not in counted_ids
                            and track_id not in ignored_after_line):
                        if centroid_x > line_x + IGNORED_RIGHT_MARGIN:
                            ignored_after_line.add(track_id)
                            uncounted_last_pos.pop(track_id, None)
                            write_event(events_writer, events_handle, "ignored",
                                        frame_idx, track_id, centroid_x, centroid_y,
                                        cf, fps_list[-1] if fps_list else 0.0,
                                        elapsed_now)
                            print(f"[IGNORE] Track ID {track_id} lahir jauh "
                                  f"di kanan garis (cx={centroid_x:.1f}) -> diabaikan")
                            handled = True

                    # Handoff reset ID di garis
                    if not handled:
                        if line_x <= centroid_x <= line_x + HANDOFF_RIGHT_MARGIN:
                            old_id = find_handoff_candidate(
                                track_id, centroid_x, centroid_y,
                                frame_idx, line_x, uncounted_last_pos,
                            )
                            if old_id is not None:
                                uncounted_last_pos.pop(old_id, None)
                                uncounted_last_pos.pop(track_id, None)
                                counted_ids.add(track_id)
                                if old_id not in counted_ids:
                                    counted_ids.add(old_id)
                                    total_count += 1
                                    minute_idx = int(elapsed_now // 60)
                                    block_counts[minute_idx] = block_counts.get(minute_idx, 0) + 1
                                    write_event(events_writer, events_handle, "crossed",
                                                frame_idx, track_id, centroid_x, centroid_y,
                                                cf, fps_list[-1] if fps_list else 0.0,
                                                elapsed_now)
                                    publish_count(total_count, mqtt_client, simulation=False)
                                    print(f"[HANDOFF] ID reset di garis: {old_id} -> {track_id} dihitung "
                                          f"(cx={centroid_x:.1f})")
                                else:
                                    print(f"[HANDOFF] ID {old_id} sudah dihitung -> {track_id} "
                                          f"ditandai tanpa menambah count (cx={centroid_x:.1f})")
                                handled = True

                    # Aturan kiri -> kanan
                    if not handled:
                        prev_x = prev_centroid_x.get(track_id)
                        if (prev_x is not None
                                and prev_x < line_x
                                and centroid_x >= line_x
                                and track_id not in counted_ids):
                            counted_ids.add(track_id)
                            uncounted_last_pos.pop(track_id, None)
                            total_count += 1
                            minute_idx = int(elapsed_now // 60)
                            block_counts[minute_idx] = block_counts.get(minute_idx, 0) + 1
                            write_event(events_writer, events_handle, "crossed",
                                        frame_idx, track_id, centroid_x, centroid_y,
                                            cf, fps_list[-1] if fps_list else 0.0,
                                            elapsed_now)
                            publish_count(total_count, mqtt_client, simulation=False)

                    # Update state
                    prev_centroid_x[track_id] = centroid_x
                    # One-Way Conveyor Lock: simpan posisi paling kanan.
                    max_centroid_x[track_id] = max(
                        max_centroid_x.get(track_id, centroid_x), centroid_x
                    )
                    if track_id not in counted_ids and track_id not in ignored_after_line:
                        uncounted_last_pos[track_id] = (centroid_x, centroid_y, frame_idx)
                    else:
                        uncounted_last_pos.pop(track_id, None)

                    # Gambar box
                    color = BOX_COLOR_COUNTED if track_id in counted_ids else BOX_COLOR_UNCOUNTED
                    cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.putText(annotated, f"ID {track_id}",
                                (int(x1), max(int(y1) - 8, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Bersihkan stale
            if frame_idx % 30 == 0:
                stale = [tid for tid, (_, _, f)
                         in uncounted_last_pos.items()
                         if frame_idx - f > 30]
                for tid in stale:
                    uncounted_last_pos.pop(tid, None)

            # FPS
            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            inst = 1.0 / dt if dt > 0 else 0.0
            fps_list.append(now)
            if len(fps_list) >= 2:
                span = fps_list[-1] - fps_list[0]
                fps_rolling = ((len(fps_list) - 1) / span
                                if span > 0 else 0.0)
            if frame_idx > 0 and inst > 0:
                fps_min = min(fps_min, inst)
                fps_max = max(fps_max, inst)

            # Panel info
            draw_info_panel(annotated, total_count, fps_rolling, line_x,
                            src_size, imgsz)

            # Snapshot
            if now < snap_note_until:
                cv2.putText(annotated, f"SNAPSHOT #{snapshot_count} disimpan",
                            (12, PROC_HEIGHT - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Rekaman
            if ann_writer is not None:
                ann_writer.write(annotated)

            # Tampilkan & Hotkey
            cv2.imshow(PREVIEW_NAME, annotated)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                snapshot_count += 1
                snap_elapsed = time.perf_counter() - start_time
                raw_snap = session_dir / f"snap_{snap_elapsed:.1f}s_raw.jpg"
                ann_snap = session_dir / f"snap_{snap_elapsed:.1f}s_ann.jpg"
                ok_raw = cv2.imwrite(str(raw_snap), frame)
                ok_ann = cv2.imwrite(str(ann_snap), annotated)
                if ok_raw and ok_ann:
                    snap_note_until = time.perf_counter() + 1.0
                    print(f"[SNAP] {raw_snap.name} + {ann_snap.name}")
                else:
                    print("[!] Gagal menyimpan snapshot")

            if key in (ord("q"), 27):
                print("[LIVE] Dihentikan user.")
                break


        # --- Akhir loop ---
        elapsed_total = time.perf_counter() - start_time
        fps_avg = frame_idx / elapsed_total if elapsed_total > 0 else 0.0
        minutes = int(elapsed_total // 60)
        seconds = elapsed_total % 60

    except KeyboardInterrupt:
        print("\n[LIVE] Dihentikan (Ctrl+C).")
    finally:
        if raw_writer is not None:
            raw_writer.release()
        if ann_writer is not None:
            ann_writer.release()
        if cap is not None:
            cap.release()
        if sct is not None:
            sct.close()
        try:
            events_handle.flush()
            events_handle.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        cleanup_mqtt(mqtt_client)

    # --- Ringkasan ---
    elapsed_total = time.perf_counter() - start_time
    fps_avg = frame_idx / elapsed_total if elapsed_total > 0 else 0.0
    minutes = int(elapsed_total // 60)
    seconds = elapsed_total % 60

    if not args.no_mqtt:
        mqtt_status = "nyala"
    else:
        mqtt_status = "Dinonaktifkan (--no-mqtt)."

    rate_per_min = (total_count / (elapsed_total / 60.0)) if elapsed_total > 0 else 0.0
    total_minutes = int(elapsed_total // 60) + (1 if elapsed_total % 60 > 0 else 0)
    block_lines = [
        f"  menit ke-{m + 1}: {block_counts.get(m, 0)} botol"
        for m in range(total_minutes)
    ]
    if not block_lines:
        block_lines.append("  (belum ada botol terhitung)")

    rec_status = "off" if not args.record else f"on @ {RECORD_FPS:.1f} FPS"

    summary_lines = [
        "=== RINGKASAN SESI LIVE COUNTING (INTEL) ===",
        f"Folder sesi      : {session_dir}",
        "",
        "--- Waktu ---",
        f"Mulai            : {start_iso}",
        f"Selesai          : {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Durasi           : {elapsed_total:.1f} detik "
        f"({elapsed_total / 60.0:.2f} menit)",
        "",
        "--- Konfigurasi ---",
        f"Hardware         : {hw_name}",
        f"Backend          : {backend}",
        f"Model            : {model_name}",
        f"Path model       : {model_path}",
        f"Sumber model     : {'--model (kustom)' if model_arg else 'default skrip'}",
        f"Task model       : {model_task or 'auto'}",
        f"Device           : {model_device}",
        f"Input            : {'Video - ' + args.video if use_video else 'Window - ' + window_title}",
        f"Window title     : {window_title}",
        f"Metode capture   : {'mss.MSS() client area' if not use_video else 'cv2.VideoCapture file video'}",
        f"Ukuran sumber    : {src_size}",
        f"line_x           : {line_x}",
        f"imgsz            : {imgsz}",
        f"conf             : {conf}",
        f"classes          : {CLASSES}",
        f"Rolling FPS      : {fps_rolling:.2f} "
        f"(overlay/CSV, jendela {FPS_WINDOW} frame)",
        f"Tracker          : {TRACKER_PATH.name} (persist=True)",
        f"MQTT             : {mqtt_status}",
        f"Rekaman video    : {rec_status}",
        "",
        "--- Performa ---",
        f"Frame diproses   : {frame_idx}",
        f"FPS rata-rata    : {fps_avg:.2f}",
        f"FPS minimum      : {0.0 if fps_min == float('inf') else fps_min:.2f}",
        f"FPS maksimum     : {fps_max:.2f}",
        f"Rolling FPS akhir: {fps_rolling:.2f}",
        "",
        "--- Hitungan ---",
        f"Crossed (dihitung) : {total_count}",
        f"Ignored (kanan)    : {len(ignored_after_line)}",
        f"Unique track ID  : {len(all_track_ids)}",
        f"Laju produksi    : {rate_per_min:.1f} botol/menit",
        "",
        "--- Botol per menit ---",
        *block_lines,
        "",
        "--- File tersimpan ---",
    ]

    summary_path = session_dir / "summary.txt"
    session_files = sorted(
        p.name for p in session_dir.iterdir()
        if p.is_file() and p.name != summary_path.name
    )
    summary_lines += [f"  {name}" for name in session_files]
    summary_lines.append(f"  {summary_path.name}")
    summary_lines.append("============================================")

    try:
        summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    except Exception as exc:
        print(f"[!] Gagal summary.txt: {exc}")

    for line in summary_lines:
        print(line)

    print(f"Snapshot diambil: {snapshot_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main(parse_args()))