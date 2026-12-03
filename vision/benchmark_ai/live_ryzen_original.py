"""live_ryzen.py

Live counting botol yang dioptimalkan khusus untuk CPU laptop AMD Ryzen 5
PRO 4650U. Default memakai PyTorch FP32 (best.pt, device="cpu") agar presisi
deteksi penuh; OpenVINO INT8 tersedia lewat --backend openvino. Tangkapan
layar diambil secepat mungkin langsung dari client area jendela "BotolCam"
memakai ctypes user32 + mss.MSS() (tanpa PrintWindow), sehingga pipeline
tetap ringan dan FPS maksimal.

Perbedaan utama dari live_scrcpy.py:
  - Capture mss murni (langsung), bukan PrintWindow/DWM.
  - Backend default PyTorch FP32 (best.pt); OpenVINO INT8 opsional.
  - imgsz default 640 (sesuai resolusi latih model).
  - Tracker bytetrack_ryzen.yaml (track_buffer=90, match_thresh=0.9).
  - Zona ignored hanya untuk ID baru yang lahir jauh di kanan garis.
  - Handoff anti-reset ID tepat di garis hitung (5 frame terakhir).
  - Rekaman default OFF (gunakan --record untuk mengaktifkan).

Pemakaian:
  python live_ryzen.py
  python live_ryzen.py --backend openvino
  python live_ryzen.py --line-x 480 --imgsz 640 --conf 0.5
  python live_ryzen.py --backend openvino --no-mqtt --record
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

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

# ===================== PATH (pathlib) =====================
BASE = Path(__file__).resolve().parent
MODEL_PYTORCH = BASE / "best.pt"
MODEL_OPENVINO = BASE / "best_int8_openvino_model"
TRACKER_NAME = "bytetrack_ryzen.yaml"
TRACKER_PATH = BASE / TRACKER_NAME

# ===================== KONFIGURASI INFERENSI =====================
CONF_THRESHOLD_DEFAULT = 0.5
CLASSES = [0]  # model fine-tuned 1 kelas: bottle
IMGSZ_DEFAULT = 640
BACKEND_DEFAULT = "pytorch"
BACKEND_CHOICES = ["pytorch", "openvino"]

PROC_WIDTH = 640
PROC_HEIGHT = 360

LINE_X_DEFAULT = 480
PERSIST = True

# Rolling FPS: jumlah frame terakhir yang dipakai menghitung FPS aktual
FPS_WINDOW = 30

WINDOW_TITLE_DEFAULT = "BotolCam"
PREVIEW_NAME = "Live Counting - Ryzen Optimized"

# ===================== HANDOFF ANTI-RESET ID =====================
# ID baru di zona transisi (line_x .. line_x + 80) dianggap botol yang sama
# bila dalam 5 frame terakhir ada track belum terhitung yang terakhir berada
# di kiri garis (line_x - 80 .. line_x) dengan selisih vertikal < 60 px.
HANDOFF_LOOKBACK_FRAMES = 5
HANDOFF_LEFT_MARGIN = 80
HANDOFF_RIGHT_MARGIN = 80
HANDOFF_VERTICAL_TOL = 60

# ID baru hanya diabaikan bila lahir JAUH di kanan garis (zona keluar).
IGNORED_RIGHT_MARGIN = 80

# ===================== MQTT (identik live_scrcpy.py) =====================
USE_MQTT_SIMULATION = False
MQTT_ENABLED = True

MQTT_TOPIC = "vision/botol/count"
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
DEVICE_ID = "cam_01"

mqtt_client = None
pending_publish_infos = []
publish_attempts = 0
published_ok = 0

# ===================== WARNA =====================
LINE_COLOR = (0, 255, 255)
BOX_COLOR_COUNTED = (0, 255, 0)
BOX_COLOR_UNCOUNTED = (255, 0, 0)
TEXT_COLOR = (0, 255, 255)
TEXT_BG = (0, 0, 0)

# ===================== LOGGING & REKAMAN =====================
OUTPUTS_DIR = BASE / "outputs"

# FPS writer video konstan agar video tetap valid walau sesi ditutup paksa.
RECORD_FPS = 15.0

# Kolom events.csv identik dengan live_scrcpy.py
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

# Flag SetWindowPos
SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_SHOWWINDOW = 0x0040


def if not use_video:
        enable_dpi_awareness():
    """Agar koordinat jendela tidak diskalakan Windows (blur/meleset)."""
    try:
        # PER_MONITOR_AWARE_V2
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def get_client_region(title):
    """Cari jendela `title`, kembalikan dict region client area di layar.

    Returns:
        (region, hwnd) atau (None, None) bila gagal / jendela di-minimize.
    """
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

    region = {
        "left": int(point.x),
        "top": int(point.y),
        "width": width,
        "height": height,
    }
    return region, hwnd


def move_window(hwnd, x, y):
    """Pindahkan jendela ke (x, y) tanpa mengubah ukuran maupun z-order."""
    if not hwnd:
        return False
    return bool(user32.SetWindowPos(
        hwnd, None, int(x), int(y), 0, 0,
        SWP_NOSIZE | SWP_NOZORDER | SWP_SHOWWINDOW,
    ))


# ===================== MQTT (salin live_scrcpy.py) =====================
def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print(f"[MQTT] Terhubung ke broker {MQTT_BROKER}:{MQTT_PORT}")
    else:
        print(f"[!] MQTT connect gagal, reason_code={reason_code}")


def on_publish(client, userdata, mid, reason_code, properties):
    global published_ok
    published_ok += 1
    print(f"[MQTT] Pesan terkirim (mid={mid})")


def setup_mqtt():
    global mqtt_client
    if not MQTT_ENABLED:
        print("[MQTT] Dinonaktifkan (--no-mqtt).")
        return None
    if USE_MQTT_SIMULATION:
        return None
    if mqtt is None:
        print("[!] paho-mqtt belum terinstall. Jalankan: pip install paho-mqtt")
        return None
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.on_connect = on_connect
        client.on_publish = on_publish
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=30)
        client.loop_start()
        mqtt_client = client
        print(f"[MQTT] Client siap, publish ke topik '{MQTT_TOPIC}' (qos=1)")
        return client
    except Exception as e:
        print(f"[!] Gagal connect MQTT (broker mati?): {e}")
        mqtt_client = None
        return None


def publish_count(total_count):
    global publish_attempts
    if not MQTT_ENABLED:
        return
    payload = {
        "device_id": DEVICE_ID,
        "total_count": total_count,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    payload_json = json.dumps(payload)
    if USE_MQTT_SIMULATION:
        print(f"[MQTT SIMULATION] Topic: {MQTT_TOPIC} | Payload: {payload_json}")
        return
    if mqtt_client is None:
        print(f"[!] MQTT client belum siap, pesan dilewati: {payload_json}")
        return
    try:
        info = mqtt_client.publish(MQTT_TOPIC, payload_json, qos=1)
        pending_publish_infos.append(info)
        publish_attempts += 1
        print(f"[MQTT] Published ke {MQTT_TOPIC}: {payload_json}")
    except Exception as e:
        print(f"[!] Gagal publish MQTT: {e}")


def cleanup_mqtt():
    global mqtt_client
    if mqtt_client is None:
        return
    try:
        for info in pending_publish_infos:
            try:
                info.wait_for_publish(timeout=5)
            except Exception:
                pass
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        print("[MQTT] Koneksi ditutup dengan bersih.")
    except Exception as e:
        print(f"[!] Error saat cleanup MQTT: {e}")
    finally:
        mqtt_client = None


# ===================== UTILITAS =====================
def get_cpu_name():
    """Nama CPU untuk laporan (Windows registry, fallback ke platform)."""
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


def warmup_model(model, imgsz, conf, device=None, iterations=3):
    """Inferensi dummy (frame hitam 640x360) sebelum timer & loop utama.

    Jika `device` diberikan ("cpu" untuk PyTorch), parameter tersebut
    ditransfer ke model.predict() agar backend tetap FP32 CPU.
    """
    dummy = np.zeros((PROC_HEIGHT, PROC_WIDTH, 3), dtype=np.uint8)
    for _ in range(iterations):
        kwargs = dict(
            conf=conf,
            classes=CLASSES,
            imgsz=imgsz,
            verbose=False,
        )
        if device is not None:
            kwargs["device"] = device
        model.predict(dummy, **kwargs)
    print("[INIT] Warm-up model selesai (3x dummy 640x360)")


def find_handoff_candidate(track_id, cx, cy, frame_idx, line_x,
                           counted_ids, uncounted_last_pos):
    """Cari track belum terhitung yang kemungkinan adalah botol yang sama.

    Syarat: terakhir terlihat maksimal 5 frame lalu, berada di kiri garis
    (line_x - 80 .. line_x), dan selisih vertikal dengan ID baru < 60 px.
    """
    best_id = None
    best_key = None
    for other_id, (last_x, last_y, last_frame) in uncounted_last_pos.items():
        if other_id == track_id:
            continue
        if other_id in counted_ids:
            continue
        age = frame_idx - last_frame
        if age < 0 or age > HANDOFF_LOOKBACK_FRAMES:
            continue
        if not (line_x - HANDOFF_LEFT_MARGIN <= last_x < line_x):
            continue
        dy = abs(cy - last_y)
        if dy >= HANDOFF_VERTICAL_TOL:
            continue
        key = (age, dy)
        if best_key is None or key < best_key:
            best_key = key
            best_id = other_id
    return best_id


def draw_info_panel(frame, total_count, fps, line_x, region, imgsz):
    """Panel info kiri atas: Total Count, FPS, garis, resolusi window."""
    lines = [
        f"Total Count: {total_count}",
        f"FPS: {fps:.1f}",
        f"Line x: {line_x}",
        f"imgsz: {imgsz}",
        f"Src: {region['width']}x{region['height']}",
    ]
    pad = 8
    line_h = 24
    box_w = 250
    box_h = pad * 2 + line_h * len(lines)
    cv2.rectangle(frame, (8, 8), (8 + box_w, 8 + box_h), TEXT_BG, -1)
    for i, text in enumerate(lines):
        color = TEXT_COLOR if i < 2 else (200, 200, 200)
        scale = 0.75 if i == 0 else 0.55
        cv2.putText(
            frame, text,
            (8 + pad + 4, 8 + pad + line_h * i + 18),
            cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2 if i == 0 else 1,
        )


def make_session_dir():
    """Buat folder sesi baru outputs/ryzen_<YYYYMMDD_HHMMSS>/."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = OUTPUTS_DIR / f"ryzen_{stamp}"
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def open_event_log(path):
    """Buka events.csv dan kembalikan (file_handle, csv_writer)."""
    handle = open(path, "w", encoding="utf-8", newline="")
    writer = csv.writer(handle)
    writer.writerow(EVENT_HEADER)
    handle.flush()
    return handle, writer


def write_event(writer, handle, jenis, frame_idx, track_id, cx, cy, conf,
                fps_now, elapsed):
    """Tulis satu baris event lalu flush (aman bila proses mati mendadak)."""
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Live counting botol dari jendela scrcpy, dioptimalkan "
                     "untuk CPU AMD Ryzen. Default backend PyTorch FP32; "
                     "gunakan --backend openvino untuk OpenVINO INT8.")
    )
    parser.add_argument(
        "--backend", choices=BACKEND_CHOICES, default=BACKEND_DEFAULT,
        help="Backend inferensi: pytorch (default, FP32 best.pt) atau "
             "openvino (OpenVINO INT8).",
    )
    parser.add_argument(
        "--window-title", default=WINDOW_TITLE_DEFAULT,
        help=f"Judul jendela sumber (default: '{WINDOW_TITLE_DEFAULT}').",
    )
    parser.add_argument(
        "--line-x", type=int, default=LINE_X_DEFAULT,
        help=f"Posisi garis hitung pada frame proses 640px (default: "
             f"{LINE_X_DEFAULT}, clamp 1..639).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=IMGSZ_DEFAULT,
        help=f"Ukuran inferensi (default: {IMGSZ_DEFAULT}, resolusi latih model).",
    )
    parser.add_argument(
        "--conf", type=float, default=CONF_THRESHOLD_DEFAULT,
        help=f"Ambang confidence deteksi (default: {CONF_THRESHOLD_DEFAULT}).",
    )
    parser.add_argument(
        "--no-mqtt", action="store_true",
        help="Nonaktifkan MQTT (tes tanpa broker).",
    )
    parser.add_argument(
        "--video", default=None,
        help="Path file video MP4 untuk memproses rekaman (tanpa window capture). "
             "Contoh: --video outputs/live_xxx/raw_640x360.mp4",
    )
    parser.add_argument(
        "--record", action="store_true", default=False,
        help="Rekam raw_640x360.mp4 + annotated_640x360.mp4 @ 15 FPS "
             "(default: off agar CPU ringan).",
    )
    return parser.parse_args(argv)


def main(args):
    global MQTT_ENABLED
    MQTT_ENABLED = not args.no_mqtt

    window_title = args.window_title
    # Clamp agar garis selalu valid di dalam frame proses 640px
    line_x = max(1, min(int(args.line_x), PROC_WIDTH - 1))
    imgsz = int(args.imgsz)
    conf = float(args.conf)

    backend = args.backend

    # === MODE VIDEO: bila argumen --video diberikan, lewati pencarian jendela ===
    cap = None
    use_video = args.video is not None
    if use_video:
        video_path = str(Path(args.video).resolve())
        if not Path(video_path).is_file():
            print(f"[!] File video tidak ditemukan: {video_path}")
            return 1
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[!] Gagal membuka video: {video_path}")
            return 1
        print(f"[VIDEO] Memproses file: {video_path}")
    else:
        backend = args.backend

    if backend == "pytorch":
        model_path = MODEL_PYTORCH
        model_kind = "PyTorch FP32"
    else:
        model_path = MODEL_OPENVINO
        model_kind = "OpenVINO INT8"
    model_name = model_path.name
    hw_name = f"CPU - {get_cpu_name()}"

    print("=" * 62)
    print("LIVE COUNTING - Ryzen Optimized")
    print(f"Backend: {backend} | Model: {model_name} ({model_kind})")
    print(f"Window: '{window_title}'")
    print(f"Line x: {line_x} | imgsz: {imgsz} | conf: {conf}")
    print(f"MQTT: {'off' if args.no_mqtt else 'on'} | "
          f"Record: {'on' if args.record else 'off'}")
    print("-" * 62)
    print(f"[!] PENTING: jendela '{window_title}' HARUS terlihat.")
    print("[!] Jangan minimize / tutup jendela tersebut selama sesi live.")
    print("[!] Capture memakai mss (client area), bukan PrintWindow.")
    print("=" * 62)

    if not use_video:
        enable_dpi_awareness()

    # ---- Cari jendela (hanya mode live) ----
    region, hwnd = get_client_region(window_title)
    if region is None:
        print(f"[!] Jendela '{window_title}' tidak ditemukan atau di-minimize.")
        print("[!] Pastikan scrcpy berjalan, terlihat, dan judulnya benar")
        print("    (cek dengan --window-title).")
        return 1

    print(f"[LIVE] Jendela ditemukan (hwnd={hwnd})")

    # Tata letak otomatis: sumber di (0,0), preview di kanannya.
    if move_window(hwnd, 0, 0):
        time.sleep(0.15)  # beri waktu Windows menggambar posisi baru
    new_region, new_hwnd = get_client_region(window_title)
    if new_region is not None:
        region, hwnd = new_region, new_hwnd

    preview_x = int(region["width"]) + 10
    print(f"[LIVE] Client area: {region['width']}x{region['height']} "
          f"pada ({region['left']},{region['top']})")
    print(f"[LIVE] Tata letak: '{window_title}' di (0,0), preview di "
          f"({preview_x},0)")
    try:
        cv2.namedWindow(PREVIEW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(PREVIEW_NAME, preview_x, 0)
    except Exception as exc:
        print(f"[!] Gagal memindahkan window preview: {exc}")
    preview_positioned = False

    # ---- Model selection ----
    if backend == "pytorch":
        model_path = MODEL_PYTORCH
        model_kind = "PyTorch FP32"
        if not model_path.is_file():
            print(f"[!] Model PyTorch tidak ditemukan: {model_path}")
            return 1
        device = "cpu"
        print(f"[LIVE] Memuat model PyTorch FP32: {model_path.name} (device=cpu)")
    else:
        model_path = MODEL_OPENVINO
        model_kind = "OpenVINO INT8"
        if not model_path.is_dir():
            print(f"[!] Model OpenVINO tidak ditemukan: {model_path}")
            return 1
        device = None
        print(f"[LIVE] Memuat model OpenVINO INT8: {model_path.name}")

    model = YOLO(str(model_path), task="detect")
    model_name = model_path.name

    # ---- Tracker ----
    if not TRACKER_PATH.is_file():
        print(f"[!] Tracker tidak ditemukan: {TRACKER_PATH}")
        return 1
    print(f"[LIVE] Tracker: {TRACKER_PATH.name} (persist={PERSIST})")

    # ---- Warm-up 3x dummy SEBELUM timer & loop utama ----
    warmup_model(model, imgsz, conf, device=device)

    setup_mqtt()

    print("[LIVE] Mulai. Tekan 's' untuk snapshot, 'q'/ESC untuk berhenti.")

    # ===================== STATE COUNTING =====================
    total_count = 0            # jumlah botol yang sudah melewati garis
    prev_centroid_x = {}       # track_id -> centroid X sebelumnya
    counted_ids = set()        # track_id yang sudah dihitung
    ignored_after_line = set()  # track_id baru yang lahir jauh di kanan garis
    # track_id -> (last_x, last_y, frame_idx) untuk kandidat handoff reset ID
    uncounted_last_pos = {}
    all_track_ids = set()

    frame_idx = 0
    frame_times = deque(maxlen=FPS_WINDOW)
    fps_rolling = 0.0
    start_time = time.perf_counter()
    last_t = start_time

    # ===================== SESI: folder, log, rekaman =====================
    session_dir = make_session_dir()
    start_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[SESI] Folder: {session_dir}")

    events_path = session_dir / "events.csv"
    events_handle, events_writer = open_event_log(events_path)
    print(f"[SESI] Event log: {events_path.name}")

    raw_writer = None
    ann_writer = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        raw_path = session_dir / "raw_640x360.mp4"
        ann_path = session_dir / "annotated_640x360.mp4"
        raw_writer = cv2.VideoWriter(
            str(raw_path), fourcc, RECORD_FPS, (PROC_WIDTH, PROC_HEIGHT)
        )
        ann_writer = cv2.VideoWriter(
            str(ann_path), fourcc, RECORD_FPS, (PROC_WIDTH, PROC_HEIGHT)
        )
        if not raw_writer.isOpened() or not ann_writer.isOpened():
            print("[!] Gagal membuat VideoWriter -> rekaman dinonaktifkan.")
            raw_writer = ann_writer = None
        else:
            print(f"[REKAM] {raw_path.name}, {ann_path.name} "
                  f"@ {RECORD_FPS:.1f} FPS")

    # Setup video capture: either from window (mss) or from video file
    video_capture = None
    use_video = args.video is not None
    if use_video:
        print(f"[VIDEO] Memproses file: {args.video}")
        video_capture = cv2.VideoCapture(str(Path(args.video).resolve()))
        if not video_capture.isOpened():
            print(f"[!] Gagal membuka video: {args.video}")
            return 1
        # Ambil lebar/tinggi dari file video
        video_w = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_h = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_fps = video_capture.get(cv2.CAP_PROP_FPS)
        print(f"[VIDEO] Video: {video_w}x{video_h} @ {video_fps:.2f} FPS")
    else:
        print(f"[LIVE] Capture dari jendela '{window_title}' (mss.MSS)")

    fps_min = float("inf")
    fps_max = 0.0
    block_counts = {}

    # Notifikasi snapshot di layar
    snap_note_until = 0.0
    snapshot_count = 0

    try:
        # mss.MSS() (bukan mss.mss() yang deprecated)
        with mss.MSS() as sct:
            frame_idx = 0
            frame_times = deque(maxlen=FPS_WINDOW)
            fps_rolling = 0.0
            start_time = time.perf_counter()
            last_t = start_time

            while True:
                # Refresh region tiap 60 frame (hanya untuk mode window)
                if not use_video:
                    new_region, new_hwnd = get_client_region(window_title)
                    if new_region is None:
                        print("[!] Jendela hilang/di-minimize -> berhenti.")
                        break
                    region = new_region
                else:
                    # Baca frame dari video
                    ret = video_capture.grab()
                    if not ret:
                        print("[VIDEO] Selesai membaca video.")
                        break
                    # Retrieve frame (decode)
                    success, frame = video_capture.retrieve()
                    if not success:
                        print("[!] Gagal retrieve frame dari video.")
                        break

                # Pra-proses: resize tetap 640x360 INTER_LINEAR
                pf = cv2.resize(
                    frame, (PROC_WIDTH, PROC_HEIGHT),
                    interpolation=cv2.INTER_LINEAR,
                )

                track_kwargs = dict(
                    tracker=str(TRACKER_PATH),
                    persist=PERSIST,
                    conf=conf,
                    classes=CLASSES,
                    imgsz=imgsz,
                    verbose=False,
                )
                if device is not None:
                    track_kwargs["device"] = device
                results = model.track(pf, **track_kwargs)

                annotated = pf.copy()
                cv2.line(
                    annotated, (line_x, 0), (line_x, PROC_HEIGHT),
                    LINE_COLOR, 3,
                )

                # Rekaman bersih (tanpa anotasi) untuk ground truth
                if raw_writer is not None:
                    raw_writer.write(pf)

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
                        centroid_x = (x1 + x2) / 2.0
                        centroid_y = (y1 + y2) / 2.0
                        all_track_ids.add(track_id)

                        is_new = track_id not in prev_centroid_x
                        handled = False

                        # ---------- ID baru: handoff & zona ignored ----------
                        if (
                            is_new
                            and track_id not in counted_ids
                            and track_id not in ignored_after_line
                        ):
                            # Handoff reset ID tepat di garis: ID baru muncul
                            # di zona transisi, padahal ada track belum
                            # terhitung yang terakhir di kiri garis.
                            if line_x <= centroid_x <= line_x + HANDOFF_RIGHT_MARGIN:
                                old_id = find_handoff_candidate(
                                    track_id, centroid_x, centroid_y,
                                    frame_idx, line_x, counted_ids,
                                    uncounted_last_pos,
                                )
                                if old_id is not None:
                                    counted_ids.add(old_id)
                                    counted_ids.add(track_id)
                                    uncounted_last_pos.pop(old_id, None)
                                    uncounted_last_pos.pop(track_id, None)
                                    total_count += 1
                                    minute_idx = int(elapsed_now // 60)
                                    block_counts[minute_idx] = (
                                        block_counts.get(minute_idx, 0) + 1
                                    )
                                    write_event(
                                        events_writer, events_handle, "crossed",
                                        frame_idx, track_id, centroid_x,
                                        centroid_y, cf, fps_rolling,
                                        elapsed_now,
                                    )
                                    publish_count(total_count)
                                    print(
                                        f"[HANDOFF] ID reset di garis: "
                                        f"{old_id} -> {track_id} dihitung "
                                        f"(cx={centroid_x:.1f})"
                                    )
                                    handled = True

                            # Ignored HANYA bila ID baru lahir jauh di kanan
                            # garis (zona keluar dekat tepi kanan).
                            if (
                                not handled
                                and centroid_x > line_x + IGNORED_RIGHT_MARGIN
                            ):
                                ignored_after_line.add(track_id)
                                uncounted_last_pos.pop(track_id, None)
                                write_event(
                                    events_writer, events_handle, "ignored",
                                    frame_idx, track_id, centroid_x,
                                    centroid_y, cf, fps_rolling, elapsed_now,
                                )
                                print(
                                    f"[IGNORE] Track ID {track_id} lahir jauh "
                                    f"di kanan garis (cx={centroid_x:.1f}) "
                                    "-> diabaikan"
                                )
                                handled = True

                        # ---------- Aturan utama: kiri -> kanan ----------
                        if not handled:
                            prev_x = prev_centroid_x.get(track_id)
                            if (
                                prev_x is not None
                                and prev_x < line_x
                                and centroid_x >= line_x
                                and track_id not in counted_ids
                            ):
                                counted_ids.add(track_id)
                                uncounted_last_pos.pop(track_id, None)
                                total_count += 1
                                minute_idx = int(elapsed_now // 60)
                                block_counts[minute_idx] = (
                                    block_counts.get(minute_idx, 0) + 1
                                )
                                write_event(
                                    events_writer, events_handle, "crossed",
                                    frame_idx, track_id, centroid_x,
                                    centroid_y, cf, fps_rolling, elapsed_now,
                                )
                                publish_count(total_count)

                        # ---------- Update state ----------
                        prev_centroid_x[track_id] = centroid_x
                        # Anti-ID-Stealing: jika track_id sudah dihitung (counted_ids)
                        # tapi kini terdeteksi jauh kiri garis (di belakang botol baru),
                        # maka reset status hitung agar botol baru mendapatkan ID-nya.
                        if (
                            track_id in counted_ids
                            and centroid_x < line_x - HANDOFF_LEFT_MARGIN
                        ):
                            counted_ids.discard(track_id)
                            ignored_after_line.discard(track_id)
                            print(
                                f"[ID-RESET] Track ID {track_id} terdeteksi ulang "
                                f"di kiri garis (cx={centroid_x:.1f}) -> "
                                "reset status hitung"
                            )
                        if (
                            track_id not in counted_ids
                            and track_id not in ignored_after_line
                        ):
                            uncounted_last_pos[track_id] = (
                                centroid_x, centroid_y, frame_idx,
                            )
                        else:
                            uncounted_last_pos.pop(track_id, None)

                        # ---------- Gambar box + ID ----------
                        color = (
                            BOX_COLOR_COUNTED
                            if track_id in counted_ids
                            else BOX_COLOR_UNCOUNTED
                        )
                        cv2.rectangle(
                            annotated,
                            (int(x1), int(y1)), (int(x2), int(y2)),
                            color, 2,
                        )
                        cv2.putText(
                            annotated, f"ID {track_id}",
                            (int(x1), max(int(y1) - 8, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                        )

                # Bersihkan kandidat handoff yang sudah terlalu tua.
                if frame_idx % 30 == 0:
                    stale = [
                        tid for tid, (_, _, f)
                        in uncounted_last_pos.items()
                        if frame_idx - f > 30
                    ]
                    for tid in stale:
                        uncounted_last_pos.pop(tid, None)

                # FPS real-time: Rolling FPS dari 30 frame terakhir
                now = time.perf_counter()
                dt = now - last_t
                last_t = now
                inst = 1.0 / dt if dt > 0 else 0.0
                frame_times.append(now)
                if len(frame_times) >= 2:
                    span = frame_times[-1] - frame_times[0]
                    fps_rolling = (
                        (len(frame_times) - 1) / span if span > 0 else 0.0
                    )
                if frame_idx > 0 and inst > 0:
                    fps_min = min(fps_min, inst)
                    fps_max = max(fps_max, inst)

                draw_info_panel(
                    annotated, total_count, fps_rolling, line_x, region, imgsz
                )

                # Indikator snapshot (1 detik) di frame anotasi
                if now < snap_note_until:
                    cv2.putText(
                        annotated, f"SNAPSHOT #{snapshot_count} disimpan",
                        (12, PROC_HEIGHT - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                    )

                if ann_writer is not None:
                    ann_writer.write(annotated)

                cv2.imshow(PREVIEW_NAME, annotated)
                if not preview_positioned:
                    # Sebagian backend baru menghormati moveWindow setelah
                    # window benar-benar tampil.
                    try:
                        cv2.moveWindow(PREVIEW_NAME, preview_x, 0)
                    except Exception:
                        pass
                    preview_positioned = True

                key = cv2.waitKey(1) & 0xFF

                # Hotkey snapshot: pasangan raw + annotated
                if key == ord("s"):
                    snap_elapsed = time.perf_counter() - start_time
                    snapshot_count += 1
                    raw_snap = session_dir / f"snap_{snap_elapsed:.1f}s_raw.jpg"
                    ann_snap = session_dir / f"snap_{snap_elapsed:.1f}s_ann.jpg"
                    ok_raw = cv2.imwrite(str(raw_snap), pf)
                    ok_ann = cv2.imwrite(str(ann_snap), annotated)
                    if ok_raw and ok_ann:
                        snap_note_until = time.perf_counter() + 1.0
                        print(f"[SNAP] {raw_snap.name} + {ann_snap.name}")
                    else:
                        print(f"[!] Gagal menyimpan snapshot "
                              f"(raw={ok_raw}, ann={ok_ann})")

                if key in (ord("q"), 27):
                    print("[LIVE] Dihentikan user.")
                    break

                frame_idx += 1
    except KeyboardInterrupt:
        print("\n[LIVE] Dihentikan (Ctrl+C).")
    finally:
        # Selalu lepas resource, termasuk saat Ctrl+C / exception
        if raw_writer is not None:
            raw_writer.release()
        if ann_writer is not None:
            ann_writer.release()
        try:
            events_handle.flush()
            events_handle.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        cleanup_mqtt()

    elapsed = time.perf_counter() - start_time
    fps_avg = frame_idx / elapsed if elapsed > 0 else 0.0
    minutes = int(elapsed // 60)
    seconds = elapsed % 60

    if not MQTT_ENABLED:
        mqtt_status = "Dinonaktifkan (--no-mqtt)."
    elif USE_MQTT_SIMULATION:
        mqtt_status = "Simulasi (tidak dikirim ke broker)."
    elif publish_attempts == 0:
        mqtt_status = "Tidak ada pesan (0 botol terhitung)."
    elif published_ok >= publish_attempts:
        mqtt_status = (
            f"Semua pesan berhasil dipublish ke bridge "
            f"({published_ok}/{publish_attempts})."
        )
    else:
        mqtt_status = (
            f"Sebagian pesan gagal "
            f"({published_ok}/{publish_attempts} terkirim)."
        )

    end_iso = datetime.now().astimezone().isoformat(timespec="seconds")

    fps_min_out = 0.0 if fps_min == float("inf") else fps_min
    fps_max_out = 0.0 if fps_max == 0.0 else fps_max

    rate_per_min = (total_count / (elapsed / 60.0)) if elapsed > 0 else 0.0
    total_minutes = int(elapsed // 60) + (1 if elapsed % 60 > 0 else 0)
    block_lines = [
        f"  menit ke-{m + 1}: {block_counts.get(m, 0)} botol"
        for m in range(total_minutes)
    ]
    if not block_lines:
        block_lines.append("  (belum ada botol terhitung)")

    rec_status = "off" if not args.record else f"on @ {RECORD_FPS:.1f} FPS"

    summary_lines = [
        "=== RINGKASAN SESI LIVE COUNTING (RYZEN) ===",
        f"Folder sesi      : {session_dir}",
        "",
        "--- Waktu ---",
        f"Mulai            : {start_iso}",
        f"Selesai          : {end_iso}",
        f"Durasi           : {elapsed:.1f} detik "
        f"({elapsed / 60.0:.2f} menit)",
        "",
        "--- Konfigurasi ---",
        f"Hardware         : {hw_name}",
        f"Backend          : {backend}",
        f"Model            : {model_name} ({model_kind})",
        f"Device           : {device}",
        f"Window title     : {window_title}",
        f"Metode capture   : mss.MSS() client area",
        f"line_x           : {line_x}",
        f"imgsz            : {imgsz}",
        f"conf             : {conf}",
        f"classes          : {CLASSES}",
        f"Rolling FPS      : {fps_rolling:.2f} "
        f"(overlay/CSV, jendela {FPS_WINDOW} frame)",
        f"Tracker          : {TRACKER_NAME} (persist={PERSIST})",
        f"MQTT             : {mqtt_status}",
        f"Rekaman video    : {rec_status}",
        "",
        "--- Performa ---",
        f"Frame diproses   : {frame_idx}",
        f"FPS rata-rata    : {fps_avg:.2f}",
        f"FPS minimum      : {fps_min_out:.2f}",
        f"FPS maksimum     : {fps_max_out:.2f}",
        f"Rolling FPS akhir: {fps_rolling:.2f}",
        "",
        "--- Hitungan ---",
        f"Crossed (dihitung) : {total_count}",
        f"Ignored (kanan)    : {len(ignored_after_line)}",
        f"Unique track ID    : {len(all_track_ids)}",
        f"Laju produksi      : {rate_per_min:.1f} botol/menit",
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
        summary_path.write_text(
            "\n".join(summary_lines) + "\n", encoding="utf-8"
        )
    except Exception as exc:
        print(f"[!] Gagal menulis summary.txt: {exc}")

    for line in summary_lines:
        print(line)

    print(f"Snapshot diambil  : {snapshot_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main(parse_args()))
