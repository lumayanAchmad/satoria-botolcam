"""live_scrcpy.py

Deteksi & penghitungan botol secara LIVE dari jendela aplikasi scrcpy
(judul default "BotolCam") memakai model fine-tuned OpenVINO INT8.

Tangkapan layar diambil langsung dari client area jendela (tanpa OBS /
tanpa virtual webcam) memakai PrintWindow (DWM) via ctypes user32+gdi32,
sehingga isi jendela tetap tertangkap walau tertutup jendela lain.
Bila PrintWindow menghasilkan frame hitam (renderer Direct3D/hardware
acceleration), otomatis fallback ke mss + peringatan sekali.

Pipeline deteksi/tracking IDENTIK dengan counting_int8.py:
  - backend openvino (default): best_int8_openvino_model (INT8)
  - backend cuda: best.pt (PyTorch, device 0 bila tersedia)
  - classes=[0], conf=0.5, imgsz=640
  - resize 640x360 INTER_LINEAR
  - ByteTrack bytetrack_buffer90.yaml, persist=True
  - garis x=580, centroid crossing, anti-double-count born_right_ignored

Pemakaian:
  python live_scrcpy.py
  python live_scrcpy.py --backend cuda
  python live_scrcpy.py --no-mqtt
  python live_scrcpy.py --window-title "BotolCam" --line-x 580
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
MODEL_OPENVINO = BASE / "best_int8_openvino_model"
MODEL_CUDA = BASE / "best.pt"
MODEL_PATH = MODEL_OPENVINO  # alias lama (backend default)
TRACKER_NAME = "bytetrack_buffer90.yaml"
TRACKER_PATH = BASE / TRACKER_NAME

# ===================== KONFIGURASI (salin counting_int8.py) =====================
CONF_THRESHOLD = 0.5
CLASSES = [0]           # model fine-tuned 1 kelas: bottle
IMGSZ = 640

PROC_WIDTH = 640
PROC_HEIGHT = 360       # spesifikasi live: resize tetap 640x360

LINE_X_DEFAULT = 580
TRACK_BUFFER = 90
PERSIST = True

# Rolling FPS: jumlah frame terakhir yang dipakai menghitung FPS aktual
FPS_WINDOW = 30

WINDOW_TITLE_DEFAULT = "BotolCam"
PREVIEW_NAME = "Live Counting - Xiaomi 13T"

# ===================== MQTT (salin counting_int8.py) =====================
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

# ===================== WARNA (salin counting_int8.py) =====================
LINE_COLOR = (0, 255, 255)
BOX_COLOR_COUNTED = (0, 255, 0)
BOX_COLOR_UNCOUNTED = (255, 0, 0)
TEXT_COLOR = (0, 255, 255)
TEXT_BG = (0, 0, 0)

# ===================== LOGGING & REKAMAN =====================
OUTPUTS_DIR = BASE / "outputs"

# FPS writer video. Ditulis konstan (bukan hasil ukur) agar video tetap
# valid walau sesi ditutup paksa (Ctrl+C); jumlah frame tetap utuh.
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
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.ReleaseDC.restype = ctypes.c_int
user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
user32.PrintWindow.restype = wintypes.BOOL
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

# Flag PrintWindow: render penuh termasuk konten hasil komposisi DWM.
PW_RENDERFULLCONTENT = 2

# Flag SetWindowPos
SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_SHOWWINDOW = 0x0040

# Ambang deteksi frame hitam (PrintWindow gagal pada renderer D3D).
BLACK_MEAN_THRESHOLD = 4.0
BLACK_FRAMES_BEFORE_FALLBACK = 3


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]

gdi32.GetDIBits.argtypes = [
    wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
    ctypes.c_void_p, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
]
gdi32.GetDIBits.restype = ctypes.c_int


def enable_dpi_awareness():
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
        (region, hwnd) atau (None, None) bila gagal.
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


def move_window_top_left(hwnd, x=0, y=0):
    """Pindahkan jendela ke (x, y) tanpa mengubah ukuran maupun z-order."""
    if not hwnd:
        return False
    return bool(user32.SetWindowPos(
        hwnd, None, int(x), int(y), 0, 0,
        SWP_NOSIZE | SWP_NOZORDER | SWP_SHOWWINDOW,
    ))


def capture_window_printwindow(hwnd, client_width, client_height):
    """Tangkap isi client area jendela via PrintWindow (PW_RENDERFULLCONTENT).

    PrintWindow merender jendela dari memori DWM, jadi hasilnya tidak
    terhalang jendela lain yang menutupinya (mis. VS Code). PrintWindow
    menggambar SELURUH jendela (termasuk title bar/border), karena itu
    hasilnya dipotong ke area client saja.

    Returns:
        np.ndarray BGR (client_height, client_width, 3) atau None bila gagal.
    """
    if not hwnd or client_width <= 0 or client_height <= 0:
        return None

    win_rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(win_rect)):
        return None
    win_w = int(win_rect.right - win_rect.left)
    win_h = int(win_rect.bottom - win_rect.top)
    if win_w <= 0 or win_h <= 0:
        return None

    # Offset client area terhadap sudut kiri-atas jendela
    origin = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        return None
    off_x = int(origin.x) - int(win_rect.left)
    off_y = int(origin.y) - int(win_rect.top)
    if off_x < 0 or off_y < 0:
        return None
    if off_x + client_width > win_w or off_y + client_height > win_h:
        return None

    hdc_window = user32.GetDC(hwnd)
    if not hdc_window:
        return None
    mem_dc = gdi32.CreateCompatibleDC(hdc_window)
    if not mem_dc:
        user32.ReleaseDC(hwnd, hdc_window)
        return None
    bmp = gdi32.CreateCompatibleBitmap(hdc_window, win_w, win_h)
    if not bmp:
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hdc_window)
        return None

    try:
        old_obj = gdi32.SelectObject(mem_dc, bmp)
        ok = user32.PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT)
        # GetDIBits mensyaratkan bitmap tidak sedang ter-select di DC.
        if old_obj:
            gdi32.SelectObject(mem_dc, old_obj)
        if not ok:
            return None

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = win_w
        bmi.bmiHeader.biHeight = -win_h  # negatif = baris top-down
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB

        buf_len = win_w * win_h * 4
        buf = (ctypes.c_ubyte * buf_len)()
        lines = gdi32.GetDIBits(
            mem_dc, bmp, 0, win_h, buf, ctypes.byref(bmi), 0
        )
        if not lines:
            return None

        arr = np.frombuffer(buf, dtype=np.uint8).reshape((win_h, win_w, 4))
        full = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        crop = full[off_y:off_y + client_height, off_x:off_x + client_width]
        if crop.shape[0] != client_height or crop.shape[1] != client_width:
            return None
        return crop.copy()
    finally:
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hdc_window)


def is_black_frame(frame, threshold=BLACK_MEAN_THRESHOLD):
    """True bila frame kosong / nyaris hitam total (indikasi PrintWindow gagal)."""
    if frame is None or frame.size == 0:
        return True
    return float(frame.mean()) < threshold


# ===================== MQTT (salin counting_int8.py) =====================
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


def get_bottle_id(model):
    """Ambil id kelas 'bottle' dari model.names (dukung dict / list)."""
    names = model.names
    if isinstance(names, dict):
        name_to_id = {v: k for k, v in names.items()}
    else:
        name_to_id = {name: i for i, name in enumerate(names)}
    bottle_id = name_to_id.get("bottle")
    if bottle_id is None:
        if len(name_to_id) == 1:
            bottle_id = next(iter(name_to_id.values()))
        else:
            print("[!] Kelas 'bottle' tidak ditemukan di model.names:", names)
            return None
    return bottle_id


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


def warmup_model(model, bottle_id, device=None, iterations=3):
    """Inferensi dummy (frame hitam) agar memori & kernel siap lebih awal.

    Memakai model.predict (bukan track) supaya state tracker tidak terisi
    oleh frame dummy. Backend CUDA menerima device, OpenVINO tidak.
    """
    dummy = np.zeros((PROC_HEIGHT, PROC_WIDTH, 3), dtype=np.uint8)
    for _ in range(iterations):
        kwargs = dict(
            conf=CONF_THRESHOLD,
            classes=[bottle_id],
            imgsz=IMGSZ,
            verbose=False,
        )
        if device is not None:
            kwargs["device"] = device
        model.predict(dummy, **kwargs)
    print("[INIT] Warm-up model selesai")


def make_tracker_yaml(work_dir: Path):
    """Buat bytetrack_buffer90.yaml bila belum ada (track_buffer=90)."""
    import yaml
    from ultralytics.utils.checks import check_yaml

    path = Path(work_dir) / TRACKER_NAME
    if path.exists():
        return str(path)
    with open(check_yaml("bytetrack.yaml"), encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["track_buffer"] = TRACK_BUFFER
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg, f)
    print(f"[LIVE] Tracker custom dibuat: {path} (track_buffer={TRACK_BUFFER})")
    return str(path)


def draw_info_panel(frame, total_count, fps, line_x, region):
    """Panel info kiri atas: Total Count, FPS, garis, resolusi window."""
    lines = [
        f"Total Count: {total_count}",
        f"FPS: {fps:.1f}",
        f"Line x: {line_x}",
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
    """Buat folder sesi baru outputs/live_<YYYYMMDD_HHMMSS>/."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = OUTPUTS_DIR / f"live_{stamp}"
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def open_event_log(path):
    """Buka events.csv (append-friendly) dan kembalikan (file, writer)."""
    handle = open(path, "w", encoding="utf-8", newline="")
    writer = csv.writer(handle)
    writer.writerow(EVENT_HEADER)
    handle.flush()
    return handle, writer


def write_event(writer, handle, jenis, frame_idx, track_id, cx, cy, conf, fps_now, elapsed):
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
        description=("Live counting botol dari jendela scrcpy "
                     "(OpenVINO INT8 atau CUDA).")
    )
    parser.add_argument(
        "--backend", choices=["openvino", "cuda"], default="openvino",
        help="Backend inferensi: openvino (default, CPU INT8) atau cuda (best.pt).",
    )
    parser.add_argument(
        "--no-mqtt", action="store_true",
        help="Nonaktifkan MQTT (tes tanpa broker).",
    )
    parser.add_argument(
        "--window-title", default=WINDOW_TITLE_DEFAULT,
        help=f"Judul jendela sumber (default: '{WINDOW_TITLE_DEFAULT}').",
    )
    parser.add_argument(
        "--line-x", type=int, default=LINE_X_DEFAULT,
        help=f"Posisi garis hitung pada frame proses 640px (default: {LINE_X_DEFAULT}).",
    )
    parser.add_argument(
        "--no-record", action="store_true",
        help="Nonaktifkan perekaman video (raw + annotated). Default: rekam.",
    )
    return parser.parse_args(argv)


def main(args):
    global MQTT_ENABLED
    MQTT_ENABLED = not args.no_mqtt

    window_title = args.window_title
    # Clamp agar garis selalu valid di dalam frame proses
    line_x = max(1, min(int(args.line_x), PROC_WIDTH - 1))

    backend = args.backend
    print("=" * 60)
    print("LIVE COUNTING - scrcpy window capture")
    print(f"Backend: {backend}")
    print(f"Window: '{window_title}'")
    print(f"Line x: {line_x} | MQTT: {'off' if args.no_mqtt else 'on'}")
    print(f"Record: {'off' if args.no_record else 'on'}")
    print("=" * 60)

    enable_dpi_awareness()

    # ---- Cari jendela ----
    region, hwnd = get_client_region(window_title)
    if region is None:
        print(f"[!] Jendela '{window_title}' tidak ditemukan atau sedang di-minimize.")
        print("[!] Pastikan scrcpy berjalan dan judul jendelanya benar")
        print("    (cek dengan --window-title).")
        return 1

    print(f"[LIVE] Jendela ditemukan (hwnd={hwnd})")

    # Pengaman: taruh jendela sumber di pojok kiri atas, lalu ambil ulang
    # koordinat client area (posisi berubah setelah dipindah).
    if move_window_top_left(hwnd, 0, 0):
        time.sleep(0.2)  # beri waktu DWM menggambar posisi baru
    new_region, new_hwnd = get_client_region(window_title)
    if new_region is not None:
        region, hwnd = new_region, new_hwnd

    print(f"[LIVE] Client area: {region['width']}x{region['height']} "
          f"pada ({region['left']},{region['top']})")

    # ---- Model & device sesuai --backend ----
    device = None  # hanya diteruskan ke model untuk backend cuda
    if backend == "openvino":
        if not MODEL_OPENVINO.is_dir():
            print(f"[!] Model OpenVINO tidak ditemukan: {MODEL_OPENVINO}")
            return 1
        hw_name = f"CPU - {get_cpu_name()}"
        print(f"[LIVE] Memuat model OpenVINO INT8: {MODEL_OPENVINO.name}")
        model = YOLO(str(MODEL_OPENVINO), task="detect")
    else:
        import torch

        if not MODEL_CUDA.is_file():
            print(f"[!] Model CUDA tidak ditemukan: {MODEL_CUDA}")
            return 1
        device = 0 if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            hw_name = f"CPU - {get_cpu_name()} (CUDA tidak tersedia)"
            print("[!] CUDA tidak tersedia, fallback ke CPU")
        else:
            hw_name = f"GPU - {torch.cuda.get_device_name(0)}"
            print(f"[LIVE] GPU terdeteksi: {torch.cuda.get_device_name(0)}")
        print(f"[LIVE] Memuat model PyTorch: {MODEL_CUDA.name}")
        model = YOLO(str(MODEL_CUDA), task="detect")

    print(f"[LIVE] Hardware: {hw_name}")
    bottle_id = get_bottle_id(model)
    if bottle_id is None:
        return 1
    print(f"[LIVE] Filter kelas: 'bottle' (id={bottle_id})")

    # ---- Warm-up 3x inferensi dummy (sebelum timer & stream kamera) ----
    warmup_model(model, bottle_id, device=device)

    tracker_path = make_tracker_yaml(BASE)
    print(f"[LIVE] Tracker: {tracker_path}")

    setup_mqtt()

    # ---- Posisi window preview: di kanan jendela sumber ----
    preview_x = int(region["width"]) + 10
    try:
        cv2.namedWindow(PREVIEW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(PREVIEW_NAME, preview_x, 0)
    except Exception as exc:
        print(f"[!] Gagal memindahkan window preview: {exc}")
    preview_positioned = False

    print("[LIVE] Capture: PrintWindow (DWM), fallback otomatis ke mss")

    # ---- State counting (salin counting_int8.py) ----
    prev_centroid_x = {}
    counted_ids = set()
    total_count = 0
    ignored_after_line = set()
    all_track_ids = set()

    processed = 0
    frame_times = deque(maxlen=FPS_WINDOW)
    fps_rolling = 0.0
    start_time = time.perf_counter()
    last_t = start_time

    print("[LIVE] Mulai. Tekan 'q' atau ESC pada window preview untuk berhenti.")

    # ===================== SESI: folder, log, rekaman =====================
    session_dir = make_session_dir()
    start_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[SESI] Folder: {session_dir}")

    events_path = session_dir / "events.csv"
    events_handle, events_writer = open_event_log(events_path)
    print(f"[SESI] Event log: {events_path.name}")

    raw_writer = None
    ann_writer = None
    if not args.no_record:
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

    # Statistik FPS (min/max) dan botol per menit
    fps_min = float("inf")
    fps_max = 0.0
    block_counts = {}

    # Notifikasi snapshot di layar
    snap_note_until = 0.0
    snapshot_count = 0

    use_printwindow = True
    black_streak = 0
    warned_fallback = False
    capture_method = "PrintWindow (DWM)"

    try:
        with mss.mss() as sct:
            while True:
                # Refresh region tiap 30 frame (jendela bisa digeser/resize)
                if processed % 30 == 0 and processed > 0:
                    new_region, new_hwnd = get_client_region(window_title)
                    if new_region is not None:
                        region, hwnd = new_region, new_hwnd
                    else:
                        print("[!] Jendela hilang/di-minimize -> berhenti.")
                        break

                # --- Capture utama: PrintWindow (tembus jendela di atasnya) ---
                frame = None
                if use_printwindow:
                    frame = capture_window_printwindow(
                        hwnd, region["width"], region["height"]
                    )
                    if frame is None or is_black_frame(frame):
                        black_streak += 1
                        frame = None
                        if black_streak >= BLACK_FRAMES_BEFORE_FALLBACK:
                            use_printwindow = False
                            capture_method = "mss (fallback, PrintWindow hitam)"
                            if not warned_fallback:
                                print("[!] PrintWindow menghasilkan frame hitam "
                                      "(renderer Direct3D/hardware acceleration).")
                                print("[!] Fallback ke mss: jendela "
                                      f"'{window_title}' TIDAK boleh tertutup "
                                      "jendela lain (mis. VS Code).")
                                warned_fallback = True
                    else:
                        black_streak = 0

                # --- Fallback / frame gagal: tangkap layar via mss ---
                if frame is None:
                    shot = sct.grab(region)
                    frame = np.asarray(shot)  # BGRA
                    if frame.size == 0:
                        print("[!] Tangkapan kosong -> berhenti.")
                        break
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

                # Pra-proses identik counting_int8.py
                pf = cv2.resize(
                    frame, (PROC_WIDTH, PROC_HEIGHT),
                    interpolation=cv2.INTER_LINEAR,
                )

                track_kwargs = dict(
                    tracker=tracker_path,
                    persist=PERSIST,
                    conf=CONF_THRESHOLD,
                    classes=[bottle_id],
                    imgsz=IMGSZ,
                    verbose=False,
                )
                if device is not None:
                    track_kwargs["device"] = device
                results = model.track(pf, **track_kwargs)

                annotated = pf.copy()
                cv2.line(annotated, (line_x, 0), (line_x, PROC_HEIGHT), LINE_COLOR, 3)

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
                        if c != bottle_id:
                            continue

                        x1, y1, x2, y2 = box
                        centroid_x = (x1 + x2) / 2.0
                        centroid_y = (y1 + y2) / 2.0
                        all_track_ids.add(track_id)

                        # Anti-double-count: lahir di kanan garis
                        if (
                            track_id not in prev_centroid_x
                            and track_id not in ignored_after_line
                            and centroid_x >= line_x
                        ):
                            ignored_after_line.add(track_id)
                            write_event(
                                events_writer, events_handle, "ignored",
                                processed, track_id, centroid_x, centroid_y,
                                cf, fps_rolling, elapsed_now,
                            )
                            print(
                                f"[IGNORE] Track ID {track_id} lahir di kanan garis "
                                f"(cx={centroid_x:.1f}) -> diabaikan"
                            )
                            prev_centroid_x[track_id] = centroid_x
                            continue

                        if track_id in prev_centroid_x:
                            prev_x = prev_centroid_x[track_id]
                            if prev_x < line_x and centroid_x >= line_x:
                                if track_id not in counted_ids:
                                    counted_ids.add(track_id)
                                    total_count += 1
                                    write_event(
                                        events_writer, events_handle, "crossed",
                                        processed, track_id, centroid_x,
                                        centroid_y, cf, fps_rolling, elapsed_now,
                                    )
                                    minute_idx = int(elapsed_now // 60)
                                    block_counts[minute_idx] = (
                                        block_counts.get(minute_idx, 0) + 1
                                    )
                                    publish_count(total_count)

                        prev_centroid_x[track_id] = centroid_x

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
                if processed > 0 and inst > 0:
                    fps_min = min(fps_min, inst)
                    fps_max = max(fps_max, inst)

                draw_info_panel(
                    annotated, total_count, fps_rolling, line_x, region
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

                processed += 1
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
    fps_avg = processed / elapsed if elapsed > 0 else 0.0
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
        mqtt_status = f"Sebagian pesan gagal ({published_ok}/{publish_attempts} terkirim)."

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

    rec_status = "off" if args.no_record else f"on @ {RECORD_FPS:.1f} FPS"

    summary_lines = [
        "=== RINGKASAN SESI LIVE COUNTING ===",
        f"Folder sesi      : {session_dir}",
        "",
        "--- Waktu ---",
        f"Mulai            : {start_iso}",
        f"Selesai          : {end_iso}",
        f"Durasi           : {elapsed:.1f} detik ({elapsed / 60.0:.2f} menit)",
        "",
        "--- Konfigurasi ---",
        f"Backend          : {backend}",
        f"Hardware         : {hw_name}",
        f"Window title     : {window_title}",
        f"Metode capture   : {capture_method}",
        f"line_x           : {line_x}",
        f"conf             : {CONF_THRESHOLD}",
        f"imgsz / classes  : {IMGSZ} / classes=[{bottle_id}]",
        f"Tracker          : {TRACKER_NAME} (persist={PERSIST})",
        f"MQTT             : {mqtt_status}",
        f"Rekaman video    : {rec_status}",
        "",
        "--- Performa ---",
        f"Frame diproses   : {processed}",
        f"FPS rata-rata    : {fps_avg:.2f}",
        f"FPS minimum      : {fps_min_out:.2f}",
        f"FPS maksimum     : {fps_max_out:.2f}",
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
    summary_lines.append("====================================")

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