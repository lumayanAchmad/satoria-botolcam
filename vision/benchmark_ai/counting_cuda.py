"""counting_cuda.py

Skrip produksi identik dengan `counting_int8.py`, tetapi memakai backend
CUDA (PyTorch) dengan model `best.pt` untuk benchmark di GPU NVIDIA.

Perbedaan utama vs counting_int8.py:
  - Model: best.pt (PyTorch) via YOLO(), bukan OpenVINO INT8.
  - Device: CUDA otomatis (0) bila tersedia, fallback ke CPU.
  - Preview window ditampilkan (bounding box + garis hitung).
  - Setiap sesi menyimpan events.csv + summary.txt + video anotasi.

Parameter inferensi, logika counting, konfigurasi MQTT, dan warna kotak
identik dengan counting_int8.py (FRAME_SKIP=2, conf=0.5, classes=[0],
imgsz=640, ByteTrack bytetrack_buffer90.yaml, persist=True, resize
INTER_LINEAR).

Pemakaian:
  python counting_cuda.py
  python counting_cuda.py --no-mqtt --max-frames 1000
  python counting_cuda.py --video rekaman_line.mp4 --line-x 600
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

# paho-mqtt hanya dipakai jika MQTT aktif & USE_MQTT_SIMULATION == False.
try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

# ===================== PATH (pathlib) =====================
BASE = Path(__file__).resolve().parent

VIDEO_PATH = BASE / "konveyor_sample.mp4"
MODEL_PATH = BASE / "best.pt"

TRACKER_NAME = "bytetrack_buffer90.yaml"
TRACKER_PATH = BASE / TRACKER_NAME

OUTPUT_DIR = BASE / "outputs"

# ===================== SESI & LOG =====================
# Kolom events.csv diseragamkan dengan live_scrcpy.py
EVENT_HEADER = [
    "timestamp_iso", "elapsed_sec", "frame_idx", "jenis",
    "track_id", "cx", "cy", "conf", "fps_saat_ini",
]

# ===================== KONFIGURASI INFERENSI =====================
# Disalin persis dari counting_int8.py
CONF_THRESHOLD = 0.5
CLASSES = [0]  # model fine-tuned 1 kelas: bottle
IMGSZ = 640

PROC_WIDTH = 640  # resize lebar sebelum inferensi
LINE_OFFSET_FROM_RIGHT = 60
LINE_X_DEFAULT = 580

TRACK_BUFFER = 90
PERSIST = True

FRAME_SKIP = 2  # Proses setiap frame ke-2 (1 = setiap frame)

# FPS sumber (dipakai untuk hitung detik event = frame_asli / FPS_SOURCE)
FPS_SOURCE = 44.56787788427653

PROGRESS_EVERY = 500  # interval cetak progress saat output non-TTY

MAX_FRAMES = 0  # 0 = proses seluruh video (bisa diubah via --max-frames)

SHOW_DISPLAY = True  # tampilkan window preview real-time

# ===================== MQTT (SALIN dari counting_int8.py) =====================
USE_MQTT_SIMULATION = False  # True = cetak payload ke console
MQTT_ENABLED = True          # diubah oleh --no-mqtt

MQTT_TOPIC = "vision/botol/count"
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
DEVICE_ID = "cam_01"

# Client MQTT persisten (dibuat sekali di awal, dipakai sepanjang proses)
mqtt_client = None
pending_publish_infos = []
publish_attempts = 0
published_ok = 0

# ===================== WARNA VISUAL (SALIN dari counting_int8.py) =====================
LINE_COLOR = (0, 255, 255)        # Cyan terang untuk garis virtual
BOX_COLOR_COUNTED = (0, 255, 0)   # Hijau: track sudah dihitung
BOX_COLOR_UNCOUNTED = (255, 0, 0) # Biru: track belum dihitung
TEXT_COLOR = (0, 255, 255)
TEXT_BG = (0, 0, 0)


def make_tracker_yaml(work_dir: Path):
    """Buat bytetrack_buffer90.yaml (turunan bytetrack.yaml) jika belum ada.

    Ultralytics tidak menerima track_buffer lewat model.track(); nilainya
    hanya dibaca dari file tracker YAML. Jadi dibuat file turunan dengan
    track_buffer=90 agar logika tracker lain tetap identik.
    """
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
    print(f"[CUDA] Tracker custom dibuat: {path} (track_buffer={TRACK_BUFFER})")
    return str(path)


# ===================== CALLBACK MQTT (SALIN) =====================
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
    """Inisialisasi & connect MQTT sekali di awal, jalankan loop background."""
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
    """Publikasikan total_count ke MQTT (atau simulasi ke console)."""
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
        print(
            f"[MQTT SIMULATION] Topic: {MQTT_TOPIC} | "
            f"Payload: {payload_json}"
        )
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
    """Tunggu semua publish selesai, lalu stop loop & disconnect dengan bersih."""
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


def format_bar(done, total, width=30):
    """Bar teks: [####----] mis. [################--------------]."""
    frac = (done / total) if total else 0.0
    frac = min(max(frac, 0.0), 1.0)
    filled = int(round(width * frac))
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}]"


# ===================== SESI & EVENT LOG =====================
def make_session_dir(prefix="cuda"):
    """Buat folder sesi baru outputs/<prefix>_<YYYYMMDD_HHMMSS>/."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = OUTPUT_DIR / f"{prefix}_{stamp}"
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


def main(args):
    global MAX_FRAMES, MQTT_ENABLED

    MAX_FRAMES = args.max_frames or 0
    MQTT_ENABLED = not args.no_mqtt

    print("=" * 60)
    print("COUNTING CUDA - Benchmark Mode")
    print("Backend: CUDA (PyTorch)")
    print("Model: best.pt")
    print(f"Frame skip: {FRAME_SKIP}")
    print("=" * 60)

    # ===================== DEVICE =====================
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        device_label = "CPU (fallback)"
        print("\u26a0\ufe0f CUDA tidak tersedia, fallback ke CPU")
    else:
        device_label = f"CUDA: {torch.cuda.get_device_name(0)}"
        print(f"[CUDA] GPU terdeteksi: {torch.cuda.get_device_name(0)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Sumber video dari --video (default konveyor_sample.mp4 di folder skrip)
    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = BASE / video_path
    print(f"[CUDA] Video sumber: {video_path}")

    # ===================== LOAD MODEL =====================
    if not MODEL_PATH.is_file():
        print(f"[!] Model tidak ditemukan: {MODEL_PATH}")
        return 1
    print(f"[CUDA] Memuat model PyTorch: {MODEL_PATH.name}")
    model = YOLO(str(MODEL_PATH), task="detect")
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    print(f"[CUDA] names={names} | classes={CLASSES} | device={device}")

    # ===================== TRACKER =====================
    tracker_path = make_tracker_yaml(BASE)
    print(f"[CUDA] Tracker: {tracker_path}")

    # ===================== MQTT =====================
    setup_mqtt()

    # ===================== VIDEO =====================
    if not video_path.is_file():
        print(f"[!] Video tidak ditemukan: {video_path}")
        cleanup_mqtt()
        return 1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[!] Gagal buka video: {video_path}")
        cleanup_mqtt()
        return 1

    fps_video = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[CUDA] Video: {w}x{h} @ {fps_video:.1f} FPS | total ~{total_frames_video} frame")

    proc_w = PROC_WIDTH if PROC_WIDTH and w > PROC_WIDTH else w
    proc_h = int(h * proc_w / w)

    # Garis dari --line-x (default 580), di-clamp agar valid di dalam frame
    line_x = max(1, min(int(args.line_x), 639, proc_w - 1))
    print(f"[CUDA] Garis virtual di x={line_x} (dari {proc_w} px)")

    # ===================== FOLDER SESI =====================
    session_dir = make_session_dir("cuda")
    start_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[SESI] Folder: {session_dir}")

    events_path = session_dir / "events.csv"
    events_handle, events_writer = open_event_log(events_path)
    print(f"[SESI] Event log: {events_path.name}")

    # ===================== WRITER =====================
    # FPS output dikoreksi agar durasi video tetap sama walau frame di-skip
    base_fps = fps_video if fps_video > 0 else 30
    out_fps = base_fps / FRAME_SKIP if FRAME_SKIP and FRAME_SKIP > 1 else base_fps
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_video = session_dir / "annotated_cuda.mp4"
    writer = cv2.VideoWriter(str(output_video), fourcc, out_fps, (proc_w, proc_h))
    if not writer.isOpened():
        print(f"[!] Gagal membuat writer: {output_video}")
        events_handle.close()
        cap.release()
        cleanup_mqtt()
        return 1
    print(f"[REKAM] {output_video.name} @ {out_fps:.1f} FPS")

    # ===================== STATE COUNTING =====================
    prev_centroid_x = {}
    counted_ids = set()
    total_count = 0
    ignored_after_line = set()
    all_track_ids = set()

    frame_idx = 0          # nomor frame ASLI video (untuk timestamp/event)
    processed_frames = 0   # jumlah frame yang benar-benar diproses (inferensi)
    frames_read = 0        # jumlah frame video yang berhasil dibaca (grab)

    # Statistik performa & hitungan per menit
    fps_min = float("inf")
    fps_max = 0.0
    fps_last = 0.0
    block_counts = {}
    last_t = time.perf_counter()

    start_time = time.perf_counter()

    progress_total = total_frames_video
    if MAX_FRAMES:
        progress_total = min(MAX_FRAMES, total_frames_video) if total_frames_video else MAX_FRAMES

    print("[CUDA] Memulai tracking & counting (kelas bottle)...")
    if SHOW_DISPLAY:
        print("[CUDA] Tekan 'q'/ESC di window preview untuk berhenti lebih awal.")
    if MAX_FRAMES:
        print(f"[CUDA] Hanya memproses {MAX_FRAMES} frame pertama.")

    try:
        while cap.isOpened():
            ret = cap.grab()  # Ambil frame cepat (tanpa decode)
            if not ret:
                break
            frames_read += 1
            if MAX_FRAMES and frame_idx >= MAX_FRAMES:
                break

            # Hanya proses frame kelipatan FRAME_SKIP; lainnya dilewati
            # (nomor frame ASLI tetap dipakai untuk timestamp/event).
            if frame_idx % FRAME_SKIP != 0:
                frame_idx += 1
                continue

            ret, frame = cap.retrieve()  # Decode frame yang akan diproses
            if not ret:
                break

            # Resize pra-proses identik counting_int8.py
            pf = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)

            # Tracking dengan filter kelas bottle (backend CUDA)
            results = model.track(
                pf,
                tracker=tracker_path,
                persist=PERSIST,
                conf=CONF_THRESHOLD,
                classes=CLASSES,
                imgsz=IMGSZ,
                device=device,
                verbose=False,
            )

            annotated = pf.copy()

            # Gambar garis virtual vertikal
            cv2.line(annotated, (line_x, 0), (line_x, proc_h), LINE_COLOR, 3)

            r = results[0]
            boxes = r.boxes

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

                    # --- Anti-double-count: ID baru yang lahir di kanan garis ---
                    if (
                        track_id not in prev_centroid_x
                        and track_id not in ignored_after_line
                        and centroid_x >= line_x
                    ):
                        ignored_after_line.add(track_id)
                        write_event(
                            events_writer, events_handle, "ignored",
                            frame_idx, track_id, centroid_x, centroid_y,
                            cf, fps_last, elapsed_now,
                        )
                        detik = frame_idx / FPS_SOURCE
                        print(
                            f"[IGNORE] Track ID {track_id} lahir di kanan garis "
                            f"(frame {frame_idx}, detik {detik:.3f}, "
                            f"cx={centroid_x:.1f}) -> diabaikan"
                        )
                        prev_centroid_x[track_id] = centroid_x
                        continue

                    # Logika counting kiri -> kanan
                    if track_id in prev_centroid_x:
                        prev_x = prev_centroid_x[track_id]
                        if prev_x < line_x and centroid_x >= line_x:
                            if track_id not in counted_ids:
                                counted_ids.add(track_id)
                                total_count += 1
                                write_event(
                                    events_writer, events_handle, "crossed",
                                    frame_idx, track_id, centroid_x,
                                    centroid_y, cf, fps_last, elapsed_now,
                                )
                                minute_idx = int(elapsed_now // 60)
                                block_counts[minute_idx] = (
                                    block_counts.get(minute_idx, 0) + 1
                                )
                                publish_count(total_count)

                    prev_centroid_x[track_id] = centroid_x

                    # Warna berdasarkan status counting
                    color = (
                        BOX_COLOR_COUNTED
                        if track_id in counted_ids
                        else BOX_COLOR_UNCOUNTED
                    )

                    # Gambar bounding box + track id
                    cv2.rectangle(
                        annotated,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        color,
                        2,
                    )
                    label = f"ID {track_id}"
                    cv2.putText(
                        annotated,
                        label,
                        (int(x1), int(y1) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

            # Teks total count (pojok kiri atas)
            text = f"Total Count: {total_count}"
            cv2.rectangle(annotated, (8, 8), (8 + 240, 8 + 36), TEXT_BG, -1)
            cv2.putText(
                annotated,
                text,
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                TEXT_COLOR,
                2,
            )

            writer.write(annotated)

            # ===================== PROGRESS =====================
            processed_frames += 1
            now = time.perf_counter()
            fps_now = processed_frames / (now - start_time) if now > start_time else 0.0
            fps_last = fps_now

            dt_now = now - last_t
            last_t = now
            inst = 1.0 / dt_now if dt_now > 0 else 0.0
            if processed_frames > 1 and inst > 0:
                fps_min = min(fps_min, inst)
                fps_max = max(fps_max, inst)

            line = (
                f"{format_bar(frame_idx, progress_total)} "
                f"{frame_idx}/{progress_total} | "
                f"crossed {total_count} | {fps_now:.1f} FPS"
            )
            if sys.stdout.isatty():
                sys.stdout.write("\r" + line + "   ")
                sys.stdout.flush()
            elif processed_frames % PROGRESS_EVERY == 0:
                print(line)

            frame_idx += 1

            # Tampilan real-time (preview window)
            if SHOW_DISPLAY:
                cv2.imshow("Counting CUDA - Bottle", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("\n[CUDA] Dihentikan user.")
                    break
    except KeyboardInterrupt:
        print("\n[CUDA] Dihentikan (Ctrl+C).")
    finally:
        # Selalu lepas resource, termasuk saat Ctrl+C / exception
        writer.release()
        cap.release()
        try:
            events_handle.flush()
            events_handle.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        cleanup_mqtt()

    # ===================== REKAP =====================
    end_time = time.perf_counter()
    elapsed = end_time - start_time
    end_iso = datetime.now().astimezone().isoformat(timespec="seconds")

    fps_avg = processed_frames / elapsed if elapsed > 0 else 0.0
    fps_video_eff = frames_read / elapsed if elapsed > 0 else 0.0
    fps_min_out = 0.0 if fps_min == float("inf") else fps_min
    fps_max_out = fps_max

    if sys.stdout.isatty():
        print()

    # Status MQTT akhir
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
            f"Sebagian pesan gagal ({published_ok}/{publish_attempts} terkirim)."
        )

    rate_per_min = (total_count / (elapsed / 60.0)) if elapsed > 0 else 0.0
    total_minutes = int(elapsed // 60) + (1 if elapsed % 60 > 0 else 0)
    block_lines = [
        f"  menit ke-{m + 1}: {block_counts.get(m, 0)} botol"
        for m in range(total_minutes)
    ]
    if not block_lines:
        block_lines.append("  (belum ada botol terhitung)")

    summary_lines = [
        "=== RINGKASAN SESI CUDA COUNTING ===",
        f"Folder sesi      : {session_dir}",
        "",
        "--- Waktu ---",
        f"Mulai            : {start_iso}",
        f"Selesai          : {end_iso}",
        f"Durasi           : {elapsed:.1f} detik ({elapsed / 60.0:.2f} menit)",
        "",
        "--- Konfigurasi ---",
        f"Video sumber     : {video_path}",
        f"Device           : {device_label}",
        f"FRAME_SKIP       : {FRAME_SKIP}",
        f"line_x           : {line_x}",
        f"conf             : {CONF_THRESHOLD}",
        f"imgsz / classes  : {IMGSZ} / classes={CLASSES}",
        f"Tracker          : {TRACKER_NAME} (persist={PERSIST})",
        f"MQTT             : {mqtt_status}",
        "",
        "--- Performa ---",
        f"Total frame video dibaca   : {frames_read}",
        f"Total frame diproses       : {processed_frames}",
        f"FPS Video                  : {fps_video_eff:.2f}",
        f"FPS Proses                 : {fps_avg:.2f}",
        f"FPS proses minimum         : {fps_min_out:.2f}",
        f"FPS proses maksimum        : {fps_max_out:.2f}",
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

    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Counting botol - backend CUDA (PyTorch, best.pt) untuk benchmark."
    )
    parser.add_argument(
        "--no-mqtt",
        action="store_true",
        help="Nonaktifkan MQTT untuk benchmark murni.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Batasi jumlah frame dibaca (0 = proses sampai habis).",
    )
    parser.add_argument(
        "--video",
        default=str(VIDEO_PATH),
        help=("Path file video input, relatif ke folder skrip atau absolut "
              f"(default: {VIDEO_PATH.name})."),
    )
    parser.add_argument(
        "--line-x",
        type=int,
        default=LINE_X_DEFAULT,
        help=f"Posisi garis hitung vertikal (default: {LINE_X_DEFAULT}, clamp 1..639).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main(parse_args()))