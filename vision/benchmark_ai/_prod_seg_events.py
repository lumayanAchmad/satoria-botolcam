import json
import os
import sys
import time
from datetime import datetime, timezone

import cv2
from ultralytics import YOLO

# paho-mqtt hanya dipakai jika USE_MQTT_SIMULATION == False.
# Jika belum terinstall, jalankan:  pip install paho-mqtt
try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

# ===================== KONFIGURASI =====================
VIDEO_PATH = "konveyor_sample.mp4"
MODEL_PATH = "yolov8n_int8_openvino_model/"
CONF_THRESHOLD = 0.5
OUTPUT_DIR = "outputs"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "prod_seg0_120.mp4")

PROC_WIDTH = 640  # resize lebar sebelum inferensi (performa CPU)
IMGSZ = 640
MAX_FRAMES = 5349  # segmen 0-120 detik (frame 0..5348)

SHOW_DISPLAY = False  # tampilkan real-time via imshow (nonaktif di background/headless)

# Custom tracker ByteTrack dengan track_buffer=90 (turunan bytetrack.yaml).
# File dibuat otomatis saat runtime bila belum ada di folder kerja.
TRACKER_NAME = "bytetrack_buffer90.yaml"
TRACK_BUFFER = 90
PERSIST = True

# Garis virtual = lebar_frame - 60 (x=580 untuk frame proses 640px).
# Semua botol harus melewati garis dari kiri ke kanan.
LINE_OFFSET_FROM_RIGHT = 60

# ===================== MQTT =====================
USE_MQTT_SIMULATION = True  # True = cetak payload ke console; False = publish via paho-mqtt
MQTT_TOPIC = "vision/botol/count"
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
DEVICE_ID = "cam_01"

# Client MQTT persisten (dibuat sekali di awal, dipakai sepanjang proses)
mqtt_client = None
pending_publish_infos = []  # untuk menunggu konfirmasi publish saat cleanup
publish_attempts = 0        # jumlah pesan yang dicoba dipublish
published_ok = 0            # jumlah pesan yang terkonfirmasi (ACK)

# Warna visualisasi (BGR)
LINE_COLOR = (0, 255, 255)     # Cyan terang untuk garis virtual
BOX_COLOR_COUNTED = (0, 255, 0)   # Hijau: track sudah dihitung (melewati garis)
BOX_COLOR_UNCOUNTED = (255, 0, 0) # Biru: track belum dihitung
TEXT_COLOR = (0, 255, 255)     # Cyan untuk teks
TEXT_BG = (0, 0, 0)

PROGRESS_EVERY = 1000

# [INSTRUMENTASI] hanya mencatat event, tidak mengubah logika counting.
EVENTS = []
EVENT_CSV = os.path.join(OUTPUT_DIR, "prod_events_seg0_120.csv")


def get_bottle_id(model):
    """Ambil id kelas 'bottle' dari model.names (dukung dict ataupun list)."""
    names = model.names
    if isinstance(names, dict):
        name_to_id = {v: k for k, v in names.items()}
    else:
        name_to_id = {name: i for i, name in enumerate(names)}
    bottle_id = name_to_id.get("bottle")
    if bottle_id is None:
        print("[!] Kelas 'bottle' tidak ditemukan di model.names:", names)
        sys.exit(1)
    return bottle_id


def make_tracker_yaml(work_dir):
    """Buat bytetrack_buffer90.yaml (turunan bytetrack.yaml) jika belum ada.

    Ultralytics TIDAK menerima parameter track_buffer lewat model.track();
    nilainya hanya dibaca dari file tracker YAML. Jadi kita buat file turunan
    dengan track_buffer=90 supaya logika tracker lain tetap identik.
    """
    import yaml
    from ultralytics.utils.checks import check_yaml

    path = os.path.join(work_dir, TRACKER_NAME)
    if os.path.exists(path):
        return path

    with open(check_yaml("bytetrack.yaml"), encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["track_buffer"] = TRACK_BUFFER
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg, f)
    print(f"[COUNTING] Tracker custom dibuat: {path} (track_buffer={TRACK_BUFFER})")
    return path


# ===================== CALLBACK MQTT =====================
def on_connect(client, userdata, flags, reason_code, properties):
    """Dipanggil saat koneksi MQTT terbentuk (API VERSION2)."""
    if reason_code == 0:
        print(f"[MQTT] Terhubung ke broker {MQTT_BROKER}:{MQTT_PORT}")
    else:
        print(f"[!] MQTT connect gagal, reason_code={reason_code}")


def on_publish(client, userdata, mid, reason_code, properties):
    """Dipanggil saat pesan selesai dipublish (API VERSION2)."""
    global published_ok
    published_ok += 1
    print(f"[MQTT] Pesan terkirim (mid={mid})")


def setup_mqtt():
    """Inisialisasi & connect MQTT sekali di awal, jalankan loop background."""
    global mqtt_client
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
        client.loop_start()  # background thread: network loop & retry antrian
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
    payload = {
        "device_id": DEVICE_ID,
        "total_count": total_count,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    payload_json = json.dumps(payload)

    if USE_MQTT_SIMULATION:
        # Simulasi: cetak payload ke console dengan format rapi
        print(
            f"[MQTT SIMULATION] Topic: {MQTT_TOPIC} | "
            f"Payload: {payload_json}"
        )
        return

    # Mode nyata: cukup publish; koneksi & loop sudah berjalan di background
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
        # Pastikan semua pesan QoS 1 sudah mendapat ACK sebelum ditutup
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


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ===================== LOAD MODEL =====================
    print("[COUNTING] Memuat model INT8:", MODEL_PATH)
    model = YOLO(MODEL_PATH, task="detect")
    bottle_id = get_bottle_id(model)
    print(f"[COUNTING] Filter kelas: hanya 'bottle' (id={bottle_id})")

    # ===================== TRACKER CUSTOM (track_buffer=90) =====================
    tracker_path = make_tracker_yaml(os.getcwd())
    print(f"[COUNTING] Tracker: {tracker_path}")

    # ===================== MQTT (connect sekali di awal) =====================
    setup_mqtt()

    # ===================== VIDEO =====================
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("[!] Gagal buka video:", VIDEO_PATH)
        cleanup_mqtt()
        sys.exit(1)

    fps_video = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[COUNTING] Video: {w}x{h} @ {fps_video:.1f} FPS | total ~{total_frames_video} frame")

    # Dimensi proses (resize)
    proc_w = PROC_WIDTH if PROC_WIDTH and w > PROC_WIDTH else w
    proc_h = int(h * proc_w / w)

    # Garis virtual vertikal: lebar_frame - 60 (x=580 untuk 640px).
    # Semua botol harus melewati garis dari kiri ke kanan.
    line_x = proc_w - LINE_OFFSET_FROM_RIGHT
    print(f"[COUNTING] Garis virtual vertikal di x={line_x} (dari {proc_w} px)")

    # ===================== WRITER =====================
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        OUTPUT_PATH, fourcc, fps_video if fps_video > 0 else 30, (proc_w, proc_h)
    )
    if not writer.isOpened():
        print("[!] Gagal membuat writer:", OUTPUT_PATH)
        cap.release()
        cleanup_mqtt()
        sys.exit(1)

    # ===================== STATE COUNTING =====================
    prev_centroid_x = {}   # track_id -> posisi centroid X sebelumnya
    counted_ids = set()    # track_id yang sudah dihitung
    total_count = 0
    ignored_after_line = set()  # track_id yang lahir di kanan garis (diabaikan)
    all_track_ids = set()       # semua track_id yang pernah muncul

    frame_idx = 0
    start_time = time.perf_counter()

    print("[COUNTING] Memulai tracking & counting (kelas bottle)...")
    if SHOW_DISPLAY:
        print("[COUNTING] Tekan 'q' untuk berhenti lebih awal.")
    if MAX_FRAMES:
        print(f"[COUNTING] Hanya memproses {MAX_FRAMES} frame pertama.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if MAX_FRAMES and frame_idx >= MAX_FRAMES:
                break

            # Resize sebelum inferensi (performa CPU)
            pf = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)

            # Tracking dengan filter kelas bottle
            results = model.track(
                pf,
                tracker=tracker_path,
                persist=PERSIST,
                conf=CONF_THRESHOLD,
                classes=[bottle_id],
                imgsz=IMGSZ,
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

                for track_id, box, c in zip(ids, xyxy, cls):
                    # Hanya proses kelas bottle (jaga-jaga double filter)
                    if c != bottle_id:
                        continue

                    x1, y1, x2, y2 = box
                    centroid_x = (x1 + x2) / 2.0
                    centroid_y = (y1 + y2) / 2.0

                    all_track_ids.add(track_id)

                    # --- Anti-double-count: ID baru yang lahir di kanan garis ---
                    # Track yang sudah muncul di kanan garis (tanpa pernah berada
                    # di kiri) dianggap ID duplikat -> jangan ikut counting.
                    if (
                        track_id not in prev_centroid_x
                        and track_id not in ignored_after_line
                        and centroid_x >= line_x
                    ):
                        ignored_after_line.add(track_id)
                        EVENTS.append(("born_right_ignored", frame_idx, track_id, centroid_x))
                        print(
                            f"[IGNORE] Track ID {track_id} lahir di kanan garis "
                            f"(frame {frame_idx}, cx={centroid_x:.1f}) -> diabaikan"
                        )
                        # Tetap update posisi agar tidak dianggap "baru" lagi
                        prev_centroid_x[track_id] = centroid_x
                        continue

                    # Logika counting kiri -> kanan
                    if track_id in prev_centroid_x:
                        prev_x = prev_centroid_x[track_id]
                        if prev_x < line_x and centroid_x >= line_x:
                            if track_id not in counted_ids:
                                counted_ids.add(track_id)
                                total_count += 1
                                EVENTS.append(("crossed", frame_idx, track_id, centroid_x))
                                # Publikasikan total count saat counter bertambah
                                publish_count(total_count)

                    # Update posisi sebelumnya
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
            cv2.rectangle(
                annotated, (8, 8), (8 + 240, 8 + 36), TEXT_BG, -1
            )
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

            frame_idx += 1
            if frame_idx % PROGRESS_EVERY == 0:
                target = MAX_FRAMES if MAX_FRAMES else total_frames_video
                active = len(prev_centroid_x)
                print(
                    f"[PROGRESS] Frame {frame_idx}/{target} | "
                    f"Counted: {total_count} | Active Tracks: {active}"
                )

            # Tampilan real-time (opsional)
            if SHOW_DISPLAY:
                cv2.imshow("Counting INT8 - Bottle", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[COUNTING] Dihentikan user.")
                    break
    finally:
        # Cleanup resource video + MQTT (selalu dijalankan, termasuk saat error)
        writer.release()
        cap.release()
        cv2.destroyAllWindows()
        cleanup_mqtt()

    end_time = time.perf_counter()
    elapsed = end_time - start_time
    fps_avg = frame_idx / elapsed if elapsed > 0 else 0.0
    minutes = int(elapsed // 60)
    seconds = elapsed % 60

    # Status MQTT akhir
    if USE_MQTT_SIMULATION:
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

    with open(EVENT_CSV, "w", encoding="utf-8", newline="") as f:
        f.write("jenis,frame,detik,track_id,cx\n")
        for jenis, fr, tid, cx in EVENTS:
            f.write("%s,%d,%.3f,%d,%.2f\n" % (jenis, fr, fr / fps_video, tid, cx))
    print(f"[EVENT] {len(EVENTS)} event ditulis ke {EVENT_CSV}")

    print("\n=== HASIL FULL VIDEO TEST ===")
    print(f"Total Frame Diproses: {frame_idx}")
    print(f"Total track ID dibuat: {len(all_track_ids)}")
    print(f"Total track ID yang lahir di kanan garis (diabaikan): {len(ignored_after_line)}")
    print(f"Total Botol Unik Terhitung: {len(counted_ids)}")
    print(f"Durasi Eksekusi: {minutes} menit {seconds:.1f} detik")
    print(f"FPS Rata-rata: {fps_avg:.2f} FPS")
    print(f"Output Video: {OUTPUT_PATH}")
    print(f"Status MQTT: {mqtt_status}")
    print("=============================")


if __name__ == "__main__":
    main()
