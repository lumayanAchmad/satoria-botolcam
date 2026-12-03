import cv2
from ultralytics import YOLO

# 1. Muat model YOLO
model = YOLO("yolov8n.pt")

# 2. Buka kamera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Variabel untuk menghitung
counter = 0
# Variabel "penjaga": untuk mengingat apakah botol sebelumnya sudah dihitung
# Kita gunakan ID unik atau posisi X terakhir
last_center_x = 0
object_counted = False  # Status: apakah objek saat ini sudah dihitung?

# Koordinat garis vertikal kita
LINE_X = 320

while True:
    success, frame = cap.read()
    if not success:
        break

    # 3. Minta YOLO mendeteksi objek
    # classes=[39] artinya kita HANYA ingin mendeteksi 'bottle' (kode 39 di YOLO)
    results = model(frame, classes=[39], verbose=False)

    # 4. Ambil data hasil deteksi
    for box in results[0].boxes:
        # Dapatkan koordinat kotak (x1, y1, x2, y2)
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Hitung titik tengah X dari botol
        center_x = int((x1 + x2) / 2)

        # 5. LOGIKA PENGHITUNGAN
        # Jika titik tengah botol mendekati garis kita (misal selisih < 20 pixel)
        if abs(center_x - LINE_X) < 20:
            # Jika botol ini BELUM dihitung (penjaga masih False)
            if not object_counted:
                counter += 1
                object_counted = True  # Kunci: tandai bahwa botol ini sudah dihitung
                print(f"Botol ke-{counter} terdeteksi melewati garis!")

        # Jika botol sudah jauh dari garis (menyeberang), buka kuncinya lagi
        elif abs(center_x - LINE_X) > 50:
            object_counted = False

        # Gambar kotak deteksi manual (opsional)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

    # 6. Gambar garis vertikal dan teks penghitung
    cv2.line(frame, (LINE_X, 0), (LINE_X, 480), (0, 0, 255), 2)
    cv2.putText(
        frame,
        f"Count: {counter}",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 255, 0),
        3,
    )

    # 7. Tampilkan hasil
    cv2.imshow("Penghitung Botol", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
