import cv2
from ultralytics import YOLO

# 1. Muat model YOLO paling ringan (nano)
model = YOLO("yolov8n.pt")

# 2. Buka kamera
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    # 3. Minta YOLO mendeteksi objek di frame ini
    # verbose=False agar terminal tidak dipenuhi teks
    results = model(frame, verbose=False)

    # 4. Ambil gambar yang sudah digambar kotak deteksi oleh YOLO
    annotated_frame = results[0].plot()

    # 5. Tampilkan hasilnya
    cv2.imshow("YOLO Deteksi", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
