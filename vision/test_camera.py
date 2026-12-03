import cv2

# Buka kamera bawaan laptop (angka 0)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
print(f"Lebar kamera: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
print(f"Tinggi kamera: {cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")

# Perulangan untuk membaca gambar terus-menerus
while True:
    # Baca gambar dari kamera
    success, frame = cap.read()

    if not success:
        print("Gagal membuka kamera. Pastikan kamera tidak dipakai aplikasi lain.")
        break

    # Tampilkan garis pada gambar
    cv2.line(frame, (320, 0), (320, 480), (0, 0, 255), 2)

    # Tampilkan gambar ke jendela layar
    cv2.imshow("Uji Coba Kamera", frame)

    # Tekan tombol 'q' di keyboard untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Matikan kamera dan tutup jendela
cap.release()
cv2.destroyAllWindows()
