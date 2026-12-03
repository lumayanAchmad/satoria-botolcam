from ultralytics import YOLO

print("[QUANTIZE] Export INT8 OpenVINO...")
print("[QUANTIZE] Proses ini ~3-5 menit (kalibrasi)...")

model = YOLO("yolov8n.pt")
model.export(
    format="openvino",
    int8=True,
    data="coco8.yaml",  # dataset kecil auto-download (~1 MB)
    imgsz=640,
)

print("\n✅ Model INT8 tersimpan di 'yolov8n_openvino_model/'")
print("   (folder lama ditimpa otomatis)")
