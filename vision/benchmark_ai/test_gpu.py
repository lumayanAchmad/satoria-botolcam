from ultralytics import YOLO

model = YOLO("yolov8n_openvino_model/")

# Coba paksa GPU (di AMD ini akan error / fallback)
try:
    print("\n=== TEST GPU MODE ===")
    result = model(
        "konveyor_sample.mp4",
        device="intel:gpu",
        verbose=True,
        stream=True,
        max_det=100,
    )
    # Iterasi 1 frame saja
    next(iter(result))
except Exception as e:
    print(f"❌ GPU mode gagal (expected untuk AMD): {e}")
    print("✅ OpenVINO hanya support Intel iGPU — ThinkPad memang CPU-only")
