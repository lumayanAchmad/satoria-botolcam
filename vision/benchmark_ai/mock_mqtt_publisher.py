import json
import random
import time

import paho.mqtt.client as mqtt

# Konfigurasi Broker
BROKER = "localhost"
PORT = 1883
TOPIC = "vision/botol/count"  # Sesuaikan dengan topic yang dibaca bridge.js


def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("✅ Terhubung ke Mosquitto Broker!")
    else:
        print(f"❌ Gagal terhubung, kode error: {rc}")


client = mqtt.Client()
client.on_connect = on_connect
client.connect(BROKER, PORT, 60)
client.loop_start()

print("🚀 Memulai simulasi hitungan botol... (Tekan Ctrl+C untuk berhenti)")
count = 0
session_id = "mock_test_001"

try:
    while True:
        count += 1
        # Payload JSON (Sesuaikan key-nya dengan yang diharapkan bridge.js)
        payload = {
            "device_id": "cam_01",
            "session_id": session_id,
            "total_count": count,
            "fps": 33.5,
            "timestamp": time.time(),
        }

        client.publish(TOPIC, json.dumps(payload))
        print(f"📤 Mengirim: total_count = {count}")

        # Simulasi kecepatan botol (sekitar 1-2 botol per detik)
        time.sleep(random.uniform(0.5, 1.5))

except KeyboardInterrupt:
    print("\n⏹️ Simulasi dihentikan.")
finally:
    client.loop_stop()
    client.disconnect()
