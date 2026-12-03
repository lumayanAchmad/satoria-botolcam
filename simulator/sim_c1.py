import json
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt

BROKER = "localhost"
BROKER_PORT = 1883
TOPIC = "vision/sim_c1/count"
DEVICE_ID = "sim_c1"

client = mqtt.Client()
client.connect(BROKER, BROKER_PORT, 60)

total_botol = 0

print("Memulai simulasi Proximity Sensor (Counter 1)...")
try:
    while True:
        total_botol += 1
        payload = {
            "device_id": DEVICE_ID,
            "total_count": total_botol,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        client.publish(TOPIC, json.dumps(payload))
        print(f"[C1] Botol terdeteksi. Total: {total_botol}")
        time.sleep(5)
except KeyboardInterrupt:
    print("Simulasi dihentikan.")
    client.disconnect()
