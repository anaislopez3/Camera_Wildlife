from ultralytics import YOLO
from datetime import datetime
import subprocess
import os
import time

# Crear carpeta
os.makedirs("wildlife", exist_ok=True)

# Cargar modelo YOLO
model = YOLO("yolo11n.pt")

while True:

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_path = f"wildlife/foto_{timestamp}.jpg"

    # Tomar foto con cámara Raspberry Pi
    subprocess.run([
        "rpicam-still",
        "-o", image_path,
        "--width", "1280",
        "--height", "720",
        "--timeout", "1000"
    ])

    # Detectar objetos
    results = model.predict(
        source=image_path,
        save=True,
        conf=0.4
    )

    print(f"Imagen analizada: {image_path}")

    time.sleep(10)