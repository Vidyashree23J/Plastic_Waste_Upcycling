"""Main sorter app (replaces the Raspberry Pi). Webcam -> CNN -> ESP32 servo (USB serial) -> backend.
Run from project root:
  python src/laptop_sorter.py --port COM3          (Windows; Linux: /dev/ttyUSB0, Mac: /dev/cu.usbserial-*)
  python src/laptop_sorter.py                      (no ESP32: only classify and log)
Keys in the camera window:  SPACE = classify and sort the item   q = quit
"""
import argparse, json, threading, time
from pathlib import Path
import cv2
import numpy as np
import requests
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.70
BIN_ANGLE = {"PET": 10, "HDPE": 45, "PP": 80, "LDPE": 125, "MANUAL": 165}   # tune for your gate

ap = argparse.ArgumentParser()
ap.add_argument("--port", default=None, help="ESP32 serial port, e.g. COM3")
ap.add_argument("--server", default="http://localhost:8000")
ap.add_argument("--camera", type=int, default=0)
args = ap.parse_args()

model = tf.keras.models.load_model(ROOT / "models" / "plastic_model.keras")
labels = json.load(open(ROOT / "models" / "labels.json"))

ser = None
if args.port:
    import serial
    ser = serial.Serial(args.port, 115200, timeout=0.2)
    time.sleep(2)


def post(path, payload):
    try:
        requests.post(args.server + path, json=payload, timeout=2)
    except requests.RequestException as e:
        print("backend unreachable:", e)


def read_esp32():
    """Forward 'BIN,<name>,<fill>' lines from the ESP32 to the backend."""
    while True:
        try:
            line = ser.readline().decode(errors="ignore").strip()
            if line.startswith("BIN,"):
                _, name, fill = line.split(",")
                post("/bin", {"bin": name, "fill_percent": float(fill)})
        except Exception:
            pass


if ser:
    threading.Thread(target=read_esp32, daemon=True).start()


def classify(frame):
    img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)
    p = model.predict(img[None], verbose=0)[0]     # model has its own rescaling layer
    i = int(np.argmax(p))
    return labels[i], float(p[i])


cam = cv2.VideoCapture(args.camera)
msg = "Press SPACE to sort an item"
while True:
    ok, frame = cam.read()
    if not ok:
        print("Camera not found"); break
    view = frame.copy()
    cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Plastic sorter", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord(" "):
        t0 = time.time()
        ptype, conf = classify(frame)
        target = ptype if (conf >= THRESHOLD and ptype in BIN_ANGLE) else "MANUAL"
        if ser:
            ser.write(f"S,{BIN_ANGLE[target]}\n".encode())
        ms = (time.time() - t0) * 1000
        msg = f"{ptype} {conf:.0%} -> {target} ({ms:.0f} ms)"
        print(msg)
        post("/sorted", {"plastic_type": ptype, "confidence": conf, "bin": target})
cam.release(); cv2.destroyAllWindows()
