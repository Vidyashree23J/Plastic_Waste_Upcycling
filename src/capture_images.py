"""Photograph your own plastic items straight into dataset/<CLASS>/.
Run:  python src/capture_images.py
Keys: p=PET  h=HDPE  o=PP  l=LDPE  s=PS   q=quit
Tips: plain background, same lighting as the real station, vary angle and distance.
"""
import time
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
KEYS = {ord("p"): "PET", ord("h"): "HDPE", ord("o"): "PP", ord("l"): "LDPE", ord("s"): "PS"}
counts = {}
for c in KEYS.values():
    (ROOT / "dataset" / c).mkdir(parents=True, exist_ok=True)
    counts[c] = len(list((ROOT / "dataset" / c).glob("*.jpg")))

cam = cv2.VideoCapture(0)
while True:
    ok, frame = cam.read()
    if not ok:
        print("Camera not found"); break
    view = frame.copy()
    cv2.putText(view, "p=PET h=HDPE o=PP l=LDPE s=PS  q=quit", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(view, "  ".join(f"{k}:{v}" for k, v in counts.items()), (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.imshow("capture", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k in KEYS:
        c = KEYS[k]
        cv2.imwrite(str(ROOT / "dataset" / c / f"own_{int(time.time() * 1000)}.jpg"), frame)
        counts[c] += 1
cam.release(); cv2.destroyAllWindows()
